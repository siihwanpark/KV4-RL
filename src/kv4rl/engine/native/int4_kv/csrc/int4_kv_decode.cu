// Split flash-decoding over the INT4/INT8 paged KV pools on the integer tensor core.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

constexpr int HEAD_DIM = 128;
// One q head per four tokens of a page (the softmax mapping); the block narrows with a rank's q
// heads down to one warp, below which there is no mma.
template <int KV_HEADS, int GQA_GROUP, int PAGE_SIZE>
constexpr int BLOCK_THREADS = (PAGE_SIZE / 4) * KV_HEADS * GQA_GROUP;
// Must match `resident_ctas_per_sm` in ops.py, which sizes the split budget; pinning it for ptxas
// caps registers at 128 a thread so every planned CTA slot stays resident.
constexpr int RESIDENT_THREADS_PER_SM = 512;
// GQA-4 blocks narrower than 128 threads need more than 128 registers for the value pass, so they
// trade a quarter of the SM's warps for a spill-free page loop.
constexpr int SPILL_FREE_THREADS_PER_SM = 384;

template <int KV_HEADS, int GQA_GROUP, int PAGE_SIZE>
constexpr int RESIDENT_CTAS =
    ((GQA_GROUP == 4 && BLOCK_THREADS<KV_HEADS, GQA_GROUP, PAGE_SIZE> < 128)
         ? SPILL_FREE_THREADS_PER_SM
         : RESIDENT_THREADS_PER_SM) / BLOCK_THREADS<KV_HEADS, GQA_GROUP, PAGE_SIZE>;

// 128 code bytes plus 32 of padding: the 8-bank pitch puts a half-warp's four group members on
// distinct bank octets.
constexpr int Q8_ROW = 160;
constexpr float LOG2E = 1.4426950408889634f;

static_assert(Q8_ROW % 8 == 0, "the B fragment takes a tile's eight codes in one load");

__device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Even nibbles feed the A fragment's low row, odd ones the row eight below; codes stay uncentered.
__device__ __forceinline__ void nibbles_u8(uint32_t word, uint32_t& lo, uint32_t& hi) {
    lo = word & 0x0F0F0F0Fu;
    hi = (word >> 4) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

// XOR-rotates a row's 16 B chunks by its token: readers walk rows KV_HEADS apart, a multiple of the
// 32 banks, so unrotated every row a warp reads would land on one bank quad.
__device__ __forceinline__ int swizzled_chunk(int token, int chunk, int chunks) {
    return chunk ^ (token & (chunks - 1));
}

// The same rotation addressed by byte, for the eight-bit score pass's sub-chunk reads.
__device__ __forceinline__ int swizzled_byte(int token, int byte_off, int chunks) {
    return swizzled_chunk(token, byte_off >> 4, chunks) * 16 + (byte_off & 15);
}

// u8 x s8 -> s32 for the score pass: M = the page's 16 tokens, K = 32 head dims in `q8_snap.cuh`'s
// order, N = the GQA group.
__device__ __forceinline__ void mma_m16n8k32_u8s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// u8 x u8 -> s32 for the value pass: M = 16 head dims, K = a page pair's 32 tokens, N = the group.
__device__ __forceinline__ void mma_m16n8k32_u8u8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int KEEP>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KEEP));
}

// A split thinner than this pays a whole query staging for a fraction of a page ring.
constexpr int MIN_PAGES_PER_SPLIT = 8;

__device__ __forceinline__ int seq_pages(const int* __restrict__ kv_indptr,
                                         const int* __restrict__ kv_last_page_len,
                                         int seq, int page_size) {
    const int pages = kv_indptr[seq + 1] - kv_indptr[seq];
    return (pages > 0 && (pages - 1) * page_size + kv_last_page_len[seq] > 0) ? pages : 0;
}

// The trailing barrier lets a caller reuse `scratch` (one int per warp) right away.
__device__ __forceinline__ int block_sum(int value, int* scratch, int tid, int threads) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask);
    if ((tid & 31) == 0) scratch[tid >> 5] = value;
    __syncthreads();
    int total = 0;
    for (int w = 0; w < threads >> 5; ++w) total += scratch[w];
    __syncthreads();
    return total;
}

// Pages per CTA, capped to bound the makespan; the plan fits batch + budget slots for any depths.
// Every split starts below its seq_len only while the plan and the decode read one CSR.
__device__ __forceinline__ int plan_pages_per_split(int* pages_of, int batch_size, int budget,
                                                    int* scratch, int tid, int threads) {
    int pages = 0;
    for (int i = tid; i < batch_size; i += threads) pages += pages_of[i];
    int per_split = max(MIN_PAGES_PER_SPLIT,
                        ceil_div(block_sum(pages, scratch, tid, threads), budget));
    // Rounding up twice can push the grid past one wave; one rescale recovers most of that, and any
    // overshoot left is only a scheduling cost since the buffer holds batch + budget.
    int used = 0;
    for (int i = tid; i < batch_size; i += threads) used += ceil_div(pages_of[i], per_split);
    used = block_sum(used, scratch, tid, threads);
    return used > budget ? max(per_split + 1, ceil_div(per_split * used, budget)) : per_split;
}

// A warp scan of per-thread chunk sums, then each thread walks its own chunk: three barriers.
__device__ __forceinline__ void block_exclusive_scan(int* values, int n, int* warp_sums,
                                                     int tid, int threads) {
    const int chunk = ceil_div(n, threads);
    const int lo = min(tid * chunk, n), hi = min(lo + chunk, n);
    int sum = 0;
    for (int i = lo; i < hi; ++i) sum += values[i];
    __syncthreads();                    // every chunk is summed before any of it is rewritten
    const int lane = tid & 31, warp = tid >> 5;
    int running = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, running, d);
        if (lane >= d) running += prev;
    }
    if (lane == 31) warp_sums[warp] = running;
    __syncthreads();
    int base = running - sum;
    for (int w = 0; w < warp; ++w) base += warp_sums[w];
    for (int i = lo; i < hi; ++i) {
        const int value = values[i];
        values[i] = base;
        base += value;
    }
    __syncthreads();
}

// Split plan: [batch + 1] partial offsets, [slots] work owners, [slots] output slots (-1 unused).
// Each sequence's range opens with `side_slots` band partials, even with no int4 pages.
__global__ void plan_splits_kernel(const int* __restrict__ kv_indptr,
                                   const int* __restrict__ kv_last_page_len,
                                   int* __restrict__ plan, int batch_size, int budget, int slots,
                                   int page_size, int side_slots) {
    extern __shared__ int offsets[];
    const int tid = threadIdx.x, threads = blockDim.x;
    for (int i = tid; i < batch_size; i += threads)
        offsets[i] = seq_pages(kv_indptr, kv_last_page_len, i, page_size);
    __syncthreads();
    const int per_split = plan_pages_per_split(offsets, batch_size, budget,
                                               offsets + batch_size + 1, tid, threads);
    for (int i = tid; i < batch_size; i += threads)
        offsets[i] = ceil_div(offsets[i], per_split) + side_slots;
    if (tid == 0) offsets[batch_size] = 0;
    __syncthreads();
    block_exclusive_scan(offsets, batch_size + 1, offsets + batch_size + 1, tid, threads);

    for (int i = tid; i <= batch_size; i += threads) plan[i] = offsets[i];
    int* work_owner = plan + batch_size + 1;
    int* work_output = work_owner + slots;
    for (int i = tid; i < batch_size; i += threads)
        for (int j = offsets[i] + side_slots; j < offsets[i + 1]; ++j) {
            const int work = j - (i + 1) * side_slots;
            work_owner[work] = i;
            work_output[work] = j;
        }
    for (int j = offsets[batch_size] - batch_size * side_slots + tid; j < slots; j += threads) {
        work_owner[j] = -1;
        work_output[j] = -1;
    }
}

// ``grid`` is the row's (scaled step, scaled step * code sum): both affine terms in one 8 B load.
template <int QO_HEADS>
struct StagedQueryInt8 {
    uint8_t code[QO_HEADS * Q8_ROW];
    float2 grid[QO_HEADS];
};

// The footprint must leave room for the residency `resident_ctas_per_sm` in ops.py assumes; growing
// STAGES or any array below can silently lower it.
template <int KV_HEADS, int GQA_GROUP, int PAGE_SIZE, int STAGES, int CODE_BITS = 4>
struct __align__(16) Smem {
    static constexpr int QO_HEADS = KV_HEADS * GQA_GROUP;
    static constexpr int ROWS = PAGE_SIZE * KV_HEADS;
    static constexpr int ROW_BYTES = HEAD_DIM * CODE_BITS / 8;
    static constexpr int ROW_CHUNKS = ROW_BYTES / 16;
    static constexpr int ROW_CHUNK_SHIFT = ROW_CHUNKS == 4 ? 2 : 3;
    static_assert(ROW_CHUNKS == 4 || ROW_CHUNKS == 8, "a row is four 16 B chunks at 4 bits, eight at 8");
    static constexpr int SCORE_ROW = QO_HEADS + 4;

    StagedQueryInt8<QO_HEADS> q;
    float score[PAGE_SIZE * SCORE_ROW];
    // The pair's probabilities as u8, one word per (page of the pair, q head, four k slots), in the
    // B fragment's byte order.
    uint32_t pw[2 * QO_HEADS * PAGE_SIZE / 4];
    // The pair's u8 step rides beside its rescale, so the value pass reads the two in one 8 B load.
    float2 rescale[QO_HEADS];
    float min_add[QO_HEADS];
    float denom[QO_HEADS];
    __half meta[STAGES][2][ROWS * 2];
    uint8_t codes[STAGES][ROWS * ROW_BYTES];
    // One mma spans two pages, so V outlives K by a page and takes a stage the ring does not have.
    uint8_t vcodes[STAGES + 1][ROWS * ROW_BYTES];
};

// Copies the hoisted q8 codes and grid from dense rows into padded shared rows, a quarter a thread.
template <typename SmemT, int THREADS, int QO_HEADS>
__device__ void stage_query(SmemT& sm, int tid, int batch, const uint8_t* q8_code,
                            const float2* q8_grid) {
    constexpr int PER_THREAD = HEAD_DIM * QO_HEADS / THREADS;
    static_assert(PER_THREAD == 32, "a thread copies a quarter of a head");
    const int head = tid / (HEAD_DIM / PER_THREAD), quarter = tid % (HEAD_DIM / PER_THREAD);
    const uint8_t* row = q8_code + (static_cast<int64_t>(batch) * QO_HEADS + head) * HEAD_DIM;
#pragma unroll
    for (int tile = 0; tile < 4; ++tile)
        *reinterpret_cast<uint2*>(&sm.q.code[head * Q8_ROW + 32 * tile + 8 * quarter]) =
            *reinterpret_cast<const uint2*>(&row[32 * tile + 8 * quarter]);
    if (quarter == 0)
        sm.q.grid[head] = q8_grid[static_cast<int64_t>(batch) * QO_HEADS + head];
}

// Packs the page pair's eight probabilities into the two B-fragment words a value lane reads; each
// word mixes this thread's tokens with those two token groups away, so the pair trades by shuffle.
template <typename SmemT, int PAGE_SIZE>
__device__ __forceinline__ void store_pair_probabilities(SmemT& sm, const float (&pv)[8],
                                                         float to_code, int q_head,
                                                         int token_group) {
    const bool low = (token_group & 2) == 0;
    const int word = 2 * (token_group & 1) + (token_group >> 1);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t packed;
        asm("{\n .reg .s32 q0, q1, q2, q3;\n .reg .b32 w;\n"
            " cvt.rni.s32.f32 q0, %1;\n cvt.rni.s32.f32 q1, %2;\n"
            " cvt.rni.s32.f32 q2, %3;\n cvt.rni.s32.f32 q3, %4;\n"
            " mov.b32 w, 0;\n cvt.pack.sat.u8.s32.b32 w, q3, q2, w;\n"
            " cvt.pack.sat.u8.s32.b32 %0, q1, q0, w;\n}"
            : "=r"(packed)
            : "f"(pv[4 * half] * to_code), "f"(pv[4 * half + 1] * to_code),
              "f"(pv[4 * half + 2] * to_code), "f"(pv[4 * half + 3] * to_code));
        const uint32_t other = __shfl_xor_sync(0xffffffffu, packed, 2);
        sm.pw[(half * SmemT::QO_HEADS + q_head) * (PAGE_SIZE / 4) + word] =
            low ? __byte_perm(packed, other, 0x5140) : __byte_perm(other, packed, 0x7362);
    }
}

template <int KV_HEADS, int GQA_GROUP, int PAGE_SIZE, int STAGES, int CODE_BITS = 4>
__global__ __launch_bounds__(BLOCK_THREADS<KV_HEADS, GQA_GROUP, PAGE_SIZE>,
                             RESIDENT_CTAS<KV_HEADS, GQA_GROUP, PAGE_SIZE>)
void decode_split_kernel(
        const __nv_bfloat16* __restrict__ q, int64_t q_stride_b, int64_t q_stride_h,
        const uint8_t* __restrict__ codes, int64_t code_stride_page, int64_t code_stride_kv,
        const __half* __restrict__ meta, int64_t meta_stride_page, int64_t meta_stride_kv,
        float* __restrict__ partial_out, float* __restrict__ partial_lse,
        const int* __restrict__ kv_indptr, const int* __restrict__ kv_indices,
        const int* __restrict__ kv_last_page_len, const int* __restrict__ plan,
        float sm_scale, float inv_sqrt_dim, int batch_size, bool rotate_q, int side_slots,
        const uint8_t* __restrict__ q8_code, const float2* __restrict__ q8_grid) {
    using SmemT = Smem<KV_HEADS, GQA_GROUP, PAGE_SIZE, STAGES, CODE_BITS>;
    constexpr int ROW_BYTES = SmemT::ROW_BYTES;
    constexpr int ROW_CHUNKS = SmemT::ROW_CHUNKS;
    constexpr int ROW_SHIFT = SmemT::ROW_CHUNK_SHIFT;
    // cp.async faults on a misaligned destination, and these offsets depend on every earlier
    // member's size.
    static_assert(offsetof(SmemT, codes) % 16 == 0, "code stages must be 16 B aligned for cp.async");
    static_assert(offsetof(SmemT, meta) % 16 == 0, "meta stages must be 16 B aligned for cp.async");
    static_assert(offsetof(SmemT, pw) % 8 == 0, "softmax stores its probabilities in one go");
    constexpr int THREADS = BLOCK_THREADS<KV_HEADS, GQA_GROUP, PAGE_SIZE>;
    constexpr int QO_HEADS = SmemT::QO_HEADS;
    constexpr int ROWS = SmemT::ROWS;
    constexpr int SCORE_ROW = SmemT::SCORE_ROW;
    extern __shared__ __align__(16) char smem_raw[];
    SmemT& sm = *reinterpret_cast<SmemT*>(smem_raw);

    const int tid = threadIdx.x, work = blockIdx.x;
    const int batch = plan[batch_size + 1 + work];       // uniform over the CTA: no barrier divergence
    if (batch < 0) return;                               // a slot the plan did not reach
    const int slot = plan[batch_size + 1 + gridDim.x + work];
    const int base = plan[batch];
    // The band's slots open the sequence's range and belong to the side kernel (CTA-uniform).
    if (slot < base + side_slots) return;
    const int split = slot - base - side_slots;
    const int num_splits = plan[batch + 1] - base - side_slots;

    const int page_start = kv_indptr[batch];
    const int num_pages = kv_indptr[batch + 1] - page_start;
    const int seq_len = (num_pages - 1) * PAGE_SIZE + kv_last_page_len[batch];
    const int len_per_split = ceil_div(ceil_div(seq_len, num_splits), PAGE_SIZE) * PAGE_SIZE;
    const int split_start = len_per_split * split;
    // A reserved slot no tokens reach: unreachable while plan and decode read one CSR, and a
    // silently wrong merge otherwise. See `plan_pages_per_split`.
    if (split_start >= seq_len) __trap();
    const int split_end = min(split_start + len_per_split, seq_len);

    stage_query<SmemT, THREADS, QO_HEADS>(sm, tid, batch, q8_code, q8_grid);
    __syncthreads();

    constexpr int HEADS_PER_WARP = KV_HEADS / (THREADS / 32);
    constexpr int DIM_CHUNKS = HEAD_DIM / 16;
    // Each mapping must tile the block exactly; a broken one compiles and reads stale heads.
    static_assert(THREADS >= 32 && THREADS % 32 == 0, "the block is a whole number of warps");
    static_assert(KV_HEADS % (THREADS / 32) == 0, "kv heads must divide over the warps");
    static_assert(PAGE_SIZE == 16, "the score mma's M dimension is the page's token count");
    static_assert(GQA_GROUP % 4 == 0 && GQA_GROUP <= 8, "the score mma's N dimension is the group");
    static_assert((GQA_GROUP & (GQA_GROUP - 1)) == 0, "the group index is masked, not divided");
    static_assert(HEAD_DIM % 16 == 0, "the score mma's K dimension tiles the head");
    static_assert(THREADS == (PAGE_SIZE / 4) * QO_HEADS, "softmax: one q head per four tokens");
    const int warp = tid >> 5, lane = tid & 31;
    const int lane_t = lane >> 2, lane_c = lane & 3;
    const int j_local = lane_t & (GQA_GROUP - 1);
    const int sf_tg = tid % (PAGE_SIZE / 4), sf_j = tid / (PAGE_SIZE / 4);
    const int sf_h = sf_j / GQA_GROUP;
    // The value pass reads two group members per lane off the D fragment's columns. At GQA 4 the
    // eight columns hold the group twice, and the duplicate lanes compute but store nothing.
    const int member0 = (2 * lane_c) & (GQA_GROUP - 1);

    float run_max = -INFINITY, run_sum = 0.0f;
    // What a pair's first page leaves its second: probabilities to rebase, the rescale and the min
    // correction. The reset after a pair is what an odd last page pairs with.
    float pair_pw[4] = {}, pair_rescale = 1.0f, pair_add = 0.0f;
    constexpr int ACC_ROWS = HEADS_PER_WARP * DIM_CHUNKS;
    constexpr int ACC_COLS = 4;
    constexpr int CORR_ROWS = 2 * HEADS_PER_WARP;
    float acc[ACC_ROWS][ACC_COLS], min_corr[CORR_ROWS];
#pragma unroll
    for (int j = 0; j < CORR_ROWS; ++j) min_corr[j] = 0.0f;
#pragma unroll
    for (int j = 0; j < ACC_ROWS; ++j)
#pragma unroll
        for (int d = 0; d < ACC_COLS; ++d) acc[j][d] = 0.0f;

    const int page_lo = split_start / PAGE_SIZE, page_hi = ceil_div(split_end, PAGE_SIZE);
    // Staging offsets are fixed per thread, so they are computed once per CTA; inside the loop the
    // compiler rematerializes them.
    static_assert(ROWS * ROW_CHUNKS % THREADS == 0, "the code stage must tile the block evenly");
    int code_dst[ROWS * ROW_CHUNKS / THREADS];
#pragma unroll
    for (int k = 0; k < ROWS * ROW_CHUNKS / THREADS; ++k) {
        const int i = tid + k * THREADS;
        code_dst[k] = ((i & ~(ROW_CHUNKS - 1))
                       + swizzled_chunk((i >> ROW_SHIFT) / KV_HEADS, i & (ROW_CHUNKS - 1),
                                        ROW_CHUNKS)) * 16;
    }
    // V stages head-major and unswizzled for the value pass's one word per (kv head, dim tile); a
    // thread's kv head and row offset do not move with k, so one base register suffices.
    const int code_dst_v = ((tid >> ROW_SHIFT) % KV_HEADS) * (PAGE_SIZE * ROW_BYTES)
                           + ((tid >> ROW_SHIFT) / KV_HEADS) * ROW_BYTES
                           + (tid & (ROW_CHUNKS - 1)) * 16;
    // Not GQA_GROUP: at eight bits the rows per step halve while the row doubles.
    constexpr int V_ROWS_PER_STEP = THREADS / ROW_CHUNKS;
    static_assert(V_ROWS_PER_STEP % KV_HEADS == 0, "a k step must advance whole kv heads");
    constexpr int V_STEP_BYTES = (V_ROWS_PER_STEP / KV_HEADS) * ROW_BYTES;
    auto issue = [&](int page, int buf) {
        const int64_t page_id = kv_indices[page_start + page];
        const uint8_t* src = codes + page_id * code_stride_page;
        const __half* src_meta = meta + page_id * meta_stride_page;
#pragma unroll
        for (int k = 0; k < ROWS * ROW_CHUNKS / THREADS; ++k) {
            const int i = tid + k * THREADS;
            cp_async16(&sm.codes[buf][code_dst[k]], src + i * 16);
            cp_async16(&sm.vcodes[(page - page_lo) % (STAGES + 1)][code_dst_v + k * V_STEP_BYTES],
                       src + code_stride_kv + i * 16);
        }
        for (int i = tid; i < ROWS / 4; i += THREADS) {
            cp_async16(&sm.meta[buf][0][i * 8], src_meta + i * 8);
            cp_async16(&sm.meta[buf][1][i * 8], src_meta + meta_stride_kv + i * 8);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (page_lo + s < page_hi) issue(page_lo + s, s);
        cp_async_commit();
    }

    for (int page = page_lo; page < page_hi; ++page) {
        const int buf = (page - page_lo) % STAGES;
        const int valid = min(PAGE_SIZE, split_end - page * PAGE_SIZE);
        // The value pass runs on a pair's second page, and on a split's last page regardless.
        const bool pair = ((page - page_lo) & 1) || page + 1 == page_hi;
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        // Issue the next page first, so its fetch overlaps this page's arithmetic.
        if (page + STAGES - 1 < page_hi)
            issue(page + STAGES - 1, (page - page_lo + STAGES - 1) % STAGES);
        cp_async_commit();
        // A lone page pairs with zeroed V codes; its zero probabilities cancel them, but on a
        // one-page split that stage was never written and must not be read uninitialized.
        if (pair && !((page - page_lo) & 1)) {
            const int spare = (page - page_lo + STAGES) % (STAGES + 1);
#pragma unroll
            for (int k = 0; k < ROWS * ROW_CHUNKS / THREADS; ++k)
                *reinterpret_cast<uint4*>(&sm.vcodes[spare][(tid + k * THREADS) * 16]) =
                    make_uint4(0, 0, 0, 0);
        }

        {   // scores: one integer mma per (kv head, 32 dims), the page's tokens along M
            // Even and odd dim tiles accumulate apart: twice the independent mma chains.
            int32_t dot[HEADS_PER_WARP][2][4] = {};
            // Four bits: one 16 B load per token row, whose word `tile` is that tile's A operand.
            // Eight bits: q8's byte order makes a tile's eight dims one uint2, both k registers.
            uint4 chunk[CODE_BITS == 4 ? HEADS_PER_WARP : 1][2];
            if constexpr (CODE_BITS == 4) {
#pragma unroll
                for (int hh = 0; hh < HEADS_PER_WARP; ++hh)
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int token = lane_t + 8 * half;
                        chunk[hh][half] = *reinterpret_cast<const uint4*>(
                            &sm.codes[buf][(token * KV_HEADS + warp * HEADS_PER_WARP + hh)
                                               * ROW_BYTES
                                           + swizzled_chunk(token, lane_c, ROW_CHUNKS) * 16]);
                    }
            }
#pragma unroll
            for (int tile = 0; tile < HEAD_DIM / 32; ++tile) {
#pragma unroll
                for (int hh = 0; hh < HEADS_PER_WARP; ++hh) {
                    uint32_t a[4];
                    if constexpr (CODE_BITS == 4) {
                        const uint32_t w0 = reinterpret_cast<const uint32_t*>(&chunk[hh][0])[tile];
                        const uint32_t w1 = reinterpret_cast<const uint32_t*>(&chunk[hh][1])[tile];
                        a[0] = w0 & 0x0F0F0F0FU;
                        a[1] = w1 & 0x0F0F0F0FU;
                        a[2] = (w0 >> 4) & 0x0F0F0F0FU;
                        a[3] = (w1 >> 4) & 0x0F0F0F0FU;
                    } else {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int token = lane_t + 8 * half;
                            const uint2 w = *reinterpret_cast<const uint2*>(
                                &sm.codes[buf][(token * KV_HEADS + warp * HEADS_PER_WARP + hh)
                                                   * ROW_BYTES
                                               + swizzled_byte(token, 32 * tile + 8 * lane_c,
                                                               ROW_CHUNKS)]);
                            a[half] = w.x;          // the tile's even-r dims, q8's low k register
                            a[2 + half] = w.y;      // its odd-r dims, the high one
                        }
                    }
                    const uint2 bq = *reinterpret_cast<const uint2*>(
                        &sm.q.code[((warp * HEADS_PER_WARP + hh) * GQA_GROUP + j_local) * Q8_ROW
                                   + 32 * tile + 8 * lane_c]);
                    const uint32_t b[2] = {bq.x, bq.y};
                    mma_m16n8k32_u8s8(dot[hh][tile & 1], a, b);
                }
            }
#pragma unroll
            for (int hh = 0; hh < HEADS_PER_WARP; ++hh) {
                const int head = warp * HEADS_PER_WARP + hh;
                // Bare-code dot: (k_scale * q_step) * dot + k_min * q_step * sum(q codes).
                if (2 * lane_c < GQA_GROUP) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int token = lane_t + 8 * half;
                        const __half2 km = *reinterpret_cast<const __half2*>(
                            &sm.meta[buf][0][(token * KV_HEADS + head) * 2]);
                        const float scale = __low2float(km) * LOG2E;
                        const float bias = __high2float(km) * LOG2E;
#pragma unroll
                        for (int col = 0; col < 2; ++col) {
                            const int j = head * GQA_GROUP + 2 * lane_c + col;
                            const int32_t sum = dot[hh][0][2 * half + col] + dot[hh][1][2 * half + col];
                            const float2 grid = sm.q.grid[j];
                            const float value =
                                (scale * grid.x) * __int2float_rn(sum) + bias * grid.y;
                            sm.score[token * SCORE_ROW + j] = token < valid ? value : -INFINITY;
                        }
                    }
                }
            }
        }
        __syncthreads();

        {   // softmax: four tokens per thread, reduced across the four lanes of one q head
            float raw[4], tile_max = -INFINITY;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                raw[k] = sm.score[(sf_tg * 4 + k) * SCORE_ROW + sf_j];
                tile_max = fmaxf(tile_max, raw[k]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
            const float new_max = fmaxf(run_max, tile_max);
            const float rescale = exp2f(run_max - new_max);
            float p_sum = 0.0f, weighted_min = 0.0f;
            float page_pw[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int t = sf_tg * 4 + k;
                const __half2 vm =
                    *reinterpret_cast<const __half2*>(&sm.meta[buf][1][(t * KV_HEADS + sf_h) * 2]);
                // Meta past the sequence end is uninitialized pool memory and may be nan, which a
                // zero probability would propagate rather than cancel.
                const float v_scale = t < valid ? __low2float(vm) : 0.0f;
                const float v_min = t < valid ? __high2float(vm) : 0.0f;
                const float p = exp2f(raw[k] - new_max);
                const float pf = p * v_scale;
                page_pw[k] = pf;
                p_sum += p;
                weighted_min += p * v_min;
            }
            // The u8 codes are not centered, so the affine's min term is the weighted min alone.
#pragma unroll
            for (int mask = 1; mask <= 2; mask <<= 1) {
                p_sum += __shfl_xor_sync(0xffffffffu, p_sum, mask);
                weighted_min += __shfl_xor_sync(0xffffffffu, weighted_min, mask);
            }
            run_sum = run_sum * rescale + p_sum;
            run_max = new_max;
            if (pair) {
                // The pair quantizes as one: the held page is rebased to this page's max, so both
                // halves of the mma's K share the step max(p * s_v).
                float pv[8], peak = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    pv[k] = pair_pw[k] * rescale;
                    pv[4 + k] = page_pw[k];
                    peak = fmaxf(peak, fmaxf(pv[k], pv[4 + k]));
                }
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
                store_pair_probabilities<SmemT, PAGE_SIZE>(
                    sm, pv, peak > 0.0f ? 255.0f / peak : 0.0f, sf_j, sf_tg);
                if (sf_tg == 0) {
                    sm.rescale[sf_j] = make_float2(pair_rescale * rescale,
                                                   peak * (1.0f / 255.0f));
                    sm.min_add[sf_j] = pair_add * rescale + weighted_min;
                }
                pair_rescale = 1.0f;
                pair_add = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) pair_pw[k] = 0.0f;
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) pair_pw[k] = page_pw[k];
                pair_rescale = rescale;
                pair_add = weighted_min;
            }
        }
        __syncthreads();

        // Values: one u8 mma per page pair as K = 32 (A = V codes, B = the pair's u8
        // probabilities); the s32 product folds into the fp32 accumulator once per pair.
        if (pair) {
            const int vbuf = (page - page_lo) % (STAGES + 1);
            const int prev_vbuf = (page - page_lo + STAGES) % (STAGES + 1);
#pragma unroll
            for (int hh = 0; hh < HEADS_PER_WARP; ++hh) {
                const int head = warp * HEADS_PER_WARP + hh;
                const int j0 = head * GQA_GROUP + member0;
                // (rescale, u8 step) for the pair, one 8 B load per member of the D column.
                const float2 fold0 = sm.rescale[j0], fold1 = sm.rescale[j0 + 1];
                min_corr[2 * hh] = min_corr[2 * hh] * fold0.x + sm.min_add[j0];
                min_corr[2 * hh + 1] = min_corr[2 * hh + 1] * fold1.x + sm.min_add[j0 + 1];
                const int word = (head * GQA_GROUP + j_local) * (PAGE_SIZE / 4) + lane_c;
                const uint32_t b[2] = {sm.pw[word],
                                       sm.pw[QO_HEADS * (PAGE_SIZE / 4) + word]};
                // A lane's eight values per tile: one nibble word, or at eight bits one uint2
                // at twice the index.
                using VWord = std::conditional_t<CODE_BITS == 4, uint32_t, uint2>;
                const VWord* prev_words = reinterpret_cast<const VWord*>(
                    &sm.vcodes[prev_vbuf][head * PAGE_SIZE * ROW_BYTES]) + lane;
                const VWord* words = reinterpret_cast<const VWord*>(
                    &sm.vcodes[vbuf][head * PAGE_SIZE * ROW_BYTES]) + lane;
#pragma unroll
                for (int tile = 0; tile < DIM_CHUNKS; ++tile) {
                    float (&d)[4] = acc[hh * DIM_CHUNKS + tile];
                    uint32_t a[4];
                    if constexpr (CODE_BITS == 4) {
                        nibbles_u8(reinterpret_cast<const uint32_t*>(prev_words)[tile * 32],
                                   a[0], a[1]);
                        nibbles_u8(reinterpret_cast<const uint32_t*>(words)[tile * 32],
                                   a[2], a[3]);
                    } else {
                        const uint2 pv = reinterpret_cast<const uint2*>(prev_words)[tile * 32];
                        const uint2 cv = reinterpret_cast<const uint2*>(words)[tile * 32];
                        a[0] = pv.x; a[1] = pv.y;
                        a[2] = cv.x; a[3] = cv.y;
                    }
                    int32_t prod[4] = {};
                    mma_m16n8k32_u8u8(prod, a, b);
                    d[0] = fmaf(__int2float_rn(prod[0]), fold0.y, d[0] * fold0.x);
                    d[1] = fmaf(__int2float_rn(prod[1]), fold1.y, d[1] * fold1.x);
                    d[2] = fmaf(__int2float_rn(prod[2]), fold0.y, d[2] * fold0.x);
                    d[3] = fmaf(__int2float_rn(prod[3]), fold1.y, d[3] * fold1.x);
                }
            }
        }
        __syncthreads();
    }

    if (sf_tg == 0) {
        sm.denom[sf_j] = run_sum;
        partial_lse[static_cast<int64_t>(slot) * QO_HEADS + sf_j] = run_max + log2f(run_sum);
    }
    __syncthreads();

    // The writer's M permutation makes a lane's rows `lane / 4` and `lane / 4 + 8` of a tile four
    // consecutive dims, so each store is 16 B; duplicate GQA-4 lanes drop out here.
    if (2 * lane_c < GQA_GROUP) {
#pragma unroll
        for (int hh = 0; hh < HEADS_PER_WARP; ++hh) {
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                const int j = (warp * HEADS_PER_WARP + hh) * GQA_GROUP + member0 + col;
                const float inv = 1.0f / sm.denom[j];
                const float corr = min_corr[2 * hh + col];
                float4* dst = reinterpret_cast<float4*>(
                    partial_out + (static_cast<int64_t>(slot) * QO_HEADS + j) * HEAD_DIM);
#pragma unroll
                for (int pair = 0; pair < DIM_CHUNKS / 2; ++pair) {
                    const float (&lo)[4] = acc[hh * DIM_CHUNKS + 2 * pair];
                    const float (&hi)[4] = acc[hh * DIM_CHUNKS + 2 * pair + 1];
                    dst[8 * pair + lane_t] = make_float4((lo[col] + corr) * inv,
                                                         (lo[2 + col] + corr) * inv,
                                                         (hi[col] + corr) * inv,
                                                         (hi[2 + col] + corr) * inv);
                }
            }
        }
    }
}

// Four q heads per block and four dims per thread: fewer, wider blocks and 16 B partial reads.
constexpr int MERGE_HEADS_PER_BLOCK = 4;
constexpr int MERGE_DIMS_PER_THREAD = 4;

template <int PAGE_SIZE>
__global__ void merge_splits_kernel(
        const float* __restrict__ partial_out, const float* __restrict__ partial_lse,
        __nv_bfloat16* __restrict__ out, int64_t out_stride_b, int64_t out_stride_h,
        const int* __restrict__ plan, int qo_heads) {
    constexpr int LANES = HEAD_DIM / MERGE_DIMS_PER_THREAD;
    const int head = blockIdx.x * MERGE_HEADS_PER_BLOCK + threadIdx.x / LANES;
    const int batch = blockIdx.y, d = (threadIdx.x % LANES) * MERGE_DIMS_PER_THREAD;
    const int base = plan[batch], used = plan[batch + 1] - base;

    float run_max = -INFINITY, run_sum = 0.0f;
    float acc[MERGE_DIMS_PER_THREAD] = {};
    for (int split = 0; split < used; ++split) {
        const int64_t row = static_cast<int64_t>(base + split) * qo_heads + head;
        const float lse = partial_lse[row];
        const float new_max = fmaxf(run_max, lse);
        const float rescale = exp2f(run_max - new_max), weight = exp2f(lse - new_max);
        // Explicit fmas pin which product is rounded, since this is the last rounding before bf16.
        const float4 part = *reinterpret_cast<const float4*>(partial_out + row * HEAD_DIM + d);
        acc[0] = __fmaf_rn(acc[0], rescale, weight * part.x);
        acc[1] = __fmaf_rn(acc[1], rescale, weight * part.y);
        acc[2] = __fmaf_rn(acc[2], rescale, weight * part.z);
        acc[3] = __fmaf_rn(acc[3], rescale, weight * part.w);
        run_sum = __fmaf_rn(run_sum, rescale, weight);
        run_max = new_max;
    }
    // A padding row ran no split (run_sum == 0) and writes zeros: a nan in a captured graph's
    // output outlives the step that made it.
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
        out + batch * out_stride_b + head * out_stride_h + d);
#pragma unroll
    for (int pair = 0; pair < MERGE_DIMS_PER_THREAD / 2; ++pair)
        dst[pair] = __halves2bfloat162(
            __float2bfloat16(run_sum > 0.0f ? acc[2 * pair] / run_sum : 0.0f),
            __float2bfloat16(run_sum > 0.0f ? acc[2 * pair + 1] / run_sum : 0.0f));
}

template <int KV_HEADS, int GQA_GROUP, int PAGE_SIZE, int STAGES, int CODE_BITS = 4>
void launch(const at::Tensor& q, const at::Tensor& codes, const at::Tensor& meta,
            const at::Tensor& kv_indptr, const at::Tensor& kv_indices,
            const at::Tensor& kv_last_page_len, at::Tensor& out, at::Tensor& partial_out,
            at::Tensor& partial_lse, at::Tensor& plan, double sm_scale, double inv_sqrt_dim,
            bool rotate_q, int side_slots, const uint8_t* q8_code, const float2* q8_grid) {
    constexpr size_t smem = sizeof(Smem<KV_HEADS, GQA_GROUP, PAGE_SIZE, STAGES, CODE_BITS>);
    auto kernel = decode_split_kernel<KV_HEADS, GQA_GROUP, PAGE_SIZE, STAGES, CODE_BITS>;
    static bool configured = [&] {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        return true;
    }();
    (void)configured;

    // One CTA per stage-1 slot; `plan_splits` already wrote the plan once for the step.
    const int batch = q.size(0), qo_heads = q.size(1), slots = partial_out.size(0);
    const int reserved = (1 + side_slots) * batch;
    TORCH_CHECK(slots > reserved,
                "int4 decode needs one stage-1 slot per sequence plus a split budget, and the "
                "band side slots, got ", slots, " slots for batch ", batch, " and ",
                side_slots, " side slots");
    TORCH_CHECK(plan.dim() == 1 && plan.is_contiguous() && plan.scalar_type() == at::kInt &&
                plan.numel() >= batch + 1 + 2 * slots,
                "int4 decode wants a contiguous int32 plan of batch + 1 + 2 * slots entries ",
                "(offsets, owners, output slots), got ", plan.numel());
    auto stream = at::cuda::getCurrentCUDAStream();

    kernel<<<dim3(slots), BLOCK_THREADS<KV_HEADS, GQA_GROUP, PAGE_SIZE>, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
        codes.data_ptr<uint8_t>(), codes.stride(0), codes.stride(1),
        reinterpret_cast<const __half*>(meta.data_ptr()), meta.stride(0), meta.stride(1),
        partial_out.data_ptr<float>(), partial_lse.data_ptr<float>(),
        kv_indptr.data_ptr<int>(), kv_indices.data_ptr<int>(), kv_last_page_len.data_ptr<int>(),
        plan.data_ptr<int>(), static_cast<float>(sm_scale), static_cast<float>(inv_sqrt_dim),
        batch, rotate_q, side_slots, q8_code, q8_grid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    static_assert(KV_HEADS * GQA_GROUP % MERGE_HEADS_PER_BLOCK == 0,
                  "the merge's blocks tile the q heads");
    merge_splits_kernel<PAGE_SIZE><<<dim3(qo_heads / MERGE_HEADS_PER_BLOCK, batch),
                                    MERGE_HEADS_PER_BLOCK * HEAD_DIM / MERGE_DIMS_PER_THREAD,
                                    0, stream>>>(
        partial_out.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
        plan.data_ptr<int>(), qo_heads);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Depends only on the step's depths, so it runs once a step and every layer's decode reads it.
void plan_splits(const at::Tensor& kv_indptr, const at::Tensor& kv_last_page_len, at::Tensor plan,
                 int64_t batch_size, int64_t slots, int64_t page_size, int64_t side_slots) {
    const at::cuda::CUDAGuard guard(plan.device());
    const int batch = static_cast<int>(batch_size), num_slots = static_cast<int>(slots);
    const int side = static_cast<int>(side_slots);
    const int reserved = (1 + side) * batch;
    TORCH_CHECK(num_slots > reserved,
                "int4 decode needs one stage-1 slot per sequence plus a split budget, and the "
                "band side slots, got ", num_slots, " slots for batch ", batch, " and ",
                side, " side slots");
    TORCH_CHECK(plan.dim() == 1 && plan.is_contiguous() && plan.scalar_type() == at::kInt &&
                plan.numel() >= batch + 1 + 2 * num_slots,
                "int4 decode wants a contiguous int32 plan of batch + 1 + 2 * slots entries ",
                "(offsets, owners, output slots), got ", plan.numel());
    constexpr int PLAN_THREADS = 128;
    const size_t plan_smem = (batch + 1 + PLAN_THREADS / 32) * sizeof(int);
    plan_splits_kernel<<<1, PLAN_THREADS, plan_smem, at::cuda::getCurrentCUDAStream()>>>(
        kv_indptr.data_ptr<int>(), kv_last_page_len.data_ptr<int>(), plan.data_ptr<int>(),
        batch, num_slots - reserved, num_slots, static_cast<int>(page_size), side);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode(const at::Tensor& q, const at::Tensor& codes, const at::Tensor& meta,
            const at::Tensor& kv_indptr, const at::Tensor& kv_indices,
            const at::Tensor& kv_last_page_len, at::Tensor out, at::Tensor partial_out,
            at::Tensor partial_lse, at::Tensor plan, double sm_scale, double inv_sqrt_dim,
            bool rotate_q, int64_t side_slots, const at::Tensor& q8_code,
            const at::Tensor& q8_grid) {
    const at::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "int4 decode expects bf16 queries and output");
    TORCH_CHECK(codes.is_contiguous() && meta.is_contiguous(),
                "int4 decode reads a page as one contiguous block");
    TORCH_CHECK(meta.scalar_type() == at::kHalf, "int4 decode expects an fp16 (scale, min) pool");
    TORCH_CHECK(codes.scalar_type() == at::kByte, "int4 decode expects a uint8 code pool");
    TORCH_CHECK(partial_out.scalar_type() == at::kFloat &&
                partial_lse.scalar_type() == at::kFloat,
                "int4 decode accumulates the split partials in fp32");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(partial_out.data_ptr()) % 16 == 0,
                "int4 decode writes the split partials 16 B at a time");
    TORCH_CHECK(q.size(2) == HEAD_DIM, "int4 decode is specialized for head_dim ", HEAD_DIM);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0,
                "int4 decode stages a head's quarter with 16 B loads");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0 &&
                out.stride(0) % 2 == 0 && out.stride(1) % 2 == 0,
                "int4 decode merges a head's dims in pairs");
    const int kv_heads = codes.size(3), page_size = codes.size(2);
    const int group = q.size(1) / kv_heads;

    TORCH_CHECK(q8_code.scalar_type() == at::kChar && q8_grid.scalar_type() == at::kFloat,
                "int4 decode reads the hoisted query as int8 codes and an fp32 (step, sum)");
    TORCH_CHECK(q8_code.is_contiguous() && q8_grid.is_contiguous() &&
                q8_code.size(0) == q.size(0) && q8_code.size(1) == q.size(1) &&
                q8_code.size(2) == HEAD_DIM && q8_grid.size(0) == q.size(0) &&
                q8_grid.size(1) == q.size(1) && q8_grid.size(2) == 2,
                "int4 decode wants the hoisted query dense as [batch, qo_heads, head_dim] "
                "codes and [batch, qo_heads, 2] grid");
    const uint8_t* q8_code_ptr = reinterpret_cast<const uint8_t*>(q8_code.data_ptr<int8_t>());
    const float2* q8_grid_ptr = reinterpret_cast<const float2*>(q8_grid.data_ptr<float>());

    auto run = [&](auto instantiation) {
        instantiation(q, codes, meta, kv_indptr, kv_indices, kv_last_page_len, out, partial_out,
                      partial_lse, plan, sm_scale, inv_sqrt_dim, rotate_q,
                      static_cast<int>(side_slots), q8_code_ptr, q8_grid_ptr);
    };
    // The pool's last dim is HEAD_DIM * bits / 8: 64 B for four-bit codes, 128 B for eight-bit.
    const int row_bytes = static_cast<int>(codes.size(4));
    TORCH_CHECK(row_bytes == 64 || row_bytes == 128,
                "int decode reads a 64 B (4-bit) or 128 B (8-bit) code row, got ", row_bytes);
    if (page_size == 16 && group == 4) {
        if (row_bytes == 64) {
            if (kv_heads == 8) return run(launch<8, 4, 16, 2, 4>);
            if (kv_heads == 4) return run(launch<4, 4, 16, 2, 4>);
            if (kv_heads == 2) return run(launch<2, 4, 16, 2, 4>);
        } else {
            if (kv_heads == 8) return run(launch<8, 4, 16, 2, 8>);
            if (kv_heads == 4) return run(launch<4, 4, 16, 2, 8>);
            if (kv_heads == 2) return run(launch<2, 4, 16, 2, 8>);
        }
    } else if (page_size == 16 && group == 8) {
        if (row_bytes == 64) {
            if (kv_heads == 4) return run(launch<4, 8, 16, 2, 4>);
            if (kv_heads == 2) return run(launch<2, 8, 16, 2, 4>);
            if (kv_heads == 1) return run(launch<1, 8, 16, 2, 4>);
        } else {
            if (kv_heads == 4) return run(launch<4, 8, 16, 2, 8>);
            if (kv_heads == 2) return run(launch<2, 8, 16, 2, 8>);
            if (kv_heads == 1) return run(launch<1, 8, 16, 2, 8>);
        }
    }
    TORCH_CHECK(false, "int decode has no instantiation for kv_heads=", kv_heads,
                " gqa_group=", group, " page_size=", page_size, " row_bytes=", row_bytes);
}

}  // namespace

TORCH_LIBRARY(kv4rl_int4_kv, m) {
    m.def("plan_splits(Tensor kv_indptr, Tensor kv_last_page_len, Tensor(a!) plan, "
          "int batch_size, int slots, int page_size, int side_slots) -> ()");
    m.def("decode(Tensor q, Tensor codes, Tensor meta, Tensor kv_indptr, Tensor kv_indices, "
          "Tensor kv_last_page_len, Tensor(a!) out, Tensor(b!) partial_out, "
          "Tensor(c!) partial_lse, Tensor plan, float sm_scale, float inv_sqrt_dim, "
          "bool rotate_q, int side_slots, Tensor q8_code, Tensor q8_grid) -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_int4_kv, CUDA, m) {
    m.impl("plan_splits", &plan_splits);
    m.impl("decode", &decode);
}
