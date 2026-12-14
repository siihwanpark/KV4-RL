// The band's side attention over the int8 sink and window rows, as partials the int4 decode merges.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <torch/library.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int MMA_M = 16;            // the GQA group padded to the mma's M
constexpr int BLOCK_N = 32;          // band positions one tile covers
constexpr int WARPS = 4;
constexpr int WARP_N = BLOCK_N / WARPS;   // positions one warp owns
constexpr int THREADS = WARPS * 32;
constexpr int STAGES = 2;            // the tile ring cp.async fills one ahead
constexpr float LOG2E = 1.4426950408889634f;
// Published instead of -inf by a partial with no live row: exp2(lse - max) is zero yet finite.
constexpr float EMPTY_SPLIT_LSE = -1e30f;

__device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }

// ---- tensor core and pipeline primitives ----
// Local twins of `int4_kv_decode.cu`'s wrappers, so the translation units stay independent.

// s8 x s8 -> s32 score dot: both operands are codes on their own absmax grids, so the dot is exact
// and the two scales apply outside it.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// bf16 value dot whose K is the eight positions one warp holds.
__device__ __forceinline__ void mma_m16n8k8_bf16(float (&d)[4], const uint32_t (&a)[2], uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
}

// A dead position zero-fills instead of copying, so an unwritten pool row enters the dot as zero.
// The caller still clamps the address into range.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool live) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src),
                    "r"(live ? 16u : 0u));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int KEEP>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KEEP));
}

__device__ __forceinline__ uint32_t pack_bf16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const __nv_bfloat162 pair = __halves2bfloat162(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// ---- the side pool's storage ----

// An int8 code is exact in bf16; only the product with the row's scale rounds.
__device__ __forceinline__ __nv_bfloat16 side_bf16(const int8_t* row, int dim, float scale) {
    return __float2bfloat16(static_cast<float>(row[dim]) * scale);
}

template <int GQA_GROUP>
struct __align__(16) Smem {
    using Elem = int8_t;
    // Padded so both passes' fixed-stride row walks spread over bank quads; an unpadded
    // 128-element row is a whole multiple of the 32 banks.
    static constexpr int TILE_PITCH = HEAD_DIM + 16;
    static constexpr int Q_PITCH = HEAD_DIM + 16;
    // Padded so the eight q rows a lane quad walks land eight banks apart.
    static constexpr int MERGE_PITCH = HEAD_DIM + 8;

    // The fold's buffer aliases the tiles, which nothing reads after the loop; a table of its own
    // would cost occupancy.
    union {
        struct {
            Elem k[STAGES][BLOCK_N * TILE_PITCH];
            Elem v[STAGES][BLOCK_N * TILE_PITCH];
        };
        float merge[WARPS * GQA_GROUP * MERGE_PITCH];
    };
    int8_t q[MMA_M * Q_PITCH];
    float q_scale[MMA_M];
    float k_scale[STAGES * BLOCK_N];
    float v_scale[STAGES * BLOCK_N];
    // Unread padding; fixes the offsets of the tables below.
    alignas(16) float reserved[1];
    // One running (max, denominator) per (warp, live q row), which the fold meets.
    static constexpr int ROW_STATE = WARPS * GQA_GROUP;
    float peak[ROW_STATE];
    float denom[ROW_STATE];
};

// ---- the query prologue ----

// Stages the CTA's GQA group from the hoisted q8 codes in natural (plain-dim) order, which this
// kernel's A operand reads. Four threads own a q row; the rest read a live row and discard.
template <int GQA_GROUP, typename SmemT>
__device__ void stage_query(SmemT& sm, const int8_t* q8_seq, const float2* q8_grid_seq,
                            int kv_head, int tid) {
    constexpr int PER_THREAD = 32;
    const int member = tid / 4, quarter = tid % 4;
    const bool owner = member < GQA_GROUP;
    const int row = owner ? member : GQA_GROUP - 1;

    const int8_t* src = q8_seq + (kv_head * GQA_GROUP + row) * HEAD_DIM + quarter * PER_THREAD;
    const float step = q8_grid_seq[kv_head * GQA_GROUP + row].x;
    if (owner) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
            *reinterpret_cast<uint4*>(&sm.q[row * SmemT::Q_PITCH + quarter * PER_THREAD
                                            + 16 * half]) =
                *reinterpret_cast<const uint4*>(src + 16 * half);
        if (quarter == 0) sm.q_scale[row] = step;
    }
}

// ---- the band's ring ----

// Side-pool row of the `i`-th live band position: the sink prefix, then the tail's run through the
// ring from `base`, which wraps at most once.
__device__ __forceinline__ int band_row(int i, int head_len, int base, int sink, int ring) {
    if (i < head_len) return i;
    const int u = base + (i - head_len);
    return sink + (u >= ring ? u - ring : u);
}

// Copies one warp's eight positions into its tile rows; their scales travel via `load_side_scales`.
template <typename SmemT>
__device__ __forceinline__ void stage_warp_tile(
        SmemT& sm, int buf, const int8_t* k_head, const int8_t* v_head, int64_t row_stride,
        int first, int active, int head_len, int ring_base, int sink, int ring, int warp,
        int lane) {
    using Elem = int8_t;
    constexpr int CHUNKS = HEAD_DIM * sizeof(Elem) / 16;
    constexpr int PER_LANE = WARP_N * CHUNKS / 32;
    char* k_dst = reinterpret_cast<char*>(&sm.k[buf][0]);
    char* v_dst = reinterpret_cast<char*>(&sm.v[buf][0]);

#pragma unroll
    for (int r = 0; r < PER_LANE; ++r) {
        const int c = lane + r * 32;
        const int token = c / CHUNKS, chunk = c % CHUNKS;
        const int i = first + token;
        const bool live = i < active;
        const int64_t row = live ? band_row(i, head_len, ring_base, sink, ring) : 0;
        const int dst_off =
            (warp * WARP_N + token) * (SmemT::TILE_PITCH * sizeof(Elem)) + chunk * 16;
        cp_async16(k_dst + dst_off, k_head + row * row_stride + chunk * (16 / sizeof(Elem)), live);
        cp_async16(v_dst + dst_off, v_head + row * row_stride + chunk * (16 / sizeof(Elem)), live);
    }
}

// Kept as two raw halves until the store: any op on them reads the load and forces the wait early.
struct SideScales {
    __half k, v;
};

// Scales are too scattered for cp.async, so a plain load is carried in registers for a round and
// stored at the next tile boundary, hiding its latency behind this tile. Dead positions read 0.
__device__ __forceinline__ SideScales load_side_scales(const __half* k_scale_head,
                                                       const __half* v_scale_head,
                                                       int64_t scale_row_stride, int first,
                                                       int active, int head_len, int ring_base,
                                                       int sink, int ring, int lane) {
    const __half zero = __float2half(0.0f);
    const int i = first + lane;
    const bool live = lane < WARP_N && i < active;
    const int64_t row = live ? band_row(i, head_len, ring_base, sink, ring) : 0;
    return {live ? k_scale_head[row * scale_row_stride] : zero,
            live ? v_scale_head[row * scale_row_stride] : zero};
}

template <typename SmemT>
__device__ __forceinline__ void store_side_scales(SmemT& sm, int buf, SideScales scales, int warp,
                                                  int lane) {
    if (lane < WARP_N) {
        const int slot = buf * BLOCK_N + warp * WARP_N + lane;
        sm.k_scale[slot] = __half2float(scales.k);
        sm.v_scale[slot] = __half2float(scales.v);
    }
}

// ---- the three passes ----

// Two log2-domain scores of one q row for the positions this lane's D fragment holds; the key
// scales are indexed by D's columns, not by the B operand's position.
template <typename SmemT, typename Frag>
__device__ __forceinline__ float2 score_positions(SmemT& sm, int buf, const Frag& q_frag,
                                                  float scale_log2, int warp, int group_id, int tg) {
    const int token = warp * WARP_N + group_id;
    const int col = warp * WARP_N + 2 * tg;
    const int8_t* row = &sm.k[buf][token * SmemT::TILE_PITCH];
    int32_t d[4] = {0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < HEAD_DIM / 32; ++s) {
        const uint32_t a[4] = {q_frag[s][0], 0u, q_frag[s][1], 0u};
        const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(row + 32 * s + 4 * tg),
                               *reinterpret_cast<const uint32_t*>(row + 32 * s + 16 + 4 * tg)};
        mma_m16n8k32_s8(d, a, b);
    }
    const float sq = sm.q_scale[group_id] * scale_log2;
    return make_float2(sq * sm.k_scale[buf * BLOCK_N + col] * __int2float_rn(d[0]),
                       sq * sm.k_scale[buf * BLOCK_N + col + 1] * __int2float_rn(d[1]));
}

template <typename SmemT>
__device__ __forceinline__ __nv_bfloat16 value_bf16(const SmemT& sm, int buf, int token, int dim) {
    const float scale = sm.v_scale[buf * BLOCK_N + token];
    return side_bf16(&sm.v[buf][token * SmemT::TILE_PITCH], dim, scale);
}

// Rescales the accumulator to the new running max and adds the tile over all 128 head dims.
// Head dims ride M and q rows N, so no fragment row is padding; `rescale` holds both rows' factors.
template <typename SmemT>
__device__ __forceinline__ void value_positions(SmemT& sm, int buf, float (&acc)[HEAD_DIM / 16][4],
                                                float2 prob, float2 rescale, int warp, int group_id,
                                                int tg) {
    const int token = warp * WARP_N + 2 * tg;
    const __nv_bfloat16 p0 = __float2bfloat16(prob.x), p1 = __float2bfloat16(prob.y);
    const uint32_t b_big = pack_bf16(p0, p1);
#pragma unroll
    for (int j = 0; j < HEAD_DIM / 16; ++j) {
        acc[j][0] *= rescale.x;
        acc[j][1] *= rescale.y;
        acc[j][2] *= rescale.x;
        acc[j][3] *= rescale.y;
        const int dim = 16 * j + group_id;
        const uint32_t a[2] = {pack_bf16(value_bf16(sm, buf, token, dim),
                                         value_bf16(sm, buf, token + 1, dim)),
                               pack_bf16(value_bf16(sm, buf, token, dim + 8),
                                         value_bf16(sm, buf, token + 1, dim + 8))};
        mma_m16n8k8_bf16(acc[j], a, b_big);
    }
}

// Folds the four warps' partial softmaxes of a q row onto its max, re-splitting the accumulators 32
// head dims a warp through shared memory. Returns the row's (max, denominator).
template <int GQA_GROUP, typename SmemT>
__device__ float2 fold_warp_bands(SmemT& sm, const float (&wide)[HEAD_DIM / 16][4],
                                  float (&acc)[4][4], float peak, float denom, int warp,
                                  int group_id, int tg) {
    // A lane's denominator covers two of its warp's eight positions; the quad holds the row.
    denom += __shfl_xor_sync(0xffffffffu, denom, 1);
    denom += __shfl_xor_sync(0xffffffffu, denom, 2);
    const bool live_row = group_id < GQA_GROUP;
    if (live_row && tg == 0) {
        sm.peak[warp * GQA_GROUP + group_id] = peak;
        sm.denom[warp * GQA_GROUP + group_id] = denom;
    }
    __syncthreads();

    float top = -INFINITY, total = 0.0f;
    if (live_row) {
#pragma unroll
        for (int w = 0; w < WARPS; ++w) top = fmaxf(top, sm.peak[w * GQA_GROUP + group_id]);
#pragma unroll
        for (int w = 0; w < WARPS; ++w)
            total += sm.denom[w * GQA_GROUP + group_id]
                     * exp2f(sm.peak[w * GQA_GROUP + group_id] - top);
    }
    // An empty warp rebases by exp2(-inf) = 0, as its zero accumulator wants, so the fold needs no
    // work count. Every lane joins the shuffle whether or not it holds a live row.
    const float own = exp2f(peak - top);
    const float2 rebase = make_float2(__shfl_sync(0xffffffffu, own, 8 * tg),
                                      __shfl_sync(0xffffffffu, own, 8 * tg + 4));
    if (2 * tg + 1 < GQA_GROUP) {
        float* lo = &sm.merge[(warp * GQA_GROUP + 2 * tg) * SmemT::MERGE_PITCH];
        float* hi = lo + SmemT::MERGE_PITCH;
#pragma unroll
        for (int j = 0; j < HEAD_DIM / 16; ++j) {
            lo[16 * j + group_id] = wide[j][0] * rebase.x;
            hi[16 * j + group_id] = wide[j][1] * rebase.y;
            lo[16 * j + group_id + 8] = wide[j][2] * rebase.x;
            hi[16 * j + group_id + 8] = wide[j][3] * rebase.y;
        }
    }
    __syncthreads();

    if (live_row)
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const float* other = &sm.merge[(w * GQA_GROUP + group_id) * SmemT::MERGE_PITCH
                                           + 32 * warp];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 part = *reinterpret_cast<const float2*>(other + 8 * j + 2 * tg);
                acc[j][0] += part.x;
                acc[j][1] += part.y;
            }
        }
    return make_float2(top, total);
}

// ---- the kernel ----

template <int GQA_GROUP>
__global__ __launch_bounds__(THREADS)
void band_attention_kernel(
        const __nv_bfloat16* __restrict__ q, int64_t q_stride_b, int64_t q_stride_h,
        const int8_t* __restrict__ q8_code, const float2* __restrict__ q8_grid, int qo_heads,
        const int8_t* __restrict__ side_k, const int8_t* __restrict__ side_v,
        const __half* __restrict__ scale_k, const __half* __restrict__ scale_v,
        int64_t side_stride_n, int64_t side_stride_p, int64_t side_stride_h,
        int64_t scale_stride_n, int64_t scale_stride_p, int64_t scale_stride_h,
        const int* __restrict__ slots, const int* __restrict__ ends,
        const int* __restrict__ cold_ends, const int* __restrict__ plan,
        float* __restrict__ partial_out, int64_t out_stride_b, int64_t out_stride_h,
        float* __restrict__ partial_lse, int64_t lse_stride_b,
        float sm_scale, float inv_sqrt_dim, int sink, int window, bool rotate_q) {
    using SmemT = Smem<GQA_GROUP>;
    // The value tile is cp.async'd 16 B at a time, so members above it must keep it aligned.
    static_assert(offsetof(SmemT, v) % 16 == 0, "the staged tiles lost their alignment");
    extern __shared__ char band_smem[];
    SmemT& sm = *reinterpret_cast<SmemT*>(band_smem);

    const int kv_head = blockIdx.x, batch = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, group_id = lane >> 2, tg = lane & 3;
    const int64_t slot = plan[batch];
    float* out_row = partial_out + slot * out_stride_b
                     + static_cast<int64_t>(kv_head * GQA_GROUP + group_id) * out_stride_h;
    const int end = ends[batch];
    if (end <= 0) {
        // A padding row has no live band position; `band_publish` gives a page-less sequence
        // a negative end.
        if (group_id < GQA_GROUP)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<float2*>(out_row + 32 * warp + 8 * j + 2 * tg) =
                    make_float2(0.0f, 0.0f);
        if (tid < GQA_GROUP)
            partial_lse[slot * lse_stride_b + kv_head * GQA_GROUP + tid] = EMPTY_SPLIT_LSE;
        return;
    }

    // A rung with no window still divides here; its ring is one dead row nothing dereferences.
    const int ring = window > 0 ? window : 1;
    // Clamped: a cold end below the sink or past `end` would silently read wrong ring rows.
    const int cold = min(max(cold_ends[batch], sink), end);
    const int head_len = min(sink, end);
    const int active = head_len + (end - cold);
    const int ring_base = end > cold ? (cold - sink) % ring : 0;

    const int64_t pool_row = slots[batch];
    const int8_t* k_head = side_k + pool_row * side_stride_n + kv_head * side_stride_h;
    const int8_t* v_head = side_v + pool_row * side_stride_n + kv_head * side_stride_h;
    const __half* k_scale_head = scale_k + pool_row * scale_stride_n + kv_head * scale_stride_h;
    const __half* v_scale_head = scale_v + pool_row * scale_stride_n + kv_head * scale_stride_h;

    // Zero the query rows past the group once, so padded mma rows score zero without a predicate.
    {
        char* pad = reinterpret_cast<char*>(&sm.q[GQA_GROUP * SmemT::Q_PITCH]);
        const int bytes = (MMA_M - GQA_GROUP) * SmemT::Q_PITCH * static_cast<int>(sizeof(sm.q[0]));
        for (int i = 4 * tid; i < bytes; i += 4 * THREADS) *reinterpret_cast<int*>(pad + i) = 0;
    }

    const int tiles = ceil_div(active, WARP_N);
    if (warp < tiles)
        stage_warp_tile(sm, 0, k_head, v_head, side_stride_p, WARP_N * warp, active, head_len,
                        ring_base, sink, ring, warp, lane);
    // The first tile's scales are read here so the query prologue covers their latency; a warp
    // with no tile reads nothing and never stores.
    SideScales tile_scales =
        load_side_scales(k_scale_head, v_scale_head, scale_stride_p, WARP_N * warp, active,
                         head_len, ring_base, sink, ring, lane);
    cp_async_commit();
    stage_query<GQA_GROUP>(sm, q8_code + static_cast<int64_t>(batch) * qo_heads * HEAD_DIM,
                           q8_grid + static_cast<int64_t>(batch) * qo_heads, kv_head, tid);
    __syncthreads();

    constexpr int K_STEPS = HEAD_DIM / 32;
    constexpr int STEP_ELEMS = 32;
    constexpr int LANE_ELEMS = 4;
    uint32_t q_frag[K_STEPS][2];
#pragma unroll
    for (int s = 0; s < K_STEPS; ++s) {
        const int off = group_id * SmemT::Q_PITCH + s * STEP_ELEMS + LANE_ELEMS * tg;
        q_frag[s][0] = *reinterpret_cast<const uint32_t*>(&sm.q[off]);
        q_frag[s][1] = *reinterpret_cast<const uint32_t*>(&sm.q[off + STEP_ELEMS / 2]);
    }

    // Each warp runs its own barrier-free chain over every fourth tile; `fold_warp_bands` then
    // merges the four partial softmaxes into `acc`, this warp's 32 head dims of its lane's q row.
    float acc[4][4] = {};
    float wide[HEAD_DIM / 16][4] = {};
    float peak = -INFINITY, denom = 0.0f;
    int buf = 0;
    for (int it = warp; it < tiles; it += WARPS) {
        __syncwarp();                // the tile about to be staged over was read last round
        store_side_scales(sm, buf, tile_scales, warp, lane);
        if (it + WARPS < tiles) {
            stage_warp_tile(sm, buf ^ 1, k_head, v_head, side_stride_p, WARP_N * (it + WARPS),
                            active, head_len, ring_base, sink, ring, warp, lane);
            tile_scales = load_side_scales(k_scale_head, v_scale_head, scale_stride_p,
                                           WARP_N * (it + WARPS), active, head_len, ring_base,
                                           sink, ring, lane);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();                // a lane's copies land for itself; the quad reads them all
        const float2 got =
            score_positions(sm, buf, q_frag, sm_scale * LOG2E, warp, group_id, tg);
        const int first = WARP_N * it + 2 * tg;
        const float2 score = make_float2(first < active ? got.x : -INFINITY,
                                         first + 1 < active ? got.y : -INFINITY);
        float top = fmaxf(score.x, score.y);
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        // One max for the whole quad: the value mma sums the four lanes' probabilities in one dot.
        const float lifted = fmaxf(peak, top);
        const float own = exp2f(peak - lifted);
        const float2 prob = make_float2(exp2f(score.x - lifted), exp2f(score.y - lifted));
        denom = denom * own + prob.x + prob.y;
        peak = lifted;
        // This lane accumulates q rows 2*tg and 2*tg + 1 (the mma's N), whose softmax state lives
        // in lanes 8*tg and 8*tg + 4.
        const float2 rescale = make_float2(__shfl_sync(0xffffffffu, own, 8 * tg),
                                           __shfl_sync(0xffffffffu, own, 8 * tg + 4));
        value_positions(sm, buf, wide, prob, rescale, warp, group_id, tg);
        buf ^= 1;
    }
    const float2 folded = fold_warp_bands<GQA_GROUP>(sm, wide, acc, peak, denom, warp, group_id, tg);
    const float row_peak = folded.x;
    const float row_denom = folded.y;

    if (group_id < GQA_GROUP) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float2*>(out_row + 32 * warp + 8 * j + 2 * tg) =
                make_float2(__fdiv_rn(acc[j][0], row_denom), __fdiv_rn(acc[j][1], row_denom));
        if (warp == 0 && tg == 0)
            partial_lse[slot * lse_stride_b + kv_head * GQA_GROUP + group_id] =
                row_peak + log2f(row_denom);
    }
}

// ---- launch and dispatch ----

template <int GQA_GROUP>
void launch(const at::Tensor& q, const at::Tensor& side_k, const at::Tensor& side_v,
            const std::optional<at::Tensor>& scale_k, const std::optional<at::Tensor>& scale_v,
            const at::Tensor& slots, const at::Tensor& end, const at::Tensor& cold_end,
            at::Tensor& partial_out, at::Tensor& partial_lse, const at::Tensor& plan,
            const at::Tensor& q8_code, const at::Tensor& q8_grid, double sm_scale,
            double inv_sqrt_dim, int64_t sink, int64_t window, bool rotate_q) {
    constexpr size_t smem = sizeof(Smem<GQA_GROUP>);
    auto kernel = band_attention_kernel<GQA_GROUP>;
    static bool configured = [&] {
        C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
        return true;
    }();
    (void)configured;

    const int batch = static_cast<int>(q.size(0));
    const int kv_heads = static_cast<int>(side_k.size(2));

    kernel<<<dim3(kv_heads, batch), THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
        q8_code.data_ptr<int8_t>(), reinterpret_cast<const float2*>(q8_grid.data_ptr()),
        static_cast<int>(q.size(1)),
        reinterpret_cast<const int8_t*>(side_k.data_ptr()),
        reinterpret_cast<const int8_t*>(side_v.data_ptr()),
        reinterpret_cast<const __half*>(scale_k->data_ptr()),
        reinterpret_cast<const __half*>(scale_v->data_ptr()),
        side_k.stride(0), side_k.stride(1), side_k.stride(2),
        scale_k->stride(0), scale_k->stride(1), scale_k->stride(2),
        slots.data_ptr<int>(), end.data_ptr<int>(), cold_end.data_ptr<int>(), plan.data_ptr<int>(),
        partial_out.data_ptr<float>(), partial_out.stride(0), partial_out.stride(1),
        partial_lse.data_ptr<float>(), partial_lse.stride(0), static_cast<float>(sm_scale),
        static_cast<float>(inv_sqrt_dim), static_cast<int>(sink), static_cast<int>(window),
        rotate_q);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename... Args>
void dispatch_group(int group, Args&&... args) {
    if (group == 4) return launch<4>(std::forward<Args>(args)...);
    if (group == 8) return launch<8>(std::forward<Args>(args)...);
    TORCH_CHECK(false, "band attention has no instantiation for gqa_group=", group,
                "; the int4 rungs ship four and eight");
}

void band_attention(const at::Tensor& q, const at::Tensor& side_k, const at::Tensor& side_v,
                    const std::optional<at::Tensor>& side_scale_k,
                    const std::optional<at::Tensor>& side_scale_v, const at::Tensor& slots,
                    const at::Tensor& end, const at::Tensor& cold_end, int64_t sink,
                    int64_t window, double sm_scale, at::Tensor partial_out,
                    at::Tensor partial_lse, const at::Tensor& split_plan,
                    const at::Tensor& q8_code, const at::Tensor& q8_grid, bool rotate_q,
                    double inv_sqrt_dim) {
    const at::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "band attention expects a bf16 query");
    TORCH_CHECK(q.size(2) == HEAD_DIM, "band attention is specialized for head_dim ", HEAD_DIM);
    TORCH_CHECK(partial_out.scalar_type() == at::kFloat && partial_lse.scalar_type() == at::kFloat,
                "band attention accumulates the split partials in fp32");
    TORCH_CHECK(side_k.size(1) == sink + window,
                "the side pool holds ", side_k.size(1), " rows, not sink ", sink, " + window ",
                window);
    TORCH_CHECK(side_scale_k.has_value() && side_scale_v.has_value(),
                "band attention reads the int8 side through its scale pool");
    const int group = static_cast<int>(q.size(1) / side_k.size(2));
    dispatch_group(group, q, side_k, side_v, side_scale_k, side_scale_v, slots, end, cold_end,
                   partial_out, partial_lse, split_plan, q8_code, q8_grid, sm_scale, inv_sqrt_dim,
                   sink, window, rotate_q);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(kv4rl_int4_kv, m) {
    m.def("band_attention(Tensor q, Tensor side_k, Tensor side_v, Tensor? side_scale_k, "
          "Tensor? side_scale_v, Tensor slots, Tensor end, Tensor cold_end, int sink, int window, "
          "float sm_scale, Tensor(a!) partial_out, Tensor(b!) partial_lse, Tensor split_plan, "
          "Tensor q8_code, Tensor q8_grid, bool rotate_q, float inv_sqrt_dim) -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_int4_kv, CUDA, m) {
    m.impl("band_attention", &band_attention);
}
