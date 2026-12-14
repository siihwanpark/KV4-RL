// Ragged prefill K/V: the restored cached prefix (side pool or INT4 codes), then the raw chunk.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <optional>
#include <torch/library.h>
#include <type_traits>

#include "head_quarter.cuh"

namespace {

using kv4rl_head::DIMS_PER_THREAD;
using kv4rl_head::HEAD_DIM;
using kv4rl_head::LANES_PER_HEAD;
using kv4rl_head::inverse_rotate;
using kv4rl_head::side_value;
using kv4rl_head::store_head_quarter;

constexpr int WARP = 32;
constexpr int CODES_PER_HEAD = HEAD_DIM / 2;          // an INT4 head is one byte per two dims
constexpr int CODES_PER_THREAD = DIMS_PER_THREAD / 2;
// A warp per position, four to a block, rather than one tiny CTA per assembled token.
constexpr int POSITIONS_PER_BLOCK = 4;

struct Assembly {
    const uint8_t* codes;
    const __half* meta;
    const void* side;
    const __half* side_scale;
    const __nv_bfloat16* raw_k;
    const __nv_bfloat16* raw_v;
    __nv_bfloat16* key;
    __nv_bfloat16* value;
    const int* kv_indptr;
    const int* qo_indptr;
    const int* prefix_lens;
    const int* page_indptr;
    const int* page_indices;
    const int* slots;
    int requests;
    int positions;
    // Eight-bit code rows when true, else four-bit; a runtime flag since this runs once per chunk.
    bool wide_codes;
    int kv_heads;
    int page_size;
    int sink;
    int window;
    int64_t side_rows;
    int64_t k_row_stride;
    int64_t v_row_stride;
    float inv_sqrt_dim;
};

__device__ __forceinline__ void copy_head_quarter(__nv_bfloat16* dst, const __nv_bfloat16* src) {
#pragma unroll
    for (int v = 0; v < DIMS_PER_THREAD / 8; ++v)
        *reinterpret_cast<uint4*>(dst + 8 * v) = *reinterpret_cast<const uint4*>(src + 8 * v);
}

template <typename Side>
__device__ __forceinline__ void load_side(float (&value)[DIMS_PER_THREAD], const Side* side,
                                          const __half* scale, int64_t row, int head, int kv_heads,
                                          int quarter) {
    const int64_t base = (row * kv_heads + head) * HEAD_DIM;
    const float step = scale == nullptr ? 1.0f : __half2float(scale[row * kv_heads + head]);
#pragma unroll
    for (int i = 0; i < DIMS_PER_THREAD; ++i)
        value[i] = side_value(side + base, quarter * DIMS_PER_THREAD + i, step);
}

// Dequantizes one (page slot, kv head) on its stored (scale, min). ``fragment`` V bytes sit in the
// decode's mma order (`triton.kv_quant._v_fragment_offsets`), so they are gathered one by one.
__device__ __forceinline__ void load_cold(float (&value)[DIMS_PER_THREAD], const uint8_t* codes,
                                          const __half* meta, int64_t page, int slot, int kv,
                                          int head, int kv_heads, int page_size, int quarter,
                                          bool fragment, bool wide) {
    const int row_bytes = wide ? HEAD_DIM : CODES_PER_HEAD;
    const int64_t slot_stride = static_cast<int64_t>(kv_heads) * row_bytes;
    const int64_t kv_stride = static_cast<int64_t>(page_size) * slot_stride;
    const uint8_t* block = codes + (page * 2 + kv) * kv_stride
                           + static_cast<int64_t>(head) * row_bytes;
    const __half* group = meta + (((page * 2 + kv) * page_size + slot) * kv_heads + head) * 2;
    const float scale = __half2float(group[0]), least = __half2float(group[1]);

    union {
        uint4 vector;
        uint8_t byte[CODES_PER_THREAD];
    } code;
    if (wide) {
        // Eight-bit codes sit in the decode's read orders: K in q8's byte order, V in the widened
        // fragment order. Gathered per element; this runs once per chunk.
#pragma unroll
        for (int i = 0; i < DIMS_PER_THREAD; ++i) {
            const int d = quarter * DIMS_PER_THREAD + i;
            int addr;
            if (fragment) {
                const int j = d / 2;
                const int tile_row = (2 * (j / 16) + (j % 2)) * 8 + ((j / 2) % 8);
                const int four = tile_row * 16 + ((slot % 8) / 2) * 4 + slot / 8 + 2 * (slot % 2);
                const int off = four % 64;
                addr = (four / 64) * HEAD_DIM + 8 * (off / 4) + (off % 4) + 4 * (d % 2);
            } else {
                const int q = d / 32, t = (d % 32) / 8, r = d % 8;
                addr = slot * HEAD_DIM + 32 * t + 8 * q + 4 * (r % 2) + ((r / 2) % 4);
            }
            const uint8_t c = block[(addr / HEAD_DIM) * slot_stride + addr % HEAD_DIM];
            value[i] = static_cast<float>(c) * scale + least;
        }
        return;
    }
    if (fragment) {
#pragma unroll
        for (int i = 0; i < CODES_PER_THREAD; ++i) {
            const int j = quarter * CODES_PER_THREAD + i;
            const int tile_row = (2 * (j / 16) + (j % 2)) * 8 + ((j / 2) % 8);
            const int addr = tile_row * 16 + ((slot % 8) / 2) * 4 + slot / 8 + 2 * (slot % 2);
            code.byte[i] = block[(addr / CODES_PER_HEAD) * slot_stride + addr % CODES_PER_HEAD];
        }
    } else {
        code.vector = *reinterpret_cast<const uint4*>(
            block + slot * slot_stride + quarter * CODES_PER_THREAD);
    }
#pragma unroll
    for (int i = 0; i < CODES_PER_THREAD; ++i) {
        value[2 * i] = static_cast<float>(code.byte[i] & 0xf) * scale + least;
        value[2 * i + 1] = static_cast<float>(code.byte[i] >> 4) * scale + least;
    }
}

template <typename Side>
__global__ void prefill_assemble_kernel(Assembly a) {
    const int position = blockIdx.x * POSITIONS_PER_BLOCK + threadIdx.y;
    if (position >= a.positions) return;

    // Binary search of the destination CSR; a lookup table would need one host entry per token.
    int low = 0, high = a.requests;
    while (low + 1 < high) {
        const int mid = (low + high) >> 1;
        if (a.kv_indptr[mid] <= position) low = mid; else high = mid;
    }
    const int request = low;
    const int length = a.kv_indptr[request + 1] - a.kv_indptr[request];
    const int prefix = a.prefix_lens[request];
    const int t = position - a.kv_indptr[request];

    const int lane = threadIdx.x, quarter = lane % LANES_PER_HEAD;
    const unsigned quad = 0xfu << (lane & ~(LANES_PER_HEAD - 1));
    const int64_t row = static_cast<int64_t>(position) * a.kv_heads * HEAD_DIM;
    __nv_bfloat16* const out[2] = {a.key + row, a.value + row};

    if (t >= prefix) {
        const int64_t source = a.qo_indptr[request] + (t - prefix);
        const __nv_bfloat16* const raw[2] = {a.raw_k + source * a.k_row_stride,
                                             a.raw_v + source * a.v_row_stride};
        for (int head = lane / LANES_PER_HEAD; head < a.kv_heads; head += WARP / LANES_PER_HEAD) {
            const int offset = head * HEAD_DIM + quarter * DIMS_PER_THREAD;
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) copy_head_quarter(out[kv] + offset, raw[kv] + offset);
        }
        return;
    }

    // Side pool for the sink and the last `window` of the post-write length: this chunk already
    // evicted older ring rows, whose positions restore from the INT4 codes.
    const bool from_side = t < a.sink || t >= max(a.sink, length - a.window);
    const int64_t side_row = static_cast<int64_t>(a.slots[request]) * (a.sink + a.window)
                             + (t < a.sink ? t : a.sink + (t - a.sink) % max(a.window, 1));
    const int64_t page = from_side ? 0 : a.page_indices[a.page_indptr[request] + t / a.page_size];
    const int slot = t % a.page_size;
    // Only an int8 side row comes back through the butterfly; the side-less instantiation's
    // placeholder type is never read. Cold K is rotated at every width.
    constexpr bool SIDE_ROTATE = std::is_same_v<Side, int8_t>;

    for (int head = lane / LANES_PER_HEAD; head < a.kv_heads; head += WARP / LANES_PER_HEAD) {
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            float value[DIMS_PER_THREAD];
            if (from_side)
                load_side(value, reinterpret_cast<const Side*>(a.side), a.side_scale,
                          kv * a.side_rows + side_row, head, a.kv_heads, quarter);
            else
                load_cold(value, a.codes, a.meta, page, slot, kv, head, a.kv_heads, a.page_size,
                          quarter, kv == 1, a.wide_codes);

            float norm = 1.0f;
            if (kv == 0 && (from_side ? SIDE_ROTATE : true)) {
                inverse_rotate(value, quarter, quad);
                norm = a.inv_sqrt_dim;
            }
            store_head_quarter(out[kv] + head * HEAD_DIM + quarter * DIMS_PER_THREAD, value, norm);
        }
    }
}

template <typename Side>
void launch(const Assembly& a) {
    const int blocks = (a.positions + POSITIONS_PER_BLOCK - 1) / POSITIONS_PER_BLOCK;
    prefill_assemble_kernel<Side>
        <<<blocks, dim3(WARP, POSITIONS_PER_BLOCK), 0, at::cuda::getCurrentCUDAStream()>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prefill_assemble(const at::Tensor& codes, const at::Tensor& meta,
                      const std::optional<at::Tensor>& side,
                      const std::optional<at::Tensor>& side_scale, const at::Tensor& raw_k,
                      const at::Tensor& raw_v, at::Tensor key, at::Tensor value,
                      const at::Tensor& kv_indptr, const at::Tensor& qo_indptr,
                      const at::Tensor& prefix_lens, const at::Tensor& page_indptr,
                      const at::Tensor& page_indices, const at::Tensor& slots, int64_t sink,
                      int64_t window, double inv_sqrt_dim, bool rotate_k) {
    const at::cuda::CUDAGuard guard(key.device());
    // The layout is derived from the shape, so both halves must be contiguous: a strided operand is
    // refused rather than addressed wrongly.
    TORCH_CHECK(key.scalar_type() == at::kBFloat16 && key.dim() == 3 && key.size(2) == HEAD_DIM &&
                key.sizes() == value.sizes() && key.is_contiguous() && value.is_contiguous(),
                "the assemble writes a contiguous bf16 [positions, kv heads, ", HEAD_DIM,
                "] pair, got ", key.scalar_type(), " ", key.sizes(), key.strides(), " / ",
                value.sizes(), value.strides());
    TORCH_CHECK(raw_k.scalar_type() == at::kBFloat16 && raw_v.scalar_type() == at::kBFloat16 &&
                raw_k.size(1) == key.size(1) && raw_v.size(1) == key.size(1) &&
                raw_k.stride(1) == HEAD_DIM && raw_v.stride(1) == HEAD_DIM &&
                raw_k.stride(2) == 1 && raw_v.stride(2) == 1,
                "the assemble copies the current chunk at the caller's ROW stride and reads a head "
                "as a run, got k ", raw_k.sizes(), raw_k.strides(), " v ", raw_v.sizes(),
                raw_v.strides());
    // The copy moves a head's quarter in 16 B chunks, so a fused-qkv slice has to arrive on that
    // boundary rather than land shifted by a projection width that is not one.
    TORCH_CHECK(raw_k.stride(0) % 8 == 0 && raw_v.stride(0) % 8 == 0 &&
                reinterpret_cast<uintptr_t>(raw_k.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(raw_v.data_ptr()) % 16 == 0,
                "the assemble copies 16 B at a time; k at ", raw_k.data_ptr(), " stride ",
                raw_k.strides(), " and v at ", raw_v.data_ptr(), " stride ", raw_v.strides(),
                " are not aligned for it");
    TORCH_CHECK(codes.is_contiguous() && meta.is_contiguous() && codes.dim() == 5 &&
                codes.size(1) == 2 && codes.size(3) == key.size(1) &&
                (codes.size(4) == HEAD_DIM / 2 || codes.size(4) == HEAD_DIM) &&
                meta.dim() == 6 && meta.size(4) == 1,
                "the assemble restores from a contiguous INT [blocks, 2, page, kv heads, ",
                HEAD_DIM / 2, "] pool with one group per head, got ", codes.sizes(), " / ",
                meta.sizes());
    TORCH_CHECK(kv_indptr.scalar_type() == at::kInt && qo_indptr.scalar_type() == at::kInt &&
                prefix_lens.scalar_type() == at::kInt && page_indptr.scalar_type() == at::kInt &&
                page_indices.scalar_type() == at::kInt && slots.scalar_type() == at::kInt &&
                kv_indptr.is_contiguous() && qo_indptr.is_contiguous() &&
                prefix_lens.is_contiguous() && page_indptr.is_contiguous() &&
                page_indices.is_contiguous() && slots.is_contiguous() &&
                kv_indptr.numel() == prefix_lens.numel() + 1 &&
                page_indptr.numel() == prefix_lens.numel() + 1 &&
                slots.numel() == prefix_lens.numel(),
                "the assemble takes int32 per-request metadata: a destination and a page CSR over "
                "the ", prefix_lens.numel(), " requests its prefix lengths name");
    TORCH_CHECK(rotate_k, "the assemble restores rotated K and fragment-ordered V, got rotate_k=",
                rotate_k);
    if (key.size(0) == 0) return;

    Assembly a{};
    a.codes = codes.data_ptr<uint8_t>();
    a.meta = reinterpret_cast<const __half*>(meta.data_ptr());
    a.side_scale = nullptr;
    a.raw_k = reinterpret_cast<const __nv_bfloat16*>(raw_k.data_ptr());
    a.raw_v = reinterpret_cast<const __nv_bfloat16*>(raw_v.data_ptr());
    a.key = reinterpret_cast<__nv_bfloat16*>(key.data_ptr());
    a.value = reinterpret_cast<__nv_bfloat16*>(value.data_ptr());
    a.kv_indptr = kv_indptr.data_ptr<int>();
    a.qo_indptr = qo_indptr.data_ptr<int>();
    a.prefix_lens = prefix_lens.data_ptr<int>();
    a.page_indptr = page_indptr.data_ptr<int>();
    a.page_indices = page_indices.data_ptr<int>();
    a.slots = slots.data_ptr<int>();
    a.requests = static_cast<int>(prefix_lens.numel());
    a.positions = static_cast<int>(key.size(0));
    const int64_t row_bytes = codes.size(4);
    TORCH_CHECK(row_bytes == HEAD_DIM / 2 || row_bytes == HEAD_DIM,
                "prefill assemble reads a 64 B (4-bit) or 128 B (8-bit) code row, got ", row_bytes);
    a.wide_codes = row_bytes == HEAD_DIM;
    a.kv_heads = static_cast<int>(key.size(1));
    a.page_size = static_cast<int>(codes.size(2));
    a.sink = static_cast<int>(sink);
    a.window = static_cast<int>(window);
    a.side_rows = 0;
    a.k_row_stride = raw_k.stride(0);
    a.v_row_stride = raw_v.stride(0);
    a.inv_sqrt_dim = static_cast<float>(inv_sqrt_dim);

    if (!side.has_value()) {
        // No band: every old position restores from the codes, so the side type is a placeholder.
        TORCH_CHECK(sink + window == 0, "a rung with a band of ", sink + window,
                    " rows needs its side pool to restore the prefix's exact ends");
        a.side = nullptr;
        return launch<__nv_bfloat16>(a);
    }
    TORCH_CHECK(side->dim() == 5 && side->size(0) == 2 && side->size(2) == sink + window &&
                side->size(3) == key.size(1) && side->size(4) == HEAD_DIM && side->is_contiguous(),
                "the assemble reads a contiguous [2, slots, ", sink + window,
                ", kv heads, ", HEAD_DIM, "] side pool, got ", side->sizes());
    a.side = side->data_ptr();
    a.side_rows = side->size(1) * side->size(2);

    TORCH_CHECK(side_scale.has_value() && side_scale->scalar_type() == at::kHalf &&
                side_scale->is_contiguous() &&
                side_scale->sizes() == side->sizes().slice(0, 4),
                "an int8 band is dequantized by its own fp16 row scale, shaped like the pool "
                "without the head dim");
    a.side_scale = reinterpret_cast<const __half*>(side_scale->data_ptr());
    launch<int8_t>(a);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(kv4rl_int4_kv, m) {
    m.def("prefill_assemble(Tensor codes, Tensor meta, Tensor? side, Tensor? side_scale, "
          "Tensor raw_k, Tensor raw_v, Tensor(a!) key, Tensor(b!) value, Tensor kv_indptr, "
          "Tensor qo_indptr, Tensor prefix_lens, Tensor page_indptr, Tensor page_indices, "
          "Tensor slots, int sink, int window, float inv_sqrt_dim, bool rotate_k) -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_int4_kv, CUDA, m) {
    m.impl("prefill_assemble", &prefill_assemble);
}
