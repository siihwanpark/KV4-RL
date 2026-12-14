// The band rung's KV write: new tokens become cold INT4 codes and, inside the band, int8 side rows.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <optional>
#include <torch/library.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int WARP = 32;
constexpr int PER_LANE = HEAD_DIM / WARP;
constexpr int WARPS_PER_BLOCK = 4;
// INT4 with one (scale, min) group per head; the wrapper refuses other layouts.
constexpr int QMAX = 15;
constexpr float INV_QMAX = 1.0f / 15.0f;
constexpr float SCALE_FLOOR = 1e-8f;
constexpr int Q8_MAX = 127;
constexpr float INV_Q8_MAX = 1.0f / 127.0f;
constexpr float Q8_FLOOR = 1e-12f;

static_assert(PER_LANE == 4, "a lane owns the pool's two code bytes");

__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
    for (int mask = WARP / 2; mask; mask >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask));
    return value;
}

__device__ __forceinline__ float warp_reduce_min(float value) {
#pragma unroll
    for (int mask = WARP / 2; mask; mask >>= 1)
        value = fminf(value, __shfl_xor_sync(0xffffffffu, value, mask));
    return value;
}



// Walsh-Hadamard over a head, four dims a lane: two in-lane stages, then shuffles with the low
// index taking the sum; normalization last, matching `triton.kv_quant` stage for stage.
__device__ __forceinline__ void warp_fwht(float (&x)[PER_LANE], int lane, float inv_sqrt_dim) {
#pragma unroll
    for (int h = 1; h < PER_LANE; h <<= 1)
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i)
            if ((i & h) == 0) {
                const float a = x[i], b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
#pragma unroll
    for (int step = 1; step < WARP; step <<= 1) {
        const bool low = (lane & step) == 0;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, x[i], step);
            x[i] = low ? x[i] + other : other - x[i];
        }
    }
#pragma unroll
    for (int i = 0; i < PER_LANE; ++i) x[i] *= inv_sqrt_dim;
}

struct Int4Row {
    uint8_t byte[PER_LANE / 2];
    __half scale;
    __half min;
};

// Must match `triton.kv_quant` bit for bit: `min` is rounded to fp16 before `scale` derives from
// it, and the divides are correctly rounded where --use_fast_math would approximate them.
__device__ __forceinline__ int int4_code(float value, float base, float step) {
    return min(max(__float2int_rn(__fdiv_rn(value - base, step)), 0), QMAX);
}

__device__ __forceinline__ Int4Row encode_int4(const float (&x)[PER_LANE]) {
    float lo = x[0], hi = x[0];
#pragma unroll
    for (int i = 1; i < PER_LANE; ++i) {
        lo = fminf(lo, x[i]);
        hi = fmaxf(hi, x[i]);
    }
    Int4Row row;
    row.min = __float2half_rn(warp_reduce_min(lo));
    const float base = __half2float(row.min);
    row.scale = __float2half_rn((warp_reduce_max(hi) - base) * INV_QMAX);
    const float step = fmaxf(__half2float(row.scale), SCALE_FLOOR);
#pragma unroll
    for (int i = 0; i < PER_LANE; i += 2)
        row.byte[i / 2] = static_cast<uint8_t>(int4_code(x[i], base, step)
                                               | (int4_code(x[i + 1], base, step) << 4));
    return row;
}

// A zero vector keeps a zero stored scale; the floor only guards the divide.
__device__ __forceinline__ float side_int8_step(const float (&x)[PER_LANE], __half& stored) {
    float absmax = fabsf(x[0]);
#pragma unroll
    for (int i = 1; i < PER_LANE; ++i) absmax = fmaxf(absmax, fabsf(x[i]));
    stored = __float2half_rn(warp_reduce_max(absmax) * INV_Q8_MAX);
    return fmaxf(__half2float(stored), Q8_FLOOR);
}

__device__ __forceinline__ int8_t side_int8_code(float value, float step) {
    return static_cast<int8_t>(min(max(__float2int_rn(__fdiv_rn(value, step)), -Q8_MAX), Q8_MAX));
}

// Byte `j` of token `slot` in its V block under the value mma's fragment order; nibbles must land
// exactly where `triton.kv_quant._v_fragment_offsets` puts them.
__device__ __forceinline__ int64_t v_fragment_offset(int j, int slot, int64_t code_stride_slot) {
    const int tile_row = (2 * (j / 16) + (j % 2)) * 8 + ((j / 2) % 8);
    const int addr = tile_row * 16 + ((slot % 8) / 2) * 4 + (slot / 8) + 2 * (slot % 2);
    return (addr / 64) * code_stride_slot + (addr % 64);
}

__global__ void band_write_kernel(
        const __nv_bfloat16* __restrict__ k, int64_t k_stride_token, int64_t k_stride_head,
        const __nv_bfloat16* __restrict__ v, int64_t v_stride_token, int64_t v_stride_head,
        uint8_t* __restrict__ codes, int64_t code_stride_page, int64_t code_stride_kv,
        int64_t code_stride_slot, int64_t code_stride_head,
        __half* __restrict__ meta, int64_t meta_stride_page, int64_t meta_stride_kv,
        int64_t meta_stride_slot, int64_t meta_stride_head,
        const int* __restrict__ batch_indices, const int* __restrict__ positions,
        const int* __restrict__ kv_indices, const int* __restrict__ kv_indptr,
        const int* __restrict__ kv_last_page_len,
        void* __restrict__ side, int64_t side_stride_kv, int64_t side_stride_row,
        int64_t side_stride_band, int64_t side_stride_head,
        __half* __restrict__ side_scale, int64_t scale_stride_kv, int64_t scale_stride_row,
        int64_t scale_stride_band, const int* __restrict__ slots,
        int nnz, int kv_heads, int page_size, int sink, int window, float inv_sqrt_dim) {
    const int lane = threadIdx.x;
    const int pair = blockIdx.x * WARPS_PER_BLOCK + threadIdx.y;
    if (pair >= nnz * kv_heads) return;
    const int token = pair / kv_heads, head = pair % kv_heads;
    const int seq = batch_indices[token], pos = positions[token];
    const int64_t page = kv_indices[kv_indptr[seq] + pos / page_size];
    const int slot = pos % page_size;

    float kf[PER_LANE], vf[PER_LANE];
#pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
        const int d = PER_LANE * lane + i;
        kf[i] = __bfloat162float(k[token * k_stride_token + head * k_stride_head + d]);
        vf[i] = __bfloat162float(v[token * v_stride_token + head * v_stride_head + d]);
    }

    // No side pool means a codes-only write.
    bool store_side = side != nullptr;
    int64_t side_row = 0, scale_row = 0;
    if (store_side) {
        // `end` comes from the device CSR, so a captured replay re-derives the band.
        const int end = (kv_indptr[seq + 1] - kv_indptr[seq] - 1) * page_size
                        + kv_last_page_len[seq];
        // Tokens outside the band own no side row; the branch is warp-uniform.
        store_side = pos < sink || pos >= end - window;
        if (store_side) {
            const int ring = window > 0 ? window : 1;
            const int64_t row = slots[seq];
            const int band = pos < sink ? pos : sink + (pos - sink) % ring;
            side_row = row * side_stride_row + band * side_stride_band + head * side_stride_head;
            scale_row = row * scale_stride_row + band * scale_stride_band + head;
        }
    }
    // Side codes: V in the model's basis, K (below) in the rotated basis the cold codes use.
    if (store_side) {
        __half stored;
        const float step = side_int8_step(vf, stored);
        auto* rows = static_cast<int8_t*>(side);
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i)
            rows[side_row + side_stride_kv + PER_LANE * lane + i] = side_int8_code(vf[i], step);
        if (lane == 0) side_scale[scale_row + scale_stride_kv] = stored;
    }

    warp_fwht(kf, lane, inv_sqrt_dim);
    if (store_side) {
        __half stored;
        const float step = side_int8_step(kf, stored);
        auto* rows = static_cast<int8_t*>(side);
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i)
            rows[side_row + PER_LANE * lane + i] = side_int8_code(kf[i], step);
        if (lane == 0) side_scale[scale_row] = stored;
    }

    const Int4Row k_row = encode_int4(kf), v_row = encode_int4(vf);
    uint8_t* k_codes = codes + page * code_stride_page + slot * code_stride_slot
                       + head * code_stride_head;
    uint8_t* v_codes = codes + page * code_stride_page + code_stride_kv + head * code_stride_head;
#pragma unroll
    for (int i = 0; i < PER_LANE / 2; ++i) {
        const int j = (PER_LANE / 2) * lane + i;
        k_codes[j] = k_row.byte[i];
        v_codes[v_fragment_offset(j, slot, code_stride_slot)] = v_row.byte[i];
    }
    if (lane == 0) {
        __half* k_meta = meta + page * meta_stride_page + slot * meta_stride_slot
                         + head * meta_stride_head;
        k_meta[0] = k_row.scale;
        k_meta[1] = k_row.min;
        k_meta[meta_stride_kv] = v_row.scale;
        k_meta[meta_stride_kv + 1] = v_row.min;
    }
}

void launch(const at::Tensor& k, const at::Tensor& v, at::Tensor& codes, at::Tensor& meta,
            const at::Tensor& batch_indices, const at::Tensor& positions,
            const at::Tensor& kv_indices, const at::Tensor& kv_indptr,
            const at::Tensor& kv_last_page_len, const std::optional<at::Tensor>& side,
            const std::optional<at::Tensor>& side_scale, const std::optional<at::Tensor>& slots,
            int64_t sink, int64_t window, double inv_sqrt_dim) {
    const int nnz = k.size(0), kv_heads = k.size(1), page_size = codes.size(2);
    const int warps = nnz * kv_heads;
    void* side_rows = nullptr;
    __half* scale_rows = nullptr;
    const int* slot_map = nullptr;
    int64_t side_strides[4] = {0, 0, 0, 0}, scale_strides[3] = {0, 0, 0};
    if (side.has_value()) {
        side_rows = side->data_ptr();
        slot_map = slots->data_ptr<int>();
        for (int i = 0; i < 4; ++i) side_strides[i] = side->stride(i);
    }
    if (side_scale.has_value()) {
        scale_rows = reinterpret_cast<__half*>(side_scale->data_ptr());
        for (int i = 0; i < 3; ++i) scale_strides[i] = side_scale->stride(i);
    }
    band_write_kernel<<<dim3((warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), dim3(WARP, WARPS_PER_BLOCK), 0,
           at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), k.stride(1),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()), v.stride(0), v.stride(1),
            codes.data_ptr<uint8_t>(), codes.stride(0), codes.stride(1), codes.stride(2),
            codes.stride(3),
            reinterpret_cast<__half*>(meta.data_ptr()), meta.stride(0), meta.stride(1),
            meta.stride(2), meta.stride(3),
            batch_indices.data_ptr<int>(), positions.data_ptr<int>(), kv_indices.data_ptr<int>(),
            kv_indptr.data_ptr<int>(), kv_last_page_len.data_ptr<int>(),
            side_rows, side_strides[0], side_strides[1], side_strides[2], side_strides[3],
            scale_rows, scale_strides[0], scale_strides[1], scale_strides[2], slot_map,
            nnz, kv_heads, page_size, static_cast<int>(sink), static_cast<int>(window),
            static_cast<float>(inv_sqrt_dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void band_write(const at::Tensor& k, const at::Tensor& v, at::Tensor codes, at::Tensor meta,
                const at::Tensor& batch_indices, const at::Tensor& positions,
                const at::Tensor& kv_indices, const at::Tensor& kv_indptr,
                const at::Tensor& kv_last_page_len, std::optional<at::Tensor> side,
                std::optional<at::Tensor> side_scale, std::optional<at::Tensor> slots,
                double inv_sqrt_dim, int64_t sink, int64_t window, bool rotate_k) {
    const at::cuda::CUDAGuard guard(k.device());
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16,
                "the band write takes bf16 K and V");
    TORCH_CHECK(k.size(2) == HEAD_DIM && v.sizes() == k.sizes(),
                "the band write is specialized for head_dim ", HEAD_DIM);
    TORCH_CHECK(k.stride(2) == 1 && v.stride(2) == 1, "a head's dims must be contiguous");
    TORCH_CHECK(codes.scalar_type() == at::kByte && meta.scalar_type() == at::kHalf,
                "the band write fills a uint8 code pool and an fp16 (scale, min) pool");
    TORCH_CHECK(codes.size(4) * 2 == HEAD_DIM && meta.size(4) == 1 && meta.size(5) == 2
                    && meta.stride(5) == 1,
                "the band write is INT4 with one (scale, min) group per head, the pair adjacent");
    TORCH_CHECK(rotate_k, "the band write stores rotated K and fragment-ordered V, got rotate_k=",
                rotate_k);
    if (side.has_value()) {
        TORCH_CHECK(slots.has_value(), "a side pool needs the slot map naming each sequence's row");
        TORCH_CHECK(side->size(0) == 2 && side->size(3) == k.size(1) && side->size(4) == HEAD_DIM,
                    "the side pool holds K and V over the band's rows of this head geometry");
        TORCH_CHECK(side->stride(4) == 1, "a side row's dims must be contiguous");
        TORCH_CHECK(side->size(1) > slots->numel(),
                    "the side pool holds ", side->size(1), " rows for ", slots->numel(),
                    " sequences, leaving no discard row above them");
        TORCH_CHECK(side->scalar_type() == at::kChar, "an int8 band stores its rows as int8");
        TORCH_CHECK(side_scale.has_value() && side_scale->scalar_type() == at::kHalf,
                    "an int8 band needs its fp16 scale ring");
        TORCH_CHECK(side_scale->sizes() == side->sizes().slice(0, 4)
                        && side_scale->stride(3) == 1,
                    "the scale ring holds one fp16 per (K or V, row, band position, kv head)");
    }

    launch(k, v, codes, meta, batch_indices, positions, kv_indices, kv_indptr, kv_last_page_len,
           side, side_scale, slots, sink, window, inv_sqrt_dim);
}

}  // namespace

// A fragment: `int4_kv_decode.cu` opens the namespace, and one library may be declared once.
TORCH_LIBRARY_FRAGMENT(kv4rl_int4_kv, m) {
    m.def("band_write(Tensor k, Tensor v, Tensor(a!) codes, Tensor(b!) meta, Tensor batch_indices, "
          "Tensor positions, Tensor kv_indices, Tensor kv_indptr, Tensor kv_last_page_len, "
          "Tensor(c!)? side, Tensor(d!)? side_scale, Tensor? slots, float inv_sqrt_dim, int sink, "
          "int window, bool rotate_k) -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_int4_kv, CUDA, m) {
    m.impl("band_write", &band_write);
}
