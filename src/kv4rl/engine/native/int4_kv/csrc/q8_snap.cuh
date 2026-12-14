// The q8 rung's query snap: fp32 rotation onto the symmetric absmax/127 int8 grid, two byte orders.
#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace kv4rl_q8 {

// A reciprocal multiply, as torch's CUDA backend divides by a scalar: under --use_fast_math a plain
// `absmax / 127.0f` becomes an approximate reciprocal and flips codes against the reference.
constexpr float INV_Q8_MAX = 1.0f / 127.0f;
constexpr int DIMS_PER_THREAD = 32;

// Unnormalized Walsh-Hadamard over one q head: in-thread stages, then two shuffle stages across the
// quad. Normalization is applied in the snap as ``norm``, which keeps the codes the reference's.
__device__ __forceinline__ void rotate_query_quarter(float (&value)[DIMS_PER_THREAD], int quarter) {
#pragma unroll
    for (int h = 1; h < DIMS_PER_THREAD; h <<= 1)
#pragma unroll
        for (int i = 0; i < DIMS_PER_THREAD; ++i)
            if ((i & h) == 0) {
                const float a = value[i], b = value[i + h];
                value[i] = a + b;
                value[i + h] = a - b;
            }
#pragma unroll
    for (int step = 1; step < 128 / DIMS_PER_THREAD; step <<= 1) {
        const bool low = (quarter & step) == 0;
#pragma unroll
        for (int i = 0; i < DIMS_PER_THREAD; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, value[i], step);
            value[i] = low ? value[i] + other : other - value[i];
        }
    }
}

// Snaps the fp32 rotation, not a bf16 rounding of it, so the codes match the reference exactly.
// grid = (step * sm_scale, step * sm_scale * sum(codes)); natural_grid omits sm_scale.
template <bool NATURAL = false>
__device__ __forceinline__ void snap_query_int8_row(uint8_t* code, float2* grid,
                                                    const float (&value)[DIMS_PER_THREAD],
                                                    float norm, float sm_scale, int quarter,
                                                    uint8_t* natural = nullptr,
                                                    float2* natural_grid = nullptr) {
    float absmax = 0.0f;
#pragma unroll
    for (int i = 0; i < DIMS_PER_THREAD; ++i) absmax = fmaxf(absmax, fabsf(value[i] * norm));
    // The grid is the whole row's, so the head's quad shares one absmax.
    absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 1));
    absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 2));
    const float step = absmax * INV_Q8_MAX;

    // ``code`` order: dim 32*quarter + 8*tile + 2*index + parity at byte 32*tile + 8*quarter +
    // 4*parity + index, where the integer B fragment reads it; ``natural`` is plain dim order.
    uint32_t packed[8] = {};
    uint32_t plain[8] = {};
    int row_sum = 0;
#pragma unroll
    for (int i = 0; i < DIMS_PER_THREAD; ++i) {
        const int code_i = step > 0.0f ? __float2int_rn(__fdiv_rn(value[i] * norm, step)) : 0;
        const int slot = (i & ~7) + 4 * (i & 1) + ((i >> 1) & 3);
        packed[slot >> 2] |= static_cast<uint32_t>(code_i & 0xff) << (8 * (slot & 3));
        if constexpr (NATURAL) plain[i >> 2] |= static_cast<uint32_t>(code_i & 0xff) << (8 * (i & 3));
        row_sum += code_i;
    }
#pragma unroll
    for (int tile = 0; tile < 4; ++tile)
        *reinterpret_cast<uint2*>(&code[32 * tile + 8 * quarter]) =
            make_uint2(packed[2 * tile], packed[2 * tile + 1]);
    if constexpr (NATURAL) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
            *reinterpret_cast<uint4*>(&natural[DIMS_PER_THREAD * quarter + 16 * half]) =
                make_uint4(plain[4 * half], plain[4 * half + 1], plain[4 * half + 2],
                           plain[4 * half + 3]);
    }
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 1);
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 2);
    if (quarter == 0) {
        const float sq = step * sm_scale;
        const float sum = __int2float_rn(row_sum);
        *grid = make_float2(sq, sq * sum);
        if constexpr (NATURAL) *natural_grid = make_float2(step, step * sum);
    }
}

}  // namespace kv4rl_q8
