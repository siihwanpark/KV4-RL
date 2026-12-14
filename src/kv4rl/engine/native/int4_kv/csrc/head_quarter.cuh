// One head's quarter (32 dims) a thread: the inverse Walsh-Hadamard, side-row widening, bf16 store.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace kv4rl_head {

constexpr int HEAD_DIM = 128;
constexpr int DIMS_PER_THREAD = 32;
constexpr int LANES_PER_HEAD = HEAD_DIM / DIMS_PER_THREAD;

// Unnormalized, and its own inverse; the caller applies 1/sqrt(d) at its store. ``quad`` masks the
// four lanes owning this head: upper quads may have no head and never join the exchange.
__device__ __forceinline__ void inverse_rotate(float (&value)[DIMS_PER_THREAD], int quarter,
                                               unsigned quad) {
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
    for (int step = 1; step < LANES_PER_HEAD; step <<= 1) {
        const bool low = (quarter & step) == 0;
#pragma unroll
        for (int i = 0; i < DIMS_PER_THREAD; ++i) {
            const float other = __shfl_xor_sync(quad, value[i], step);
            value[i] = low ? value[i] + other : other - value[i];
        }
    }
}

__device__ __forceinline__ float side_value(const __nv_bfloat16* row, int d, float scale) {
    return __bfloat162float(row[d]) * scale;
}

__device__ __forceinline__ float side_value(const int8_t* row, int d, float scale) {
    return static_cast<float>(row[d]) * scale;
}

__device__ __forceinline__ void store_head_quarter(__nv_bfloat16* dst,
                                                   const float (&value)[DIMS_PER_THREAD],
                                                   float norm) {
#pragma unroll
    for (int v = 0; v < DIMS_PER_THREAD / 8; ++v) {
        uint4 packed;
        unsigned* word = reinterpret_cast<unsigned*>(&packed);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const __nv_bfloat162 pair = __floats2bfloat162_rn(
                value[8 * v + 2 * e] * norm, value[8 * v + 2 * e + 1] * norm);
            word[e] = *reinterpret_cast<const unsigned*>(&pair);
        }
        *reinterpret_cast<uint4*>(dst + 8 * v) = packed;
    }
}

}  // namespace kv4rl_head
