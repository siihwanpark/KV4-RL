// Hoisted q8 query snap: a layer's query codes and grids, once for every decode CTA to read.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <torch/library.h>

#include "q8_snap.cuh"

namespace {

constexpr int HEAD_DIM = 128;
constexpr int THREADS_PER_HEAD = HEAD_DIM / kv4rl_q8::DIMS_PER_THREAD;

__global__ void q8_snap_kernel(const __nv_bfloat16* __restrict__ q, int64_t q_stride_b,
                               int64_t q_stride_h, int8_t* __restrict__ code,
                               float2* __restrict__ grid, int8_t* __restrict__ natural,
                               float2* __restrict__ natural_grid, int qo_heads, float sm_scale,
                               float inv_sqrt_dim, bool rotate_q) {
    const int batch = blockIdx.x, tid = threadIdx.x;
    const int head = tid / THREADS_PER_HEAD, quarter = tid % THREADS_PER_HEAD;

    float value[kv4rl_q8::DIMS_PER_THREAD];
    const __nv_bfloat16* src = q + static_cast<int64_t>(batch) * q_stride_b + head * q_stride_h
                             + quarter * kv4rl_q8::DIMS_PER_THREAD;
#pragma unroll
    for (int v = 0; v < kv4rl_q8::DIMS_PER_THREAD / 8; ++v) {
        const uint4 packed = *reinterpret_cast<const uint4*>(src + 8 * v);
        const __nv_bfloat16* eight = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
        for (int e = 0; e < 8; ++e) value[8 * v + e] = __bfloat162float(eight[e]);
    }
    if (rotate_q) kv4rl_q8::rotate_query_quarter(value, quarter);

    const int64_t row = static_cast<int64_t>(batch) * qo_heads + head;
    kv4rl_q8::snap_query_int8_row<true>(reinterpret_cast<uint8_t*>(code) + row * HEAD_DIM, grid + row,
                                       value, rotate_q ? inv_sqrt_dim : 1.0f, sm_scale, quarter,
                                       reinterpret_cast<uint8_t*>(natural) + row * HEAD_DIM,
                                       natural_grid + row);
}

void q8_snap(const at::Tensor& q, at::Tensor code, at::Tensor grid, at::Tensor natural,
             at::Tensor natural_grid, double sm_scale, double inv_sqrt_dim, bool rotate_q) {
    const at::cuda::CUDAGuard guard(q.device());
    const int batch = q.size(0), qo_heads = q.size(1);
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.size(2) == HEAD_DIM,
                "q8 snap takes the decode group's bf16 query at head_dim ", HEAD_DIM);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && q.stride(1) % 8 == 0,
                "q8 snap reads a head's quarter with 16 B loads");
    TORCH_CHECK(code.scalar_type() == at::kChar && grid.scalar_type() == at::kFloat,
                "q8 snap writes int8 codes and an fp32 (step, sum)");
    TORCH_CHECK(natural.scalar_type() == at::kChar && natural_grid.scalar_type() == at::kFloat,
                "q8 snap writes both orders as int8 codes beside an fp32 (step, sum)");
    for (const at::Tensor& codes : {code, natural})
        TORCH_CHECK(codes.is_contiguous() && codes.size(0) == batch && codes.size(1) == qo_heads &&
                    codes.size(2) == HEAD_DIM,
                    "q8 snap fills [batch, qo_heads, head_dim] codes in each order");
    for (const at::Tensor& g : {grid, natural_grid})
        TORCH_CHECK(g.is_contiguous() && g.size(0) == batch && g.size(1) == qo_heads &&
                    g.size(2) == 2, "q8 snap fills a [batch, qo_heads, 2] grid for each order");
    // The absmax and code sum cross a head's quad by full-warp shuffles: heads fill whole warps.
    TORCH_CHECK(qo_heads * THREADS_PER_HEAD % 32 == 0 && qo_heads * THREADS_PER_HEAD <= 1024,
                "q8 snap wants four threads a head in whole warps, got ", qo_heads, " heads");
    if (batch == 0) return;
    q8_snap_kernel<<<batch, qo_heads * THREADS_PER_HEAD, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
        code.data_ptr<int8_t>(), reinterpret_cast<float2*>(grid.data_ptr<float>()),
        natural.data_ptr<int8_t>(), reinterpret_cast<float2*>(natural_grid.data_ptr<float>()),
        qo_heads, static_cast<float>(sm_scale), static_cast<float>(inv_sqrt_dim), rotate_q);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(kv4rl_int4_kv, m) {
    m.def("q8_snap(Tensor q, Tensor(a!) code, Tensor(b!) grid, Tensor(c!) natural, "
          "Tensor(d!) natural_grid, float sm_scale, float inv_sqrt_dim, bool rotate_q) -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_int4_kv, CUDA, m) {
    m.impl("q8_snap", &q8_snap);
}
