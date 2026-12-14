// Band step metadata in one launch: the CSR cut to the int4 keys, plus end/cold_end/active.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {

// One thread per sequence, so this is also the largest block; it matches the engine's slot limit.
constexpr int PLAN_BATCH_MAX = 1024;

__device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Negative for a padding row with no pages; the band readers treat that as "no live position", so
// it is published unclamped.
__device__ __forceinline__ int seq_depth(const int* __restrict__ kv_indptr,
                                         const int* __restrict__ kv_last_page_len, int i,
                                         int page_size) {
    return (kv_indptr[i + 1] - kv_indptr[i] - 1) * page_size + kv_last_page_len[i];
}

// One CTA per sequence, each rescanning the batch: redundant, but no second launch or cross-CTA
// handshake in a captured graph. It reads only the device CSR, so the step stays capturable.
__global__ void band_publish_kernel(const int* __restrict__ kv_indptr,
                                    const int* __restrict__ kv_indices,
                                    const int* __restrict__ kv_last_page_len,
                                    int* __restrict__ out_indptr, int* __restrict__ out_indices,
                                    int* __restrict__ out_last_page_len, int* __restrict__ out_end,
                                    int* __restrict__ out_cold_end, int* __restrict__ out_active,
                                    int batch, int page_size, int sink, int window) {
    extern __shared__ int scan[];
    __shared__ int my_pages, my_dst;
    const int row = blockIdx.x, tid = threadIdx.x;

    const int depth = tid < batch ? seq_depth(kv_indptr, kv_last_page_len, tid, page_size) : 0;
    scan[tid] = tid < batch ? ceil_div(max(depth - (sink + window), 0), page_size) : 0;
    __syncthreads();
    // Every CTA needs the whole prefix of page counts to place its own truncated run.
    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        const int add = tid >= offset ? scan[tid - offset] : 0;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }

    if (tid == 0) {
        const int end = seq_depth(kv_indptr, kv_last_page_len, row, page_size);
        const int kept = max(end - (sink + window), 0);
        my_pages = ceil_div(kept, page_size);
        my_dst = scan[row] - my_pages;
        const int active = min(window, max(end - sink, 0));
        if (row == 0) out_indptr[0] = 0;
        out_indptr[row + 1] = scan[row];
        out_last_page_len[row] = my_pages > 0 ? kept - (my_pages - 1) * page_size : 0;
        out_end[row] = end;
        out_cold_end[row] = max(sink, end - active);
        out_active[row] = active;
    }
    __syncthreads();

    // The quantized range opens at a page boundary (`sink` is a page multiple, which the engine
    // enforces), so the truncated row is the source row less that prefix.
    const int src = kv_indptr[row] + sink / page_size;
    for (int i = tid; i < my_pages; i += blockDim.x) out_indices[my_dst + i] = kv_indices[src + i];
}

void band_publish(const at::Tensor& kv_indptr, const at::Tensor& kv_indices,
                  const at::Tensor& kv_last_page_len, at::Tensor out_indptr,
                  at::Tensor out_indices, at::Tensor out_last_page_len, at::Tensor out_end,
                  at::Tensor out_cold_end, at::Tensor out_active, int64_t batch_size,
                  int64_t page_size, int64_t sink, int64_t window) {
    const at::cuda::CUDAGuard guard(kv_indptr.device());
    const int batch = static_cast<int>(batch_size);
    TORCH_CHECK(batch > 0 && batch <= PLAN_BATCH_MAX,
                "band publish scans the batch inside one CTA, which holds ", PLAN_BATCH_MAX,
                " sequences; got ", batch);
    TORCH_CHECK(kv_indptr.scalar_type() == at::kInt && kv_indices.scalar_type() == at::kInt &&
                kv_last_page_len.scalar_type() == at::kInt && out_indptr.scalar_type() == at::kInt &&
                out_indices.scalar_type() == at::kInt &&
                out_last_page_len.scalar_type() == at::kInt && out_end.scalar_type() == at::kInt &&
                out_cold_end.scalar_type() == at::kInt && out_active.scalar_type() == at::kInt,
                "band publish reads and writes int32 CSRs");
    TORCH_CHECK(kv_indptr.numel() >= batch + 1 && out_indptr.numel() >= batch + 1 &&
                kv_last_page_len.numel() >= batch && out_last_page_len.numel() >= batch &&
                out_end.numel() >= batch && out_cold_end.numel() >= batch &&
                out_active.numel() >= batch,
                "band publish wants batch + 1 offsets and batch of each per-sequence buffer, got ",
                out_indptr.numel(), " and ", out_end.numel(), " for batch ", batch);

    int threads = 32;
    while (threads < batch) threads <<= 1;
    band_publish_kernel<<<batch, threads, threads * sizeof(int),
                          at::cuda::getCurrentCUDAStream()>>>(
        kv_indptr.data_ptr<int>(), kv_indices.data_ptr<int>(), kv_last_page_len.data_ptr<int>(),
        out_indptr.data_ptr<int>(), out_indices.data_ptr<int>(),
        out_last_page_len.data_ptr<int>(), out_end.data_ptr<int>(), out_cold_end.data_ptr<int>(),
        out_active.data_ptr<int>(), batch, static_cast<int>(page_size), static_cast<int>(sink),
        static_cast<int>(window));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(kv4rl_int4_kv, m) {
    m.def("band_publish(Tensor kv_indptr, Tensor kv_indices, Tensor kv_last_page_len, "
          "Tensor(a!) out_indptr, Tensor(b!) out_indices, Tensor(c!) out_last_page_len, "
          "Tensor(d!) out_end, Tensor(e!) out_cold_end, Tensor(f!) out_active, int batch_size, "
          "int page_size, int sink, int window) -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_int4_kv, CUDA, m) {
    m.impl("band_publish", &band_publish);
}
