// Batched residual add over a packed rerank batch, extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.43.0`
// (`b4ffa663`), path `src/families/qwen/kernels/prefill_residual.hip`, blob
// `eb109c81c5dbd19206aea3e374fc0a60849458b9`. Retained region: :16-34, the
// whole file's kernel and launcher - this is the entire surface the reranker
// uses.
//
// Call sites alias `out` with `a` (the runner adds into the hidden row in
// place), so the grid and the `idx < total_elements` tail guard are
// load-bearing for a batch whose element count is not a multiple of the
// block size.
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

__global__ void BatchedResidualAddKernel(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ out,
                                         std::size_t total_elements) {
  const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (idx < total_elements) {
    out[idx] = a[idx] + b[idx];
  }
}

void LaunchBatchedResidualAdd(const float* a, const float* b, float* out,
                              std::size_t batch_size, std::size_t dim,
                              hipStream_t stream) {
  const std::size_t total = batch_size * dim;
  const std::size_t block_size = 256;
  const std::size_t grid_size = (total + block_size - 1) / block_size;
  BatchedResidualAddKernel<<<grid_size, block_size, 0, stream>>>(a, b, out,
                                                                 total);
}

}  // namespace gufo::qwen3_reranker::hip
