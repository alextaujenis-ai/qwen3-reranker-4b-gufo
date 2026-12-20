// Batched SwiGLU activation over a packed rerank batch, extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.43.0`
// (`b4ffa663`), path `src/families/qwen/kernels/prefill_swiglu.hip`, blob
// `270ec1faf5165551dd825687866b371f45ca2722`. Retained region: :16-49, the
// whole file's kernel and launcher - `LaunchPackedSwiGLUActivation` does not
// exist in this file and is not called by the reranker.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>

#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

__global__ void BatchedSwiGLUActivationKernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, hip_bfloat16* __restrict__ out_bf16,
    std::size_t num_elements) {
  const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (idx < num_elements) {
    const std::size_t source = idx + blockIdx.y * 2 * num_elements;
    const std::size_t destination = idx + blockIdx.y * num_elements;
    const float g = gate[source];
    const float u = up[source];
    const float sig_g = 1.0F / (1.0F + expf(-g));
    const float val = (g * sig_g) * u;
    if (out != nullptr) {
      out[destination] = val;
    }
    if (out_bf16 != nullptr) {
      out_bf16[destination] = hip_bfloat16(val);
    }
  }
}

void LaunchBatchedSwiGLUActivation(const float* gate, const float* up,
                                   float* out, void* out_bf16,
                                   std::size_t num_elements,
                                   hipStream_t stream) {
  if (num_elements == 0) {
    return;
  }
  const unsigned int block_size = 256;
  const unsigned int num_blocks =
      static_cast<unsigned int>((num_elements + block_size - 1) / block_size);
  BatchedSwiGLUActivationKernel<<<num_blocks, block_size, 0, stream>>>(
      gate, up, out, static_cast<hip_bfloat16*>(out_bf16), num_elements);
}

}  // namespace gufo::qwen3_reranker::hip
