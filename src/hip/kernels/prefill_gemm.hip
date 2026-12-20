// Float-to-bfloat16 conversion launch, extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.43.0`
// (`b4ffa663`), path `src/families/qwen/kernels/prefill_gemm.hip`, blob
// `e6f6e3b8c16aafb4e1bb5d15e9eeeb9cc9d1fc6d`. Retained region: :251-270 -
// `FloatToBfloat16Kernel` and `LaunchFloatToBfloat16`; the file's GEMM routes
// stay in the host. Vendored rather than thunked because it sits on the score
// path (once per layer, attention output into the BF16 staging row): a silent
// rounding-mode change upstream would move scores with no API break to
// catch it.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

__global__ void FloatToBfloat16Kernel(const float* __restrict__ in,
                                      hip_bfloat16* __restrict__ out,
                                      std::size_t num_elements) {
  const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (idx < num_elements) {
    out[idx] = hip_bfloat16(in[idx]);
  }
}

void LaunchFloatToBfloat16(const float* in, void* out, std::size_t num_elements,
                           hipStream_t stream) {
  if (num_elements == 0) {
    return;
  }
  const unsigned int block_size = 256;
  const unsigned int num_blocks =
      static_cast<unsigned int>((num_elements + block_size - 1) / block_size);
  FloatToBfloat16Kernel<<<num_blocks, block_size, 0, stream>>>(
      in, static_cast<hip_bfloat16*>(out), num_elements);
}

}  // namespace gufo::qwen3_reranker::hip
