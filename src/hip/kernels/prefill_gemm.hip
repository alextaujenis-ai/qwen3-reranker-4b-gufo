// Float-to-bfloat16 conversion launch, extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.43.0`
// (`b4ffa663`), path `src/families/qwen/kernels/prefill_gemm.hip`, blob
// `e6f6e3b8c16aafb4e1bb5d15e9eeeb9cc9d1fc6d`. Retained region: :251-270 -
// `FloatToBfloat16Kernel` and `LaunchFloatToBfloat16`; the file's GEMM routes
// stay in the host. Vendored rather than thunked because it sits on the score
// path (once per layer, attention output into the BF16 staging row): a silent
// rounding-mode change upstream would move scores with no API break to
// catch it. The conversion body is an extension-owned divergence: a
// branch-free round-to-nearest-even fold with a NaN fix-up select.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

__global__ void FloatToBfloat16Kernel(const float* __restrict__ in,
                                      hip_bfloat16* __restrict__ out,
                                      std::size_t num_elements) {
  const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (idx < num_elements) {
    const std::uint32_t u = __float_as_uint(in[idx]);
    // Round-to-nearest-even mantissa fold; the select (a branch the
    // compiler is told to lay out branch-free) only fires where a fp32
    // NaN would truncate to a bf16 infinity, forcing the quiet-NaN bit.
    // Finite values take the identical rounding the hardware cvt applies.
    const std::uint32_t rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    const std::uint32_t bits =
        __builtin_unpredictable((u & 0x7fffffffu) > 0x7f800000u)
            ? ((u >> 16) | 0x40u)
            : rounded;
    *reinterpret_cast<std::uint16_t*>(&out[idx]) =
        static_cast<std::uint16_t>(bits);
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
