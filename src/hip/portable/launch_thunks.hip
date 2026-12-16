// Device translation unit holding the only includes of gufo's public qwen kernel
// headers in this extension, and the thin launchers declared in
// src/hip/portable/launch_thunks.hpp.
//
// Why this file exists: `prefill_quant_gemm.hpp` and `ops/token.hpp` declare the
// four launches the reranker shares with core (`LaunchGEMV`,
// `LaunchHipblasGEMMBF16`, `LaunchFloatToBfloat16`,
// `LaunchBatchedEmbeddingLookup`), but they also define device code - `__global__`
// templates built on `__builtin_amdgcn_wmma_*`, `__builtin_amdgcn_ds_swizzle`,
// `__shfl_xor` - which a host compiler rejects. `gufo_ext_hip` defines
// `ENGINE_ENABLE_HIP` for host compiles as well, so guarding on that macro is not
// enough; the include has to sit in a TU that hipcc compiles. This file is that
// TU: it is listed in `gufo_extension_hip_sources`, so hipcc builds it, and each
// wrapper below forwards straight to core's launch, adding nothing.
//
// The wrappers are declared in `gufo::qwen3_reranker::hip`, not `gufo::hip`, so
// they can never collide with core's own symbols at link time - the same
// namespacing rule `src/hip/kernels/ops.hpp` documents for the attention port.
//
// Symbols and their stock declarations, at gufo v0.42.0 (`4c07096a`); see
// THIRD_PARTY.md#gufo.
//   ops/gemm.hpp:126-129   LaunchGEMV
//   ops/gemm.hpp:345-346   LaunchFloatToBfloat16
//   ops/gemm.hpp:357-360   LaunchHipblasGEMMBF16
//   ops/token.hpp:153-156  LaunchBatchedEmbeddingLookup
#include <gufo/ext/families/qwen/kernels/ops/token.hpp>
#include <gufo/ext/families/qwen/kernels/prefill_quant_gemm.hpp>

#include "src/hip/portable/launch_thunks.hpp"

namespace gufo::qwen3_reranker::hip {

void LaunchGEMV(const void* a, core::GgmlType a_type, const float* x, float* y,
                std::size_t m, std::size_t k, hipStream_t stream) {
  gufo::hip::LaunchGEMV(a, a_type, x, y, m, k, stream,
                       gufo::models::qwen::QwenGemmMode::kHipDecode);
}

void LaunchHipblasGEMMBF16(hipblasHandle_t handle, const void* a_bf16,
                           const void* d_x_bf16, float* y,
                           std::size_t batch_size, std::size_t m, std::size_t k,
                           hipStream_t stream) {
  gufo::hip::LaunchHipblasGEMMBF16(handle, a_bf16, d_x_bf16, y, batch_size, m, k,
                                  stream);
}

void LaunchFloatToBfloat16(const float* in, void* out,
                           std::size_t num_elements, hipStream_t stream) {
  gufo::hip::LaunchFloatToBfloat16(in, out, num_elements, stream);
}

void LaunchBatchedEmbeddingLookup(const void* table, core::GgmlType type,
                                  const std::uint32_t* token_ids,
                                  float* out_hidden, std::size_t batch_size,
                                  std::size_t hidden_size,
                                  hipStream_t stream) {
  gufo::hip::LaunchBatchedEmbeddingLookup(table, type, token_ids, out_hidden,
                                         batch_size, hidden_size, stream);
}

}  // namespace gufo::qwen3_reranker::hip
