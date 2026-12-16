#ifndef GUFO_QWEN3_RERANKER_PORTABLE_LAUNCH_THUNKS_HPP_
#define GUFO_QWEN3_RERANKER_PORTABLE_LAUNCH_THUNKS_HPP_

// Host-safe forwarders for the four reranker launches whose declarations sit in
// gufo's public qwen kernel headers. Those headers carry device code - the
// `__global__` WMMA and quant templates and the `__builtin_amdgcn_*` /
// `__shfl_xor` builtins they use - so a host translation unit cannot include
// them: `gufo_ext_hip` defines `ENGINE_ENABLE_HIP` for host compiles too, while
// the builtins exist only on the device path.
// `src/hip/portable/launch_thunks.hip` is compiled by hipcc as a device TU, so
// it can pull the public headers there and re-export each launch through the
// plain C++ signature below. That is how this extension both follows the review
// (take the symbols from the public headers, do not hand-declare core's) and
// keeps `src/hip/runner.cpp` a host TU.
//
// Signatures mirror gufo v0.42.0 (`4c07096a`):
//   gufo::hip::LaunchGEMV                     ops/gemm.hpp:126-129
//   gufo::hip::LaunchHipblasGEMMBF16          ops/gemm.hpp:357-360
//   gufo::hip::LaunchFloatToBfloat16          ops/gemm.hpp:345-346
//   gufo::hip::LaunchBatchedEmbeddingLookup   ops/token.hpp:153-156
// `LaunchGEMV`'s `QwenGemmMode` tail is not forwarded: every reranker call takes
// stock's default (`kHipDecode`), so the tag stays inside the device TU and the
// host never has to name a type from core's internal gemm route.
#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <gufo/ext/gguf_reader.hpp>

namespace gufo::qwen3_reranker::hip {

/// y = A * x, A in F32 or BF16.
void LaunchGEMV(const void* a, core::GgmlType a_type, const float* x, float* y,
                std::size_t m, std::size_t k, hipStream_t stream = nullptr);

/// Y[B, M] = X_bf16[B, K] * A_bf16[M, K]^T on hipBLAS.
void LaunchHipblasGEMMBF16(hipblasHandle_t handle, const void* a_bf16,
                           const void* d_x_bf16, float* y,
                           std::size_t batch_size, std::size_t m, std::size_t k,
                           hipStream_t stream = nullptr);

/// Converts a float buffer to bfloat16 on device.
void LaunchFloatToBfloat16(const float* in, void* out,
                           std::size_t num_elements,
                           hipStream_t stream = nullptr);

/// Batched embedding lookup for B tokens.
void LaunchBatchedEmbeddingLookup(const void* table, core::GgmlType type,
                                  const std::uint32_t* token_ids,
                                  float* out_hidden, std::size_t batch_size,
                                  std::size_t hidden_size,
                                  hipStream_t stream = nullptr);

}  // namespace gufo::qwen3_reranker::hip

#endif  // GUFO_QWEN3_RERANKER_PORTABLE_LAUNCH_THUNKS_HPP_
