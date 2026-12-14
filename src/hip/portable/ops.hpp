#ifndef GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_
#define GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_

// Vendored kernel declarations: the eight launches this extension performs on
// kernels compiled into gufo's `gufo::qwen_family` target, which the extension
// links.
//
// Taken verbatim from gufo-org/gufo (MIT License) at the stock release tag, from
// these paths, none of which is on the extension API surface
// (include/gufo/ext/SURFACE):
//   src/families/qwen/kernels/ops/gemm.hpp          (3 declarations)
//   src/families/qwen/kernels/ops/norm_residual.hpp (3 declarations)
//   src/families/qwen/kernels/ops/swiglu.hpp        (1 declaration)
//   src/families/qwen/kernels/prefill_embed.hip     (1 declaration)
// The definitions live in the host, so these are extern declarations only and no
// kernel source is duplicated here. Signatures must match the host exactly - the
// mangled name of a `Launch*` symbol covers every parameter, including the
// defaulted tail - and each declaration below is byte-identical to its stock
// counterpart, which is what lets this extension link against a stock host.
//
// Packed-document attention is deliberately absent. The three entry points that
// carry the `row_key_begin` per-document key window are compiled into this
// extension from `src/hip/kernels/*.hip` and declared in
// `src/hip/kernels/ops.hpp` under `gufo::qwen3_reranker::hip`, so this file
// declares nothing that a stock release lacks.
//
// Only what src/hip/runner.cpp launches is declared. Follow-up: upstream an
// umbrella header (or surface entries) for these ops headers so this file can be
// deleted; recorded in THIRD_PARTY.md.

#include <cstddef>
#include <cstdint>

#include <gufo/ext/gguf_reader.hpp>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

// The GEMM-mode tag `LaunchGEMV` takes. Declared here because
// src/families/qwen/hip_common/gemm_route.hpp is off-surface; the guard is
// that header's own, so a translation unit that somehow sees both cannot
// define the enum twice.
#ifndef GUFO_MODELS_QWEN_GEMM_ROUTE_HPP_
#define GUFO_MODELS_QWEN_GEMM_ROUTE_HPP_
namespace gufo::models::qwen {
enum class QwenGemmMode : std::uint8_t {
  kCpu,
  kHipDecode,
  kHipPrefill,
  kHipMtp,
};
}  // namespace gufo::models::qwen
#endif  // GUFO_MODELS_QWEN_GEMM_ROUTE_HPP_

namespace gufo::hip {

// --- ops/gemm.hpp -----------------------------------------------------------

/// y = A * x for a quantized or BF16 weight matrix A.
/// Gather `batch_size` embedding rows out of a bf16/fp16 token table into
/// `out_hidden` (row-major, `hidden_size` per row).
void LaunchBatchedEmbeddingLookup(const void* table, core::GgmlType type,
                                 const std::uint32_t* token_ids,
                                 float* out_hidden, std::size_t batch_size,
                                 std::size_t hidden_size,
                                 hipStream_t stream = nullptr);

void LaunchGEMV(const void* A, core::GgmlType a_type, const float* x, float* y,
                std::size_t M, std::size_t K, hipStream_t stream = nullptr,
                models::qwen::QwenGemmMode mode =
                    models::qwen::QwenGemmMode::kHipDecode);

/// Direct BF16 GEMM without input conversion: Y[B, M] = X_bf16[B, K] *
/// A_bf16[M, K]^T, on hipBLAS. The tuned hipBLASLt route for the packed
/// projections lives beside this call in src/hip/tuned_gemm.hpp; the
/// mangled name of this symbol covers exactly these parameters, so this
/// declaration must match the host branch or the link fails on the symbol.
void LaunchHipblasGEMMBF16(hipblasHandle_t handle, const void* A_bf16,
                           const void* d_x_bf16, float* Y,
                           std::size_t batch_size, std::size_t M, std::size_t K,
                           hipStream_t stream = nullptr);

/// Converts float buffer to bfloat16 buffer on GPU
void LaunchFloatToBfloat16(const float* in, void* out,
                           std::size_t num_elements,
                           hipStream_t stream = nullptr);

// --- ops/norm_residual.hpp --------------------------------------------------

/// out = (x / sqrt(mean(x^2) + eps)) * weight
void LaunchRMSNorm(const float* x, const float* weight, float* out,
                   std::size_t dim, float eps = 1e-6F,
                   hipStream_t stream = nullptr);

/// Batched RMSNorm across B tokens (optional BF16 output in single pass)
void LaunchBatchedRMSNorm(const float* x, const float* weight, float* out,
                          void* out_bf16, std::size_t batch_size,
                          std::size_t dim, float eps = 1e-6F,
                          hipStream_t stream = nullptr);

/// Batched Residual Add across B tokens
void LaunchBatchedResidualAdd(const float* a, const float* b, float* out,
                              std::size_t batch_size, std::size_t dim,
                              hipStream_t stream = nullptr);

// --- ops/swiglu.hpp ---------------------------------------------------------

/// Batched SwiGLU activation: out = (gate * sigmoid(gate)) * up (optional BF16
/// output)
void LaunchBatchedSwiGLUActivation(const float* gate, const float* up,
                                   float* out, void* out_bf16,
                                   std::size_t num_elements,
                                   hipStream_t stream = nullptr);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_
