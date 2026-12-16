#ifndef GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_
#define GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_

// Off-surface kernel declarations: the four launches this extension performs on
// kernels compiled into gufo's `gufo::qwen_family` target, which the extension
// links, and which gufo's extension API does not declare. Everything else
// src/hip/runner.cpp launches is taken from gufo's public headers, which declare
// `LaunchGEMV`, `LaunchHipblasGEMMBF16`, `LaunchFloatToBfloat16` and the
// `gufo::models::qwen::QwenGemmMode` tag
// (<gufo/ext/families/qwen/kernels/prefill_quant_gemm.hpp>) and
// `LaunchBatchedEmbeddingLookup`
// (<gufo/ext/families/qwen/kernels/ops/token.hpp>). Those two headers define
// device code a host compiler cannot parse, so this file does not include them:
// `src/hip/portable/launch_thunks.hip` includes them under hipcc and exposes
// each launch through the host-safe declaration in
// `src/hip/portable/launch_thunks.hpp`, in
// `gufo::qwen3_reranker::hip`.
//
// The four below are extern declarations of definitions that stay in the host,
// ported from gufo-org/gufo (MIT) at v0.42.0 (4c07096a); attribution in
// THIRD_PARTY.md#gufo. They come from these paths, neither of which is on the
// extension API surface (include/gufo/ext/SURFACE):
//   src/families/qwen/kernels/ops/norm_residual.hpp (3 declarations)
//   src/families/qwen/kernels/ops/swiglu.hpp        (1 declaration)
// The mangled name of a `Launch*` symbol covers every parameter, including the
// defaulted tail, so each declaration below is byte-identical to its stock
// counterpart; that is what lets this extension link against a stock host.
// Mitigation for these four: `extension.json` bounds `api_version` to
// `">= 0.3.92, < 0.3.93"` — the host's manifest grammar admits an upper
// bound only in the floor's own MAJOR.MINOR series — so the extension is
// accepted only on the API revision these signatures are verified against.
// Porting the kernels here the way packed-document attention was remains
// the open alternative.
//
// Packed-document attention is deliberately absent. The three entry points that
// carry the `row_key_begin` per-document key window are compiled into this
// extension from `src/hip/kernels/*.hip` and declared in
// `src/hip/kernels/ops.hpp` under `gufo::qwen3_reranker::hip`, so this file
// declares nothing that a stock release lacks.

#include <cstddef>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/hip/portable/launch_thunks.hpp"

namespace gufo::hip {

// --- off-surface set: four launches, api_version bounded < 0.3.93 ---------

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

/// Batched SwiGLU activation: out = (gate * sigmoid(gate)) * up (optional BF16
/// output)
void LaunchBatchedSwiGLUActivation(const float* gate, const float* up,
                                   float* out, void* out_bf16,
                                   std::size_t num_elements,
                                   hipStream_t stream = nullptr);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_
