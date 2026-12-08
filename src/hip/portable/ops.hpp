#ifndef GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_
#define GUFO_QWEN3_RERANKER_PORTABLE_OPS_HPP_

// Vendored kernel declarations.
//
// Taken verbatim from gufo-org/gufo (MIT License) at the packed-attention state
// published on the supported host branch `pr/qwen3-reranker-4b`,
// from these paths, none of which is on the extension API surface
// (include/gufo/ext/SURFACE):
//   src/families/qwen/kernels/ops/attention.hpp     (3 declarations)
//   src/families/qwen/kernels/ops/gemm.hpp          (3 declarations)
//   src/families/qwen/kernels/ops/norm_residual.hpp (3 declarations)
//   src/families/qwen/kernels/ops/swiglu.hpp        (1 declaration)
//   src/families/qwen/kernels/prefill_embed.hip     (1 declaration)
// The definitions are compiled into gufo's `gufo::qwen_family` target, which
// this extension links, so these are extern declarations only: the linker
// resolves them, and no kernel source is duplicated here. Signatures must
// match the base branch exactly - the mangled name of a `Launch*` symbol covers
// every parameter, including the defaulted tail.
//
// The three attention entry points below carry a `row_key_begin` parameter that
// mainline v0.38.0 does not have: it is the packed-document window that lets
// one forward score several documents without letting them see each other's
// keys, and it exists only on `pr/qwen3-reranker-4b` (kernel bodies in
// kernels/attention_batched.hip, attention_wmma.hip, prefill_rope.hip). This
// extension therefore builds against `pr/qwen3-reranker-4b`, not against upstream `main`.
//
// Only what src/hip/runner.cpp launches is declared. Follow-up: upstream an
// umbrella header (or surface entries) for these four ops headers so this file
// can be deleted; recorded in THIRD_PARTY.md.

#include <cstddef>
#include <cstdint>
#include <span>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/families/qwen/hip_common/rope.hpp>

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

// --- ops/attention.hpp ------------------------------------------------------

/// Batched causal GQA softmax attention over `batch_size` token rows.
/// Production supplies canonical FP16 K/V through `k_cache_f16`/`v_cache_f16`;
/// `skip_kv_write` says the selected cache is already written (the fused QK
/// norm + RoPE kernel below did it).
void LaunchBatchedAttention(const float* q, const float* k, const float* v,
                            const float* gate, float* k_cache, float* v_cache,
                            void* k_cache_f16, void* v_cache_f16,
                            float* out_context, std::uint32_t layer_idx,
                            std::uint32_t start_pos, std::size_t batch_size,
                            std::uint32_t max_context, std::uint32_t num_heads,
                            std::uint32_t num_kv_heads, std::uint32_t head_dim,
                            hipStream_t stream = nullptr,
                            bool skip_kv_write = false,
                            void* out_context_bf16 = nullptr,
                            const std::uint32_t* row_key_begin = nullptr,
                            std::size_t max_score_window = 0);

/// Batched fuse of per-head Q/K RMSNorm, RoPE, and the KV-cache write across B
/// tokens into one launch (opt-c010-qk-rope-kv). Writes the normed+roped Q into
/// q_out and the normed+roped K into k_out, and K/V into every non-null cache
/// representation supplied by the caller.
void LaunchBatchedFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps = 1e-6F,
    hipStream_t stream = nullptr,
    const models::qwen::vision::DeviceRope* rope = nullptr,
    const std::uint32_t* row_key_begin = nullptr);

/// Qwen3 causal GQA on WMMA matrix cores for gfx1151. Returns false for
/// unsupported shapes so the caller can fall back to LaunchBatchedAttention.
[[nodiscard]] bool LaunchQwenWmmaAttention(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, float* lse_out = nullptr,
    std::uint32_t key_begin = 0, bool skip_kv_write = false,
    std::span<float> packed_k_workspace = {},
    std::span<float> packed_v_workspace = {}, std::size_t first_query = 0,
    const std::uint32_t* row_key_begin = nullptr);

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
/// A_bf16[M, K]^T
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
