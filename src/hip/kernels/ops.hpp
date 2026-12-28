#ifndef GUFO_QWEN3_RERANKER_HIP_KERNELS_OPS_HPP_
#define GUFO_QWEN3_RERANKER_HIP_KERNELS_OPS_HPP_

// Extension-owned kernel entry points: declarations for the eight translation
// units compiled into this extension's archive by gufo_extension_hip_sources
// (fused_rope_kv.hip, attention_wmma.hip, attention_batched.hip, norm.hip,
// prefill_norm.hip, prefill_residual.hip, prefill_swiglu.hip,
// prefill_gemm.hip).
//
// The attention trio below carries the packed-document ops the reranker
// forwards through. Its bodies are ported from gufo-org/gufo (MIT License)
// at tag `v0.42.0` (`4c07096a`) and attributed in the `gufo` section of
// THIRD_PARTY.md, but they are *definitions here*, not extern declarations:
// gufo's own `gufo::hip` versions lack the packed-document parameters, so this
// extension must not bind to them.
// Everything here therefore lives in its own namespace - a definition of a
// `gufo::hip::Launch*` name inside this .so would be an ODR violation against
// `gufo::qwen_family`, which still defines and exports them, and the dynamic
// linker would silently bind whichever definition it met first.
//
// The signatures are the reranker's real contract, not core's: a parameter the
// reranker passes null/zero/empty on every call is gone (each porting header lists
// its own), and the packed-document parameters are required so a call that
// forgets them does not compile. Kernel names and bodies stay as upstream has
// them, so a future re-sync against a newer gufo is a three-way diff.

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::qwen3_reranker::hip {

#if defined(__HIPCC__)
/// attention_wmma.hip + attention_batched.hip - the value of lane ^ O (O a
/// power of two below 32), with every lane of the wave active: one VALU
/// permute instruction, where __shfl_xor is a multi-instruction sequence
/// through the LDS unit. The same bits move. Shared by both attention
/// kernels; host translation units never see the device builtins.
template <std::uint32_t O>
__device__ __forceinline__ float LanePeer(float v) {
  const std::uint32_t u = __float_as_uint(v);
  if constexpr (O == 16) {
    return __uint_as_float(__builtin_amdgcn_permlanex16(
        0U, u, 0x76543210u, 0xfedcba98u, true, false));
  } else {
    constexpr auto kSelect = [](std::uint32_t first) {
      std::uint32_t sel = 0;
      for (std::uint32_t i = 0; i < 8; ++i)
        sel |= ((first + i) ^ O) << (4 * i);
      return sel;
    };
    constexpr std::uint32_t kLow = kSelect(0), kHigh = kSelect(8);
    return __uint_as_float(
        __builtin_amdgcn_permlane16(0U, u, kLow, kHigh, true, false));
  }
}
#endif  // defined(__HIPCC__)

/// fused_rope_kv.hip - per-head Q/K RMSNorm + RoPE + KV write, one launch.
/// row_key_begin is required: each document's RoPE positions restart at zero
/// while its KV row stays the absolute packed row.
void LaunchBatchedFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps,
    const std::uint32_t* row_key_begin,
    const std::uint32_t* row_prefix_end = nullptr,
    const std::uint32_t* row_prefix_begin = nullptr,
    hipStream_t stream = nullptr);

/// attention_wmma.hip - matrix-core masked prefill over the FP16 KV cache the
/// fused kernel above already wrote. False = unsupported geometry or shape, so
/// the caller falls back to LaunchBatchedAttention.
[[nodiscard]] bool LaunchQwenWmmaAttention(
    const float* q, const float* k, const float* v, void* k_cache_f16,
    void* v_cache_f16, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    const std::uint32_t* row_key_begin,
    const std::uint32_t* row_prefix_end = nullptr,
    const std::uint32_t* row_prefix_begin = nullptr,
    hipStream_t stream = nullptr);

/// Cumulative WMMA attention launches by this extension's kernels. Both routes
/// answer a forward within the same tolerance, so a caller that has to prove the
/// matrix-core route was taken - the runner, or a test pinning one launch per
/// layer - reads the delta around the forward instead of trusting the scores.
[[nodiscard]] std::uint64_t WmmaAttentionLaunchCount();

/// attention_batched.hip - scalar fallback. max_score_window is the longest
/// per-document window in the pack and sizes both the LDS score row and the
/// route choice; 0 with a non-null row_key_begin throws std::invalid_argument,
/// as does a packed batch whose longest document exceeds the key LDS limit.
void LaunchBatchedAttention(
    const float* q, const float* k, const float* v, const void* k_cache_f16,
    const void* v_cache_f16, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    const std::uint32_t* row_key_begin, std::size_t max_score_window,
    bool skip_kv_write, const std::uint32_t* row_prefix_end = nullptr,
    const std::uint32_t* row_prefix_begin = nullptr,
    hipStream_t stream = nullptr);

// --- Ported kernel launches: five TUs compiled into this extension ----------
//
// Definitions live in the src/hip/kernels files named beside each declaration,
// ported verbatim from gufo v0.43.0 (`b4ffa663`) and attributed in the `gufo`
// section of THIRD_PARTY.md. The same ODR rule as the attention trio governs
// them: a `Launch*` mangled name covers every parameter type, and the host
// still defines and exports its own `gufo::hip` versions, so a same-mangled
// definition here would bind silently to whichever definition the linker meets
// first - hence `gufo::qwen3_reranker::hip`, never `gufo::hip`. Kernel bodies
// stay byte-identical to upstream so a future re-sync is a three-way diff; only
// the default arguments are dropped, which no reranker call site relied on.

/// norm.hip - out = (x / sqrt(mean(x^2) + eps)) * weight, one row.
void LaunchRMSNorm(const float* x, const float* weight, float* out,
                   std::size_t dim, float eps, hipStream_t stream);

/// prefill_norm.hip - batched RMSNorm across B tokens (optional BF16 output).
void LaunchBatchedRMSNorm(const float* x, const float* weight, float* out,
                          void* out_bf16, std::size_t batch_size,
                          std::size_t dim, float eps, hipStream_t stream);

/// prefill_residual.hip - batched residual add across B tokens; `out` may
/// alias `a` (the runner adds into the hidden row in place).
void LaunchBatchedResidualAdd(const float* a, const float* b, float* out,
                              std::size_t batch_size, std::size_t dim,
                              hipStream_t stream);

/// prefill_swiglu.hip - out = (gate * sigmoid(gate)) * up (optional BF16).
void LaunchBatchedSwiGLUActivation(const float* gate, const float* up,
                                   float* out, void* out_bf16,
                                   std::size_t num_elements,
                                   hipStream_t stream);

/// prefill_gemm.hip - convert a float buffer to bfloat16 on device.
void LaunchFloatToBfloat16(const float* in, void* out,
                           std::size_t num_elements, hipStream_t stream);

}  // namespace gufo::qwen3_reranker::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_QWEN3_RERANKER_HIP_KERNELS_OPS_HPP_
