#ifndef GUFO_QWEN3_RERANKER_HIP_KERNELS_OPS_HPP_
#define GUFO_QWEN3_RERANKER_HIP_KERNELS_OPS_HPP_

// Extension-owned attention entry points: declarations for the three kernel
// translation units compiled into this extension's .so by
// gufo_extension_hip_sources (fused_rope_kv.hip, attention_wmma.hip,
// attention_batched.hip).
//
// These are the packed-document attention ops the reranker forwards through.
// Their bodies are ported from gufo-org/gufo (MIT License) at tag `v0.42.0`
// (`4c07096a`) and attributed in the `gufo` section of THIRD_PARTY.md, but they are
// *definitions here*, not extern declarations: gufo's own `gufo::hip` versions
// lack the packed-document parameters, so this extension must not bind to them.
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
    const std::uint32_t* row_key_begin, hipStream_t stream = nullptr);

/// attention_wmma.hip - matrix-core masked prefill over the FP16 KV cache the
/// fused kernel above already wrote. False = unsupported geometry or shape, so
/// the caller falls back to LaunchBatchedAttention.
[[nodiscard]] bool LaunchQwenWmmaAttention(
    const float* q, const float* k, const float* v, void* k_cache_f16,
    void* v_cache_f16, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    const std::uint32_t* row_key_begin, hipStream_t stream = nullptr);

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
    bool skip_kv_write, hipStream_t stream = nullptr);

}  // namespace gufo::qwen3_reranker::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_QWEN3_RERANKER_HIP_KERNELS_OPS_HPP_
