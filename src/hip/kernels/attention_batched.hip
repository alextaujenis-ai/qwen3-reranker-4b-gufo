// Scalar fallback attention for a packed rerank batch, extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.42.0`
// (`4c07096a`), path `src/families/qwen/kernels/attention_batched.hip`.
// Retained regions, anchored on the upstream function names (the line numbers
// are v0.42.0's): `LoadBatchedHalf4` (:68-74, half4 load),
// `BatchedAttentionKernel` (:75-242) and `LaunchBatchedAttention` (:244-291,
// narrowed - see below). Dropped: `WriteBatchedKVCacheKernel` (:20-67),
// `CausalSoftmaxKernel` (:293-346), `ApplyAttentionGateKernel` (:348-357) and
// the whole hipBLAS GEMM route `LaunchBatchedAttentionGemm` (:359-473), which
// no reranker call site reaches - removing the GEMM route also removes this
// file's hipBLAS and `ops/gemm.hpp` dependency.
//
// This is the route that scores every served rerank forward: the WMMA tile is
// instantiated for 24/4/256 and the checkpoint is 32/8/128, so
// `LaunchQwenWmmaAttention` returns false and the kernel below answers.
//
// The launcher keeps all four of the upstream guards, including the two that
// are the packed design's whole safety property (a pack must never fall through
// to a route that reads the full causal prefix). Its only divergence beyond the
// §11 narrowing is that the `online` long-context route is a refusal, not a
// call into core: the extension links no online-decode launcher, and the pack
// plan caps a forward at 8192 rows (`src/pack_plan.hpp`), strictly inside the
// 16128-key LDS limit, so the branch is unreachable from the runner. A caller
// that reaches it anyway gets an error, never a silently different route.
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/hip/kernels/attention_policy.hpp"
#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

namespace {
// The value of lane ^ O (O a power of two below 32), with every lane of the
// wave active: one VALU permute instruction, where __shfl_xor is a
// multi-instruction sequence through the LDS unit. The same bits move.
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
}  // namespace

__device__ __forceinline__ float4 LoadBatchedHalf4(const __half* source) {
  const auto* pairs = reinterpret_cast<const __half2*>(source);
  const float2 lower = __half22float2(pairs[0]);
  const float2 upper = __half22float2(pairs[1]);
  return make_float4(lower.x, lower.y, upper.x, upper.y);
}

__global__ void BatchedAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16, float* __restrict__ out_context,
    hip_bfloat16* __restrict__ out_context_bf16, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    const std::uint32_t* __restrict__ row_key_begin,
    const std::uint32_t* __restrict__ row_prefix_end,
    const std::uint32_t* __restrict__ row_prefix_begin) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (h >= num_heads || t >= batch_size) {
    return;
  }

  const std::size_t tid = threadIdx.x;
  const std::uint32_t kv_h = h / (num_heads / num_kv_heads);
  const float scale = AttentionScale(head_dim);
  const bool use_f16_cache = k_cache == nullptr;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;

  __shared__ float s_scratch[256];
  extern __shared__ float s_scores[];

  // A packed forward gives each row its own document window: the keys start at
  // the row its document begins at, and the score row holds only the visible
  // keys, indexed from key_lo. Without the array the window is the whole
  // causal prefix, which is the unpacked behavior.
  // Under dedup the row's keys are its query group's hoisted head
  // `[prefix_begin, prefix_end)` then its own window `[key_lo, t]`, walked in
  // that order; a zero-length interval leaves the shipped single-segment walk
  // and grouping untouched.
  const std::size_t prefix_begin =
      row_prefix_begin != nullptr ? row_prefix_begin[t] : 0;
  const std::size_t prefix_end =
      row_prefix_end != nullptr ? row_prefix_end[t] : 0;
  const std::size_t prefix_len = prefix_end - prefix_begin;
  const std::size_t key_lo = row_key_begin != nullptr ? row_key_begin[t] : 0;
  const std::size_t seq_len = prefix_len +
                              static_cast<std::size_t>(start_pos) + t + 1 -
                              key_lo;
  const auto key_at = [&](std::size_t p) {
    return p < prefix_len ? prefix_begin + p : key_lo + (p - prefix_len);
  };
  const float* q_h =
      q + (t * num_heads * head_dim) + (static_cast<std::size_t>(h) * head_dim);

  const auto* q_h_vec = reinterpret_cast<const float4*>(q_h);
  const std::size_t num_vec = head_dim / 4;
  constexpr std::size_t wave_dot_min_sequence = 64;
  if (seq_len >= wave_dot_min_sequence) {
    const std::size_t lane_id = tid & 31U;
    const std::size_t wave_id = tid >> 5U;
    const std::size_t waves_per_block = blockDim.x >> 5U;
    for (std::size_t p = wave_id; p < seq_len; p += waves_per_block) {
      const std::size_t key = key_at(p);
      const std::size_t p_offset =
          (((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_h) *
                max_context +
            key) *
           head_dim);
      const std::size_t p_offset_f16 =
          ((static_cast<std::size_t>(layer_idx) * max_context + key) *
           kv_width) +
          (static_cast<std::size_t>(kv_h) * head_dim);
      const auto* k_p_vec =
          use_f16_cache ? nullptr
                        : reinterpret_cast<const float4*>(k_cache + p_offset);
      const __half* k_p_f16 =
          use_f16_cache ? k_cache_f16 + p_offset_f16 : nullptr;

      float dot = 0.0F;
      for (std::size_t d = lane_id; d < num_vec; d += 32) {
        const float4 qv = q_h_vec[d];
        const float4 kv =
            use_f16_cache ? LoadBatchedHalf4(k_p_f16 + (d * 4)) : k_p_vec[d];
        dot += (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
      }
      // Full-warp butterfly in the same descending offset order as the
      // __shfl_xor loop it replaces - same order, same bits.
      dot += LanePeer<16>(dot);
      dot += LanePeer<8>(dot);
      dot += LanePeer<4>(dot);
      dot += LanePeer<2>(dot);
      dot += LanePeer<1>(dot);
      if (lane_id == 0) {
        s_scores[p] = dot * scale;
      }
    }
  } else {
    for (std::size_t p = tid; p < seq_len; p += blockDim.x) {
      const std::size_t key = key_at(p);
      const std::size_t p_offset =
          (((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_h) *
                max_context +
            key) *
           head_dim);
      const std::size_t p_offset_f16 =
          ((static_cast<std::size_t>(layer_idx) * max_context + key) *
           kv_width) +
          (static_cast<std::size_t>(kv_h) * head_dim);
      const auto* k_p_vec =
          use_f16_cache ? nullptr
                        : reinterpret_cast<const float4*>(k_cache + p_offset);
      const __half* k_p_f16 =
          use_f16_cache ? k_cache_f16 + p_offset_f16 : nullptr;

      float dot = 0.0F;
      for (std::size_t d = 0; d < num_vec; ++d) {
        const float4 qv = q_h_vec[d];
        const float4 kv =
            use_f16_cache ? LoadBatchedHalf4(k_p_f16 + (d * 4)) : k_p_vec[d];
        dot += (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
      }
      s_scores[p] = dot * scale;
    }
  }
  __syncthreads();

  // Step 2: Softmax
  float local_max = -1e30F;
  for (std::size_t p = tid; p < seq_len; p += blockDim.x) {
    local_max = fmaxf(local_max, s_scores[p]);
  }
  s_scratch[tid] = local_max;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_scratch[tid] = fmaxf(s_scratch[tid], s_scratch[tid + stride]);
    }
    __syncthreads();
  }
  const float max_score = s_scratch[0];
  __syncthreads();

  float local_sum = 0.0F;
  for (std::size_t p = tid; p < seq_len; p += blockDim.x) {
    const float e = expf(s_scores[p] - max_score);
    s_scores[p] = e;
    local_sum += e;
  }
  s_scratch[tid] = local_sum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_scratch[tid] += s_scratch[tid + stride];
    }
    __syncthreads();
  }
  const float inv_sum_exp = 1.0F / (s_scratch[0] + 1e-9F);
  __syncthreads();

  for (std::size_t p = tid; p < seq_len; p += blockDim.x) {
    s_scores[p] *= inv_sum_exp;
  }
  __syncthreads();

  // Step 3: Weighted sum of V
  if (tid < head_dim) {
    float ctx = 0.0F;
    for (std::size_t p = 0; p < seq_len; ++p) {
      const std::size_t key = key_at(p);
      const std::size_t p_offset =
          (((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_h) *
                max_context +
            key) *
           head_dim);
      if (use_f16_cache) {
        const std::size_t p_offset_f16 =
            ((static_cast<std::size_t>(layer_idx) * max_context + key) *
             kv_width) +
            (static_cast<std::size_t>(kv_h) * head_dim);
        ctx += s_scores[p] * __half2float(v_cache_f16[p_offset_f16 + tid]);
      } else {
        ctx += s_scores[p] * v_cache[p_offset + tid];
      }
    }

    if (gate != nullptr) {
      const float g =
          (gate + (t * num_heads *
                   head_dim))[static_cast<std::size_t>(h) * head_dim + tid];
      const float sig = 1.0F / (1.0F + expf(-g));
      ctx *= sig;
    }
    const std::size_t out_index = (t * num_heads * head_dim) +
                                  (static_cast<std::size_t>(h) * head_dim) +
                                  tid;
    out_context[out_index] = ctx;
    if (out_context_bf16 != nullptr) {
      out_context_bf16[out_index] = hip_bfloat16(ctx);
    }
  }
}


// Narrowed to the reranker contract (§11): `gate`, the FP32 caches,
// `out_context_bf16` and the core online-decode call are gone; the packed
// window and its longest row are required arguments.

void LaunchBatchedAttention(const float* q, [[maybe_unused]] const float* k,
                            [[maybe_unused]] const float* v,
                            const void* k_cache_f16, const void* v_cache_f16,
                            float* out_context, std::uint32_t layer_idx,
                            std::uint32_t start_pos, std::size_t batch_size,
                            std::uint32_t max_context, std::uint32_t num_heads,
                            std::uint32_t num_kv_heads, std::uint32_t head_dim,
                            const std::uint32_t* row_key_begin,
                            std::size_t max_score_window, bool skip_kv_write,
                            const std::uint32_t* row_prefix_end,
                            const std::uint32_t* row_prefix_begin,
                            hipStream_t stream) {
  // The kernel accumulates the context in FP32, so the FP32 output is required.
  if (out_context == nullptr)
    throw std::invalid_argument("batched attention requires an FP32 context");
  // Under a pack the longest score row is the longest document, not the whole
  // packed batch, so the LDS budget is sized by the caller's window. A pack
  // with no window would size the budget at the whole pack and could under-
  // allocate it, so the packed route demands the caller's real longest row.
  if (row_key_begin != nullptr && max_score_window == 0)
    throw std::invalid_argument(
        "a document-packed batch must state its longest document as "
        "max_score_window");
  // The longest score row the kernel walks: the caller's pack window under a
  // pack, the full causal prefix otherwise. One value sizes both the route
  // choice and the LDS allocation.
  const std::size_t longest_score_row =
      row_key_begin != nullptr
          ? max_score_window
          : static_cast<std::size_t>(start_pos) + batch_size;
  const bool online = !BatchedAttentionScoresFitLds(longest_score_row);
  if (online && (head_dim != 256 || num_heads == 0 || num_kv_heads == 0 ||
                 num_heads % num_kv_heads != 0))
    throw std::invalid_argument(
        "long batched attention requires 256-element GQA heads");
  // The online fallback reads each query's whole causal prefix, so it cannot
  // honour a packed batch's per-document key window: it would attend across a
  // document boundary and return plausible scores for the wrong text.
  if (online && (row_key_begin != nullptr || row_prefix_end != nullptr))
    throw std::invalid_argument(
        "a document-packed batch longer than the " +
        std::to_string(kBatchedAttentionLdsScoreLimit) +
        " key LDS limit cannot use the online fallback, which reads the whole "
        "causal prefix instead of each document's own window (longest "
        "document: " +
        std::to_string(longest_score_row) + " keys)");
  // Upstream can write the caches here (`skip_kv_write == false`, via its
  // WriteBatchedKVCacheKernel). This extension has no writer for them: the
  // fused QK-norm + RoPE launch owns both cache representations and this
  // launcher receives them const-qualified, so `k` and `v` are unread and a
  // caller asking for a write gets a refusal rather than a mutation.
  if (!skip_kv_write)
    throw std::invalid_argument(
        "batched attention never writes the KV cache in this extension; the "
        "fused QK-norm + RoPE launch is the only writer");
  // Upstream hands an unpacked over-budget batch to core's online decode
  // attention. This extension links no such launcher, and the pack plan caps a
  // forward at 8192 rows - inside the LDS limit - so arriving here has already
  // broken that contract. Refuse rather than pick a wider route.
  if (online)
    throw std::invalid_argument(
        "a batch with no document window and a score row past the " +
        std::to_string(kBatchedAttentionLdsScoreLimit) +
        " key LDS limit cannot be scored by this extension (longest score row: " +
        std::to_string(longest_score_row) + " keys)");
  const dim3 attn_grid(num_heads, static_cast<unsigned int>(batch_size));
  const std::size_t shared_scores_bytes = longest_score_row * sizeof(float);
  // The kernel keeps upstream's full parameter list so its body stays a
  // three-way diff; the four dropped launcher parameters are the nulls below.
  BatchedAttentionKernel<<<attn_grid, 256, shared_scores_bytes, stream>>>(
      q, nullptr, nullptr, nullptr, static_cast<const __half*>(k_cache_f16),
      static_cast<const __half*>(v_cache_f16), out_context, nullptr,
      layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
      head_dim, row_key_begin, row_prefix_end, row_prefix_begin);
}

}  // namespace gufo::qwen3_reranker::hip
