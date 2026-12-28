// Fused per-head Q/K RMSNorm + RoPE + KV-cache write for a packed rerank batch,
// extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.42.0`
// (`4c07096a`), path `src/families/qwen/kernels/prefill_rope.hip`, retained
// regions: the fused kernel body (ends at :180) and
// `LaunchBatchedFusedQKNormRoPEKvWrite` (:182-198). The unfused
// `BatchedRoPEKernel` / `LaunchBatchedRoPE` route (:200-270) is dropped: the
// reranker never calls it.
// Two deliberate divergences, both recorded in the transplant map (§5, §10.7):
// the `DeviceRope*` parameter is gone - the reranker is text-only and passes
// null on every call, and `RopePosition(nullptr, physical, pair)` returns
// `float(physical)`, so the angle expression below is the same arithmetic - and
// `row_key_begin` is required rather than defaulted, because a packed forward
// is the only thing this extension ever submits.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {
// opt-c010-qk-rope-kv: batched variant of FusedQKNormRoPEKvWriteKernel.
// Block (h, b) handles token b; blocks [0, num_heads) process Q heads in place,
// blocks [num_heads, num_heads + num_kv_heads) process K heads, write K/V into
// every non-null selected KV representation, and store the normed+roped K back
// for downstream consumers (tiled/CK packing reads the K buffer).
__launch_bounds__(256, 4) __global__ void BatchedFusedQKNormRoPEKvWriteKernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ k_cache,
    float* __restrict__ v_cache, __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps,
    const std::uint32_t* __restrict__ row_key_begin,
    const std::uint32_t* __restrict__ row_prefix_end,
    const std::uint32_t* __restrict__ row_prefix_begin) {
  const std::size_t b = blockIdx.y;
  const std::uint32_t block = blockIdx.x;
  const std::size_t tid = threadIdx.x;
  if (b >= batch_size) {
    return;
  }

  const std::uint32_t half_rot = rotary_dim / 2;
  const std::uint32_t cur_pos = start_pos + static_cast<std::uint32_t>(b);
  // Packed documents each start at position zero, while the KV cache row stays
  // the absolute packed row, so the RoPE position is a separate value.
  // A deduped pack hoists one query group's head to rows
  // `[row_prefix_begin, row_prefix_end)`: a row's rope position is its offset
  // behind `row_key_begin - (row_prefix_end - row_prefix_begin)`, so a suffix
  // continues its document's own position stream past the group's head and a
  // head row restarts at zero wherever its head sits in the pack. With no
  // arrays (or all-zero) this is byte-for-byte the shipped arithmetic.
  const std::uint32_t hoisted =
      row_prefix_end != nullptr
          ? row_prefix_end[b] -
                (row_prefix_begin != nullptr ? row_prefix_begin[b] : 0U)
          : 0U;
  const std::uint32_t origin =
      row_key_begin != nullptr ? row_key_begin[b] - hoisted : 0U;
  const std::uint32_t rope_pos = cur_pos - origin;
  __shared__ float s_norm[256];

  const std::size_t head_total = static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t kv_total =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::uint32_t num_q_blocks = num_heads;

  if (block < num_q_blocks) {
    const std::size_t head_base =
        (b * head_total) + (static_cast<std::size_t>(block) * head_dim);
    const float* x_head = q + head_base;

    float sum_sq = 0.0F;
    for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
      const float val = x_head[i];
      sum_sq += val * val;
    }
    s_norm[tid] = sum_sq;
    __syncthreads();
    for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (tid < stride) {
        s_norm[tid] += s_norm[tid + stride];
      }
      __syncthreads();
    }
    const float inv_rms =
        rsqrtf(s_norm[0] / static_cast<float>(head_dim) + eps);
    __syncthreads();

    for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
      const float w = (q_weight != nullptr) ? q_weight[i] : 1.0F;
      s_norm[i] = (x_head[i] * inv_rms) * w;
    }
    __syncthreads();

    for (std::size_t p = tid; p < half_rot; p += blockDim.x) {
      const float q0 = s_norm[p];
      const float q1 = s_norm[p + half_rot];
      const float exponent =
          static_cast<float>(2 * p) / static_cast<float>(rotary_dim);
      const float inv_freq = 1.0F / powf(rope_theta, exponent);
      const float angle = static_cast<float>(rope_pos) * inv_freq;
      // One range reduction per angle: sincosf produces the same bits as
      // cosf and sinf computed separately.
      float cos_val, sin_val;
      sincosf(angle, &sin_val, &cos_val);
      q_out[head_base + p] = (q0 * cos_val) - (q1 * sin_val);
      q_out[head_base + p + half_rot] = (q0 * sin_val) + (q1 * cos_val);
    }
    for (std::size_t i = rotary_dim + tid; i < head_dim; i += blockDim.x) {
      q_out[head_base + i] = s_norm[i];
    }
    return;
  }

  const std::uint32_t kv_h = block - num_q_blocks;
  if (kv_h >= num_kv_heads) {
    return;
  }

  const std::size_t head_base =
      (b * kv_total) + (static_cast<std::size_t>(kv_h) * head_dim);
  const float* x_head = k + head_base;

  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = x_head[i];
    sum_sq += val * val;
  }
  s_norm[tid] = sum_sq;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_norm[tid] += s_norm[tid + stride];
    }
    __syncthreads();
  }
  const float inv_rms = rsqrtf(s_norm[0] / static_cast<float>(head_dim) + eps);
  __syncthreads();

  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float w = (k_weight != nullptr) ? k_weight[i] : 1.0F;
    s_norm[i] = (x_head[i] * inv_rms) * w;
  }
  __syncthreads();

  const std::size_t cache_offset =
      (((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_h) *
            max_context +
        cur_pos) *
       head_dim);
  const std::size_t f16_offset =
      ((static_cast<std::size_t>(layer_idx) * max_context + cur_pos) *
       kv_total) +
      (static_cast<std::size_t>(kv_h) * head_dim);

  for (std::size_t p = tid; p < half_rot; p += blockDim.x) {
    const float k0 = s_norm[p];
    const float k1 = s_norm[p + half_rot];
    const float exponent =
        static_cast<float>(2 * p) / static_cast<float>(rotary_dim);
    const float inv_freq = 1.0F / powf(rope_theta, exponent);
    const float angle = static_cast<float>(rope_pos) * inv_freq;
    // One range reduction per angle: sincosf produces the same bits as
    // cosf and sinf computed separately.
    float cos_val, sin_val;
    sincosf(angle, &sin_val, &cos_val);
    const float k0_rot = (k0 * cos_val) - (k1 * sin_val);
    const float k1_rot = (k0 * sin_val) + (k1 * cos_val);
    k_out[head_base + p] = k0_rot;
    k_out[head_base + p + half_rot] = k1_rot;
    if (k_cache != nullptr) {
      k_cache[cache_offset + p] = k0_rot;
      k_cache[cache_offset + p + half_rot] = k1_rot;
    }
    if (k_cache_f16 != nullptr) {
      k_cache_f16[f16_offset + p] = __float2half_rn(k0_rot);
      k_cache_f16[f16_offset + p + half_rot] = __float2half_rn(k1_rot);
    }
  }
  for (std::size_t i = rotary_dim + tid; i < head_dim; i += blockDim.x) {
    const float key = s_norm[i];
    k_out[head_base + i] = key;
    if (k_cache != nullptr) {
      k_cache[cache_offset + i] = key;
    }
    if (k_cache_f16 != nullptr) {
      k_cache_f16[f16_offset + i] = __float2half_rn(key);
    }
  }

  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = v[head_base + i];
    if (v_cache != nullptr) {
      v_cache[cache_offset + i] = val;
    }
    if (v_cache_f16 != nullptr) {
      v_cache_f16[f16_offset + i] = __float2half_rn(val);
    }
  }
}

// Narrowed relative to core: `rope` is gone and the tail is
// `..., eps, row_key_begin, stream` so the packed window is a required argument
// that precedes the optional stream.
void LaunchBatchedFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps,
    const std::uint32_t* row_key_begin,
    const std::uint32_t* row_prefix_end, const std::uint32_t* row_prefix_begin,
    hipStream_t stream) {
  const dim3 grid(num_heads + num_kv_heads,
                  static_cast<unsigned int>(batch_size));
  BatchedFusedQKNormRoPEKvWriteKernel<<<grid, 256, 0, stream>>>(
      q, k, v, q_weight, k_weight, q_out, k_out, k_cache, v_cache,
      static_cast<__half*>(k_cache_f16), static_cast<__half*>(v_cache_f16),
      layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
      head_dim, rotary_dim, rope_theta, eps, row_key_begin, row_prefix_end,
      row_prefix_begin);
}
}  // namespace gufo::qwen3_reranker::hip
