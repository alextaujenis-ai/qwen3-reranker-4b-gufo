// Batched RMSNorm over a packed rerank batch, extension-owned.
//
// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.43.0`
// (`b4ffa663`), path `src/families/qwen/kernels/prefill_norm.hip`, blob
// `81fcd99227aba10d81fcf2cbdacd57ef681343ad`. Retained region: :16-121 in
// full - `BatchedRMSNormKernel` and `LaunchBatchedRMSNorm`. Nothing else in
// the origin file is called by the reranker.
//
// The whole range matters, not just the generic loop: the `CachedDim != 0`
// instantiation (dim 5120, batch <= 64 - the reranker's decode shape) keeps the
// `__fmaf_rn` accumulation and closes its reduction tree with the `__shfl_down`
// 16->1 tail. Porting only the generic path changes results on that shape.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>

#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

template<std::size_t CachedDim = 0>
__global__ void BatchedRMSNormKernel(const float* __restrict__ x,
                                     const float* __restrict__ weight,
                                     float* __restrict__ out,
                                     hip_bfloat16* __restrict__ out_bf16,
                                     std::size_t batch_size, std::size_t dim,
                                     float eps) {
  const std::size_t b = blockIdx.x;
  if (b >= batch_size) {
    return;
  }

  const std::size_t tid = threadIdx.x;
  const std::size_t block_size = blockDim.x;
  const float* in_row = x + (b * dim);
  float* out_row = (out != nullptr) ? out + (b * dim) : nullptr;
  hip_bfloat16* out_bf16_row =
      (out_bf16 != nullptr) ? out_bf16 + (b * dim) : nullptr;

  static_assert(CachedDim % 256 == 0);
  constexpr std::size_t cached_items = CachedDim == 0 ? 1 : CachedDim / 256;
  float values[cached_items];
  float weights[cached_items];
  float sum_sq = 0.0F;
  if constexpr (CachedDim != 0) {
#pragma unroll
    for (std::size_t item = 0; item < cached_items; ++item) {
      const std::size_t i = tid + item * 256;
      const float val = in_row[i];
      values[item] = val;
      weights[item] = weight != nullptr ? weight[i] : 1.0F;
      // Unrolling must retain the generic loop's fused accumulation.
      sum_sq = __fmaf_rn(val, val, sum_sq);
    }
  } else {
    for (std::size_t i = tid; i < dim; i += block_size) {
      const float val = in_row[i];
      sum_sq += val * val;
    }
  }

  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();

  for (std::size_t stride = block_size / 2;
       stride > (CachedDim != 0 ? 16U : 0U); stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  if constexpr (CachedDim != 0) {
    // Finish the same descending tree in its first wave.
    if (tid < 32) {
      float sum = s_sum[tid];
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down(sum, offset);
      }
      if (tid == 0)
        s_sum[0] = sum;
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  if constexpr (CachedDim != 0) {
#pragma unroll
    for (std::size_t item = 0; item < cached_items; ++item) {
      const std::size_t i = tid + item * 256;
      const float normed = (values[item] * inv_rms) * weights[item];
      if (out_row != nullptr)
        out_row[i] = normed;
      if (out_bf16_row != nullptr)
        out_bf16_row[i] = hip_bfloat16(normed);
    }
  } else {
    for (std::size_t i = tid; i < dim; i += block_size) {
      const float w = (weight != nullptr) ? weight[i] : 1.0F;
      const float normed = (in_row[i] * inv_rms) * w;
      if (out_row != nullptr)
        out_row[i] = normed;
      if (out_bf16_row != nullptr)
        out_bf16_row[i] = hip_bfloat16(normed);
    }
  }
}

void LaunchBatchedRMSNorm(const float* x, const float* weight, float* out,
                          void* out_bf16, std::size_t batch_size,
                          std::size_t dim, float eps, hipStream_t stream) {
  // Verification and draft rows can retain the hidden vector across the
  // reduction. Large prefill batches keep the generic occupancy profile.
  if (dim == 5120 && batch_size <= 64) {
    BatchedRMSNormKernel<5120><<<batch_size, 256, 0, stream>>>(
        x, weight, out, static_cast<hip_bfloat16*>(out_bf16), batch_size, dim,
        eps);
    return;
  }
  BatchedRMSNormKernel<><<<batch_size, 256, 0, stream>>>(
      x, weight, out, static_cast<hip_bfloat16*>(out_bf16), batch_size, dim,
      eps);
}

}  // namespace gufo::qwen3_reranker::hip
