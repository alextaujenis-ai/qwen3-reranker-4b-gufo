#ifndef GUFO_QWEN3_RERANKER_HIP_KERNELS_ATTENTION_POLICY_HPP_
#define GUFO_QWEN3_RERANKER_HIP_KERNELS_ATTENTION_POLICY_HPP_

// Vendored subset of gufo core's `hip_common/attention_policy.hpp`, restricted
// to what the reranker's own attention kernels consume. The rest of core's
// policy (execution-policy fuses, split-K decode, the accelerated-shape table)
// stays in `gufo::hip::detail` and is deliberately absent here.
//
// Pinning the geometry table locally is the point, not a shortcut: this
// extension refuses every head triple outside `kAcceleratedAttentionShapes`
// rather than inherit a table it does not control. The rows and the shape
// predicates are core's, from attention_policy.hpp at tag `v0.42.0`
// (`4c07096a`): the 24/4/256 row and its constants at :21-23 and :114-117. The
// WMMA tile constants come from attention_wmma.hip at the same ref, :124-128
// (32 query rows over 16 keys, 2 query heads per block). The second table row,
// 32/8/128, is this checkpoint's geometry and is the extension's own addition.
// All of it is copied so the accelerated route re-syncs against a newer gufo as
// a three-way diff.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#define GUFO_QWEN3_RERANKER_HIP_HOST_DEVICE __host__ __device__
#else
#define GUFO_QWEN3_RERANKER_HIP_HOST_DEVICE
#endif

namespace gufo::qwen3_reranker::hip {

// Core's tiled-kernel geometry, kept under core's name because it is row 1 of
// the table below and the tile constants are shared with that port. This
// extension's own checkpoint is the second row.
inline constexpr std::uint32_t kTiledAttentionQueryHeads{24};
inline constexpr std::uint32_t kTiledAttentionKvHeads{4};
inline constexpr std::uint32_t kTiledAttentionHeadDim{256};

// gfx1151 has 64 KiB LDS per workgroup. The baseline also reserves one
// float per reduction lane, so a full 16K score row already exceeds it.
inline constexpr std::size_t kBatchedAttentionLdsScoreLimit{
    64 * 1024 / sizeof(float) - 256};

[[nodiscard]] constexpr bool BatchedAttentionScoresFitLds(
    std::size_t sequence_length) noexcept {
  return sequence_length <= kBatchedAttentionLdsScoreLimit;
}

struct AttentionSupportParams {
  std::size_t batch_size{0};
  std::uint32_t start_pos{0};
  std::uint32_t max_context{0};
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
  bool has_k_cache_f16{false};
  bool has_v_cache_f16{false};
};

// Softmax scale for Q.K^T: 1 / sqrt(head_dim), the same expression the
// sibling attention kernels carry inline. At the accelerated shape head_dim is
// 256, so this evaluates to 1/16.
[[nodiscard]] GUFO_QWEN3_RERANKER_HIP_HOST_DEVICE inline float AttentionScale(
    std::uint32_t head_dim) noexcept {
  return 1.0F / std::sqrt(static_cast<float>(head_dim));
}

// A query-head / KV-head / head-dimension triple an accelerated attention
// kernel is instantiated for.
struct AcceleratedAttentionShape {
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
};

// The WMMA prefill tile: 32 query rows x 2 query heads over 16 keys per block,
// launched with 256 threads. The kernel derives its LDS sizes, wave split and
// register staging from these, so they live here where a host test can read
// them too.
inline constexpr std::uint32_t kWmmaAttentionQueryRows{32};
inline constexpr std::uint32_t kWmmaAttentionHeadsPerBlock{2};
inline constexpr std::uint32_t kWmmaAttentionKeys{16};
inline constexpr std::uint32_t kWmmaAttentionThreads{256};
// One K-staging step moves a uint4, so every thread takes 8 halves of one key
// row. Together with the key count this is what fixes head_dim's granularity.
inline constexpr std::uint32_t kWmmaAttentionStagingHalves{8};

// The accelerated shape set, verbatim from core: each row is a geometry an
// accelerated kernel is actually instantiated for, so adding a geometry is a new
// row plus that instantiation rather than a new branch in a support predicate.
// Row 1 can never be served here -- `IsPinnedRerankerShape` (src/config.cpp)
// refuses to load a checkpoint that is not row 2 -- but it keeps this table, and
// the tile constants above, exactly core's, and the launcher proves it dispatches
// from the table rather than from one hardcoded triple.
inline constexpr std::array<AcceleratedAttentionShape, 2>
    kAcceleratedAttentionShapes{{
        {kTiledAttentionQueryHeads, kTiledAttentionKvHeads,
         kTiledAttentionHeadDim},  // Qwen3-Next prefill
        {32, 8, 128},              // Qwen3-Reranker-4B prefill
    }};

[[nodiscard]] constexpr bool IsAcceleratedAttentionShape(
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) noexcept {
  for (const auto& shape : kAcceleratedAttentionShapes) {
    if (shape.num_heads == num_heads && shape.num_kv_heads == num_kv_heads &&
        shape.head_dim == head_dim) {
      return true;
    }
  }
  return false;
}

// Whether the WMMA tile can be compiled for a geometry at all: GQA has to split
// across the query heads one block owns, and the K staging -- every thread
// takes 8 halves of one key row across the tile's keys -- has to fill the block
// exactly. That last condition is what holds head_dim to whole 16-wide WMMA
// k-steps evenly split across the kernel's eight waves.
[[nodiscard]] constexpr bool WmmaShapeIsInstantiable(
    AcceleratedAttentionShape shape) noexcept {
  const std::uint32_t gqa =
      shape.num_kv_heads != 0 ? shape.num_heads / shape.num_kv_heads : 0;
  return shape.num_heads != 0 && shape.num_kv_heads != 0 &&
         shape.num_heads % shape.num_kv_heads == 0 &&
         gqa % kWmmaAttentionHeadsPerBlock == 0 &&
         (kWmmaAttentionKeys * shape.head_dim) %
                 (kWmmaAttentionThreads * kWmmaAttentionStagingHalves) ==
             0;
}

// Everything the accelerated routes need besides the head geometry: a
// non-empty batch, a context that holds it, and an FP16 KV cache to read.
[[nodiscard]] constexpr bool AttentionCachesReady(
    const AttentionSupportParams& params) noexcept {
  return params.batch_size != 0 &&
         static_cast<std::size_t>(params.start_pos) + params.batch_size <=
             params.max_context &&
         params.has_k_cache_f16 && params.has_v_cache_f16;
}

// The WMMA prefill route serves every geometry in kAcceleratedAttentionShapes;
// core's second accelerated route, the tiled v_dot2 kernel, is not vendored
// here: the scalar batched kernel is shape-generic and answers everything the
// WMMA tile declines.
[[nodiscard]] constexpr bool IsWmmaAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return AttentionCachesReady(params) &&
         IsAcceleratedAttentionShape(params.num_heads, params.num_kv_heads,
                                     params.head_dim);
}


// The attention mask as one predicate shared by the host tests and both
// attention kernels: a key is visible when it is inside the context and the
// causal bound, and lies either in this row's shared-prefix interval
// `[prefix_begin, prefix_end)` or its own window `[row_begin, q]`. A pack
// hoists one head per query group, so the interval starts wherever that
// group's head sits; `prefix_begin == 0, prefix_end == 0` is the shipped
// single-window mask, so the dedup-off path is this exact expression
// evaluated with zero, not a second code path.
[[nodiscard]] GUFO_QWEN3_RERANKER_HIP_HOST_DEVICE constexpr bool
AttentionKeyVisible(std::uint32_t key_position, std::uint32_t absolute_query,
                    std::uint32_t context_end, std::uint32_t row_begin,
                    std::uint32_t prefix_begin, std::uint32_t prefix_end) noexcept {
  return key_position < context_end && key_position <= absolute_query &&
         (key_position >= row_begin ||
          (key_position >= prefix_begin && key_position < prefix_end));
}

// The single-head interval `[0, prefix_end)`, the shape every pack held
// before per-group heads existed and the shape the host parity grids pin.
[[nodiscard]] GUFO_QWEN3_RERANKER_HIP_HOST_DEVICE constexpr bool
AttentionKeyVisible(std::uint32_t key_position, std::uint32_t absolute_query,
                    std::uint32_t context_end, std::uint32_t row_begin,
                    std::uint32_t prefix_end) noexcept {
  return AttentionKeyVisible(key_position, absolute_query, context_end,
                             row_begin, 0U, prefix_end);
}

}  // namespace gufo::qwen3_reranker::hip

#undef GUFO_QWEN3_RERANKER_HIP_HOST_DEVICE

#endif  // GUFO_QWEN3_RERANKER_HIP_KERNELS_ATTENTION_POLICY_HPP_