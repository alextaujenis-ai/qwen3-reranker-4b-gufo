#ifndef GUFO_QWEN3_RERANKER_HIP_WEIGHT_PITCH_HPP_
#define GUFO_QWEN3_RERANKER_HIP_WEIGHT_PITCH_HPP_

#include <cstddef>

namespace gufo::qwen3_reranker {

// Row pitch, in elements, for uploaded projection weights: k + 64, the value
// the in-tree engine shipped at gufo v0.43.0 (engine.cpp:26-29, where every
// ladder k — 1024, 2048, 3072 — carries +64). The +64 elements (128 bytes)
// decorrelate the row-head alignment class — (k+64)*2 is no longer a multiple
// of 64 or 256 for this model's k values — while staying a multiple of 16, so
// Tensile's 16-byte vectorized-load class is preserved.
constexpr std::size_t kWeightPitchPadElements = 64;

/// Element pitch of an uploaded projection row with input dim `k`. Padding
/// elements are zeroed at upload and lie strictly outside every row's width:
/// hipBLASLt and hipBLAS derive their reads from the layout extents (rows = k
/// per column), so no reader ever touches them — the repack is addressing,
/// not data.
[[nodiscard]] constexpr std::size_t WeightPitch(std::size_t k) {
  return k + kWeightPitchPadElements;
}

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_HIP_WEIGHT_PITCH_HPP_
