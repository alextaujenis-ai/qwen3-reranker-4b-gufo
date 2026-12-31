#ifndef GUFO_QWEN3_RERANKER_HIP_WEIGHT_PITCH_HPP_
#define GUFO_QWEN3_RERANKER_HIP_WEIGHT_PITCH_HPP_

#include <cstddef>

namespace gufo::qwen3_reranker {

// Row pitch, in elements, for uploaded projection weights: k + 64, the value
// the in-tree engine shipped at gufo v0.43.0 (engine.cpp:26-29, where every
// ladder k — this model's 1024, 2560, 4096, 9728 — carries +64). The +64
// elements (128 bytes) keep the row stride a multiple of 16, so Tensile's
// 16-byte vectorized-load class is preserved, while moving every row head off
// the 256-byte boundary for this model's k values — (k+64)*2 is a multiple of
// 128 but never of 256 at k = 1024, 2560, 4096, 9728.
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
