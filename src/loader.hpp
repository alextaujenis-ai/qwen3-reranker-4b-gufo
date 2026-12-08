#ifndef GUFO_QWEN3_RERANKER_LOADER_HPP_
#define GUFO_QWEN3_RERANKER_LOADER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "config.hpp"

namespace gufo::qwen3_reranker {

/// One located tensor: header-validated shape and a pointer into an mmap'd
/// shard. Pages fault in on first touch, so merely holding a loaded model
/// costs address space, not RSS.
struct TensorView {
  std::vector<std::uint64_t> shape;
  const std::byte* data{nullptr};
  std::uint64_t bytes{0};

  [[nodiscard]] std::uint64_t rows() const noexcept {
    return shape.empty() ? 0 : shape[0];
  }
};

/// The safetensors weights of Qwen3-Reranker-4B: 398 BF16 tensors across the
/// two shards, every one checked against the pinned dense config at load.
/// `lm_head` is not a tensor - the checkpoint ties word embeddings, so
/// `LmHeadRow` hands out rows of `model.embed_tokens.weight`.
class Qwen3RerankerWeights {
public:
  Qwen3RerankerWeights();
  ~Qwen3RerankerWeights();
  Qwen3RerankerWeights(const Qwen3RerankerWeights&) = delete;
  Qwen3RerankerWeights& operator=(const Qwen3RerankerWeights&) = delete;

  /// Zero-copy view of one tensor by its checkpoint name, or nullptr.
  [[nodiscard]] const TensorView* Find(std::string_view name) const noexcept;

  /// Row `token_id` of the tied embedding matrix (hidden_size BF16 values).
  /// Null when the id is outside the vocabulary.
  [[nodiscard]] const std::byte* LmHeadRow(std::uint32_t token_id) const noexcept;

  /// Layer tensor by index and suffix, e.g. (7, "self_attn.q_proj.weight").
  [[nodiscard]] const TensorView* Layer(std::uint32_t layer,
                                        std::string_view suffix) const noexcept;

  [[nodiscard]] std::size_t tensor_count() const noexcept {
    return tensors_.size();
  }
  [[nodiscard]] std::uint64_t total_tensor_bytes() const noexcept {
    return total_tensor_bytes_;
  }

private:
  friend std::unique_ptr<Qwen3RerankerWeights> LoadQwen3RerankerWeights(
      const std::filesystem::path&, const Qwen3RerankerConfig&,
      std::string*, bool);

  struct Shard;
  std::vector<std::shared_ptr<Shard>> shards_;
  std::unordered_map<std::string, TensorView> tensors_;
  std::uint64_t total_tensor_bytes_ = 0;
};

/// Loads `root`/model.safetensors.index.json, maps the referenced shards and
/// requires every tensor the pinned config implies: 36 layers x 11 tensors,
/// plus `model.embed_tokens.weight` [vocab,hidden] and `model.norm.weight`
/// [hidden]. Any missing, misnamed, mis-dtype'd or mis-shaped tensor fails
/// the load naming that tensor; nothing degrades to a default.
///
/// `require_all=false` skips the completeness sweep and only validates the
/// tensors that are present (shapes, dtypes, extents). It exists for
/// header-level tests over tiny fixtures; production callers use the
/// default and get the full 398-tensor contract.
[[nodiscard]] std::unique_ptr<Qwen3RerankerWeights> LoadQwen3RerankerWeights(
    const std::filesystem::path& root, const Qwen3RerankerConfig& config,
    std::string* error, bool require_all = true);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_LOADER_HPP_
