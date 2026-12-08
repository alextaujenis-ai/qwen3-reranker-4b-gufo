#ifndef GUFO_QWEN3_RERANKER_CONFIG_HPP_
#define GUFO_QWEN3_RERANKER_CONFIG_HPP_

#include <cstdint>
#include <filesystem>
#include <string>

namespace gufo::qwen3_reranker {

/// The dense Qwen3 shape of Qwen3-Reranker-4B, pinned to revision
/// 22e683669bc0f0bd69640a1354a6d0aebcfeede5. `Parse` accepts any config that
/// is a valid Qwen3 dense causal-LM description; the reranker's own gate is
/// `IsPinnedRerankerShape` plus the LogitScore head check in probe.cpp (the
/// Qwen3-Embedding checkpoint carries the same dense fields, so shape alone
/// is never identity).
struct Qwen3RerankerConfig {
  std::uint32_t vocab_size = 0;
  std::uint32_t num_hidden_layers = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t num_attention_heads = 0;
  std::uint32_t num_key_value_heads = 0;
  std::uint32_t head_dim = 0;
  double rope_theta = 0.0;
  double rms_norm_eps = 0.0;
  bool tie_word_embeddings = false;

  /// Rows of the query projection: num_attention_heads x head_dim.
  [[nodiscard]] std::uint32_t q_width() const {
    return num_attention_heads * head_dim;
  }

  /// Rows of the key and value projections: num_key_value_heads x head_dim.
  [[nodiscard]] std::uint32_t kv_width() const {
    return num_key_value_heads * head_dim;
  }

  /// Queries sharing one KV head (32/8 = 4 for the pinned shape).
  [[nodiscard]] std::uint32_t query_group_size() const {
    return num_key_value_heads == 0
               ? 0
               : num_attention_heads / num_key_value_heads;
  }
};

/// Pinned reranker values: 36 layers, hidden 2560, vocab 151669, 32 query /
/// 8 KV heads at head_dim 128, tied embeddings.
[[nodiscard]] bool IsPinnedRerankerShape(const Qwen3RerankerConfig& config);

/// Parses `config.json` text into `out`; on rejection `error` names the key.
[[nodiscard]] bool ParseQwen3RerankerConfig(const std::string& text,
                                            Qwen3RerankerConfig* out,
                                            std::string* error);

/// Reads and parses `<model_root>/config.json`.
[[nodiscard]] bool LoadQwen3RerankerConfig(const std::filesystem::path& root,
                                           Qwen3RerankerConfig* out,
                                           std::string* error);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_CONFIG_HPP_
