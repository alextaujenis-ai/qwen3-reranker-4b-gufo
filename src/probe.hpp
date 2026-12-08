#ifndef GUFO_QWEN3_RERANKER_PROBE_HPP_
#define GUFO_QWEN3_RERANKER_PROBE_HPP_

#include <string>

namespace gufo::qwen3_reranker {

/// GPU-free identity check for the Qwen3-Reranker-4B model directory.
/// Identity is the explicit signal a caller asked for: `config.json` carrying
/// the pinned Qwen3 dense shape AND a `1_LogitScore/config.json` declaring
/// exactly the yes/no label ids the scoring contract needs. A Qwen3-Embedding
/// checkpoint has the same `config.json` but a pooling head, so it is refused
/// here; directory names and architecture strings are never consulted alone.
/// On rejection `error` (when non-null) names the failed condition.
[[nodiscard]] bool ProbeQwen3Reranker(const std::string& model_root,
                                      std::string* error = nullptr);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_PROBE_HPP_
