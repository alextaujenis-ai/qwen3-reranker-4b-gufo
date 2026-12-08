#include "src/pack_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace gufo::qwen3_reranker {

std::size_t ClampBatchTokens(const std::int64_t requested,
                             const std::size_t ceiling) {
  if (requested <= 0) {
    return ceiling;
  }
  const std::size_t wanted = static_cast<std::size_t>(requested);
  return wanted < ceiling ? wanted : ceiling;
}

std::size_t QuantizedPackRows(std::size_t rows, std::size_t limit) {
  if (rows == 0) {
    return 0;
  }
  const std::size_t ceiling = limit < kRerankPackMaxRows ? limit
                                                         : kRerankPackMaxRows;
  const std::size_t rounded =
      ((rows + kRerankPackShapeStep - 1) / kRerankPackShapeStep) *
      kRerankPackShapeStep;
  return rounded > ceiling ? rows : rounded;
}

std::vector<RerankPack> PlanRerankPacks(
    const std::vector<std::size_t>& assembled_lengths, std::size_t max_rows) {
  std::vector<RerankPack> packs;
  for (std::size_t index = 0; index < assembled_lengths.size(); ++index) {
    const std::size_t length = assembled_lengths[index];
    if (length == 0) {
      throw std::invalid_argument(
          "qwen3-reranker: document " + std::to_string(index) +
          " assembled to zero tokens; the prompt frame is missing");
    }
    if (length > max_rows) {
      throw std::invalid_argument(
          "qwen3-reranker: assembled document of " + std::to_string(length) +
          " tokens exceeds the " + std::to_string(max_rows) +
          "-row forward budget");
    }
    if (packs.empty() || packs.back().rows() + length > max_rows) {
      packs.emplace_back();
    }
    RerankPack& pack = packs.back();
    const std::uint32_t doc_begin = static_cast<std::uint32_t>(pack.rows());
    pack.documents.push_back(index);
    pack.row_key_begin.resize(pack.row_key_begin.size() + length, doc_begin);
    pack.answer_row.push_back(doc_begin + length - 1);
    pack.max_window = std::max(pack.max_window, length);
  }
  return packs;
}

}  // namespace gufo::qwen3_reranker
