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

namespace {

/// Leading tokens `a` and `b` share.
std::size_t CommonPrefixLength(const std::vector<std::uint32_t>& a,
                               const std::vector<std::uint32_t>& b) {
  const std::size_t limit = std::min(a.size(), b.size());
  std::size_t common = 0;
  while (common < limit && a[common] == b[common]) {
    ++common;
  }
  return common;
}

/// One query group of a pack: the anchor document its prefix is matched
/// against, the running LCP span over every member (at least `min_shared`,
/// and always shorter than every member so each keeps an answer row), the
/// head's first row once assigned, and the members in request order.
struct QueryGroup {
  std::size_t anchor{0};
  std::size_t span{0};
  std::uint32_t head_row{0};
  std::vector<std::size_t> members;
};

}  // namespace

DedupLayout BuildDedupLayout(
    const std::vector<std::vector<std::uint32_t>>& sequences,
    std::size_t min_shared) {
  DedupLayout layout;
  if (sequences.size() < 2) {
    return layout;
  }
  // Bucket documents into query groups by exact token-prefix match, greedy
  // first-fit in request order. A document joins the first open group whose
  // anchor shares at least `min_shared` leading tokens with it and leaves
  // both a non-empty suffix; the running span then stays below every member
  // by induction. A document that joins nothing opens a fresh bucket with
  // itself as anchor, so a later same-query document still finds a home.
  std::vector<QueryGroup> groups;
  std::vector<long> group_of(sequences.size(), -1);
  for (std::size_t doc = 0; doc < sequences.size(); ++doc) {
    for (std::size_t g = 0; g < groups.size(); ++g) {
      const std::size_t lcp =
          CommonPrefixLength(sequences[groups[g].anchor], sequences[doc]);
      if (lcp < min_shared || lcp >= sequences[doc].size() ||
          lcp >= sequences[groups[g].anchor].size()) {
        continue;
      }
      groups[g].members.push_back(doc);
      groups[g].span = std::min(groups[g].span, lcp);
      group_of[doc] = static_cast<long>(g);
      break;
    }
    if (group_of[doc] < 0) {
      QueryGroup fresh;
      fresh.anchor = doc;
      fresh.span = sequences[doc].size();
      fresh.members.push_back(doc);
      groups.push_back(std::move(fresh));
      group_of[doc] = static_cast<long>(groups.size() - 1);
    }
  }
  // A bucket hoists only with two or more members: copying a lone document's
  // head once saves nothing, and a size-one group degenerates to today's
  // whole-document rows automatically.
  std::size_t hoisted_rows = 0;
  std::size_t hoisting_groups = 0;
  std::vector<bool> hoists(groups.size(), false);
  for (std::size_t g = 0; g < groups.size(); ++g) {
    hoists[g] = groups[g].members.size() >= 2 && groups[g].span >= min_shared;
    if (hoists[g]) {
      hoisted_rows += groups[g].span;
      ++hoisting_groups;
    }
  }
  if (hoisted_rows == 0) {
    return layout;
  }
  // Emit in request order: a hoisting group's anchor first re-emits its head
  // as the group's shared rows at `[head_row, head_row + span)`, then every
  // member's suffix. Rows of earlier groups never reappear, so
  // `row_key_begin` stays globally non-decreasing and a block's sweep floor
  // may still be read from its first row.
  std::uint32_t row = 0;
  std::size_t unhoisted = 0;
  for (std::size_t doc = 0; doc < sequences.size(); ++doc) {
    const std::size_t g = static_cast<std::size_t>(group_of[doc]);
    const std::size_t length = sequences[doc].size();
    if (!hoists[g]) {
      layout.segments.push_back({static_cast<std::uint32_t>(doc), 0U,
                                 static_cast<std::uint32_t>(length)});
      for (std::size_t i = 0; i < length; ++i) {
        layout.row_key_begin.push_back(row);
        layout.row_prefix_begin.push_back(0U);
        layout.row_prefix_end.push_back(0U);
      }
      row += static_cast<std::uint32_t>(length);
      unhoisted += length;
      layout.hoist_offset_per_doc.push_back(unhoisted - row);
      continue;
    }
    QueryGroup& group = groups[g];
    const std::uint32_t span = static_cast<std::uint32_t>(group.span);
    if (doc == group.anchor) {
      group.head_row = row;
      layout.segments.push_back(
          {static_cast<std::uint32_t>(doc), 0U, span});
      for (std::uint32_t i = 0; i < span; ++i) {
        layout.row_key_begin.push_back(row + span);
        layout.row_prefix_begin.push_back(row);
        layout.row_prefix_end.push_back(row + span);
      }
      row += span;
      // The head is the anchor's own head: it sits inside the anchor's
      // un-deduped row span, so the un-hoisted cursor advances by the
      // document's full length below, not by the head again.
    }
    layout.segments.push_back({static_cast<std::uint32_t>(doc), span,
                               static_cast<std::uint32_t>(length)});
    const std::uint32_t own = row;
    for (std::size_t i = span; i < length; ++i) {
      layout.row_key_begin.push_back(own);
      layout.row_prefix_begin.push_back(group.head_row);
      layout.row_prefix_end.push_back(group.head_row + span);
    }
    row += static_cast<std::uint32_t>(length - span);
    unhoisted += length;
    layout.hoist_offset_per_doc.push_back(unhoisted - row);
  }
  layout.shared_prefix = hoisted_rows;
  layout.groups = hoisting_groups;
  return layout;
}

std::vector<std::uint32_t> BuildForwardTokenImage(
    const std::vector<std::vector<std::uint32_t>>& sequences,
    const std::vector<PackSegment>& segments, std::size_t rows) {
  std::vector<std::uint32_t> tokens;
  tokens.reserve(rows);
  if (segments.empty()) {
    for (const std::vector<std::uint32_t>& doc : sequences) {
      tokens.insert(tokens.end(), doc.begin(), doc.end());
    }
  } else {
    for (const PackSegment& segment : segments) {
      const std::vector<std::uint32_t>& doc = sequences[segment.doc];
      tokens.insert(tokens.end(), doc.begin() + segment.begin,
                    doc.begin() + segment.end);
    }
  }
  if (tokens.size() > rows) {
    throw std::invalid_argument(
        "qwen3-reranker: token image of " + std::to_string(tokens.size()) +
        " rows exceeds the " + std::to_string(rows) + "-row forward");
  }
  tokens.resize(rows, 0U);
  return tokens;
}

std::vector<std::uint32_t> BuildForwardTokenImage(
    const std::vector<std::vector<std::uint32_t>>& sequences,
    const std::vector<std::size_t>& documents, std::size_t shared_prefix,
    std::size_t rows) {
  std::vector<PackSegment> segments;
  if (shared_prefix > 0 && !documents.empty()) {
    segments.push_back({static_cast<std::uint32_t>(documents[0]), 0U,
                        static_cast<std::uint32_t>(shared_prefix)});
  }
  for (const std::size_t index : documents) {
    const std::size_t begin = shared_prefix > 0 ? shared_prefix : 0;
    segments.push_back({static_cast<std::uint32_t>(index),
                        static_cast<std::uint32_t>(begin),
                        static_cast<std::uint32_t>(sequences[index].size())});
  }
  return BuildForwardTokenImage(sequences, segments, rows);
}

}  // namespace gufo::qwen3_reranker

