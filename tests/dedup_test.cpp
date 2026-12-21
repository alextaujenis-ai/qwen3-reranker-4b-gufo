// Shared-prefix dedup: the pure host layout a packed forward assembles when
// every document in a pack opens with the same tokens. The head is packed once
// at rows [0, S) and every document carries only its own suffix, so a row's
// live key set becomes the union of the shared interval [0, row_prefix_end)
// and its own causal window [row_key_begin, row]. This file guards the three
// decisions that keep that honest: the LCP rules (when a pack dedups at all),
// the layout rule (the two per-row arrays and their invariants), and the mask
// parity (prefix_end == 0 reproduces the single-window predicate exactly, so
// the off path is bit-for-bit the shipped one).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/hip/kernels/attention_policy.hpp"
#include "src/pack_plan.hpp"

namespace pack = gufo::qwen3_reranker;
namespace hipk = gufo::qwen3_reranker::hip;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL rerank_dedup_test: " << message << '\n';
    std::exit(1);
  }
}

/// The shared head: 40 tokens, no interior repetition that a body could
/// accidentally extend.
std::vector<std::uint32_t> Head() {
  std::vector<std::uint32_t> head(40);
  for (std::uint32_t i = 0; i < head.size(); ++i) {
    head[i] = i + 1;
  }
  return head;
}

/// A document: the shared head followed by `body` tokens unique to `tag`.
std::vector<std::uint32_t> Doc(std::uint32_t tag, std::size_t body) {
  std::vector<std::uint32_t> doc = Head();
  for (std::size_t i = 0; i < body; ++i) {
    doc.push_back(1000 + tag * 100 + static_cast<std::uint32_t>(i));
  }
  return doc;
}

constexpr std::size_t kMinShared = 32;

/// Host replica of the two-phase tile plan in attention_wmma.hip (the
/// `own_floor` / `shared_tiles` / `tile_start` block), arithmetically
/// identical on purpose: the grid below audits the kernel's schedule against
/// the mask, and a replica that drifts audits a fiction. `start_pos` is 0 and
/// `key_begin` is 0, which is what the reranker launcher passes.
std::vector<std::uint32_t> KernelTilePlan(
    std::size_t batch_size, std::uint32_t block_begin,
    const std::vector<std::uint32_t>& row_key_begin,
    const std::vector<std::uint32_t>* row_prefix_end) {
  constexpr std::uint32_t kKeys = hipk::kWmmaAttentionKeys;
  const std::uint32_t context_end = static_cast<std::uint32_t>(batch_size);
  const std::uint32_t max_visible =
      std::min(context_end, block_begin + hipk::kWmmaAttentionQueryRows);
  std::uint32_t own_floor = row_key_begin[block_begin] & ~(kKeys - 1u);
  std::uint32_t shared_tiles = 0;
  if (row_prefix_end != nullptr) {
    const std::uint32_t head = (*row_prefix_end)[block_begin];
    shared_tiles =
        std::min((head + kKeys - 1u) / kKeys, own_floor / kKeys);
  }
  own_floor = std::min(own_floor, max_visible);
  const std::uint32_t own_tiles = max_visible > own_floor
                                      ? (max_visible - own_floor + kKeys - 1u) /
                                            kKeys
                                      : 0u;
  std::vector<std::uint32_t> plan;
  plan.reserve(own_tiles + shared_tiles);
  for (std::uint32_t t = 0; t < own_tiles; ++t) {
    plan.push_back(own_floor + t * kKeys);
  }
  for (std::uint32_t t = 0; t < shared_tiles; ++t) {
    plan.push_back(t * kKeys);
  }
  return plan;
}

[[noreturn]] void FailGrid(const std::string& what, std::uint32_t block,
                           std::uint32_t row, std::uint32_t tile,
                           std::uint32_t key) {
  std::cerr << "FAIL rerank_dedup_test: " << what << " (block @" << block
            << ", row " << row << ", tile @" << tile << ", key " << key
            << ")\n";
  std::exit(1);
}

/// Audits one pack against the tile plan: per 32-row block, every key the
/// mask predicate makes visible to a block row must lie inside a swept tile
/// (so the skipped gap is provably invisible), every swept tile must hold at
/// least one visible key (a swept-but-dead tile is the cost piece 1 exists to
/// remove), and the batched kernel's `key_at` walk must visit exactly the set
/// the predicate admits. `expect_skips` asserts the layout actually exercises
/// the gap, so the grid cannot pass by covering nothing.
void AuditTilePlan(const pack::DedupLayout& layout, const char* label,
                   bool expect_skips) {
  const std::uint32_t context_end =
      static_cast<std::uint32_t>(layout.row_key_begin.size());
  std::size_t blocks = 0;
  std::size_t skipped_total = 0;
  for (std::uint32_t block = 0;
       block < context_end; block += hipk::kWmmaAttentionQueryRows) {
    const std::vector<std::uint32_t> plan = KernelTilePlan(
        context_end, block, layout.row_key_begin, &layout.row_prefix_end);
    ++blocks;
    std::vector<bool> swept_key(context_end, false);
    for (const std::uint32_t start : plan) {
      swept_key[start] = true;
    }
    const std::uint32_t max_visible = std::min(
        context_end, block + hipk::kWmmaAttentionQueryRows);
    for (std::uint32_t tile = 0; tile < max_visible;
         tile += hipk::kWmmaAttentionKeys) {
      if (!swept_key[tile]) ++skipped_total;
    }
    const std::uint32_t row_hi =
        std::min(context_end, block + hipk::kWmmaAttentionQueryRows);
    for (std::uint32_t row = block; row < row_hi; ++row) {
      const std::uint32_t key_lo = layout.row_key_begin[row];
      const std::uint32_t prefix_end = layout.row_prefix_end[row];
      for (std::uint32_t key = 0; key < context_end; ++key) {
        const bool visible = hipk::AttentionKeyVisible(
            key, row, context_end, key_lo, prefix_end);
        if (visible && !swept_key[key & ~static_cast<std::uint32_t>(
                                  hipk::kWmmaAttentionKeys - 1u)]) {
          FailGrid("a visible key sits in a skipped tile", block, row,
                   key & ~(hipk::kWmmaAttentionKeys - 1u), key);
        }
        // The cross-kernel claim: the batched walk visits key `p < prefix_end
        // ? p : key_lo + (p - prefix_end)` for p in [0, seq_len); solving for
        // which p lands on `key` gives the disjunction below.
        const std::uint32_t seq_len = prefix_end + row + 1u - key_lo;
        const bool walked =
            (key < prefix_end && key < seq_len) || (key >= key_lo && key <= row);
        if (visible != walked) {
          FailGrid("the batched key_at walk and the mask predicate disagree",
                   block, row, key & ~(hipk::kWmmaAttentionKeys - 1u), key);
        }
      }
    }
    for (const std::uint32_t start : plan) {
      const std::uint32_t key_hi =
          std::min(context_end, start + hipk::kWmmaAttentionKeys);
      bool live = false;
      for (std::uint32_t key = start; key < key_hi && !live; ++key) {
        for (std::uint32_t row = block; row < row_hi && !live; ++row) {
          live = hipk::AttentionKeyVisible(key, row, context_end,
                                           layout.row_key_begin[row],
                                           layout.row_prefix_end[row]);
        }
      }
      if (!live) FailGrid("a swept tile is fully masked for this block", block,
                          0, start, start);
    }
  }
  if (expect_skips && skipped_total == 0) {
    FailGrid("the layout skipped no gap tiles, so the grid proves nothing",
             0, 0, 0, 0);
  }
  std::cout << "ok   tile-plan parity [" << label << "]: " << context_end
            << " rows, " << blocks << " blocks, " << skipped_total
            << " gap tiles skipped, every swept tile live, every visible key "
               "covered, key_at walk agrees\n";
}

}  // namespace

int main() {
  // The happy path: two documents sharing a 40-token head dedup to
  // head + two suffixes, with the layout rule's exact array values.
  {
    const std::vector<std::vector<std::uint32_t>> seqs{Doc(0, 20), Doc(1, 30)};
    const pack::DedupLayout layout = pack::BuildDedupLayout(seqs, kMinShared);
    Check(layout.shared_prefix == 40, "two documents with a shared head did not dedup to the head");
    Check(layout.row_key_begin.size() == 90 && layout.row_prefix_end.size() == 90,
          "layout rows are not head + summed suffixes");
    for (std::size_t row = 0; row < 40; ++row) {
      Check(layout.row_key_begin[row] == 40 && layout.row_prefix_end[row] == 40,
            "a head row does not rope from zero and see [0,q] through the prefix interval");
    }
    for (std::size_t row = 40; row < 60; ++row) {
      Check(layout.row_key_begin[row] == 40 && layout.row_prefix_end[row] == 40,
            "first suffix rows are wrong");
    }
    for (std::size_t row = 60; row < 90; ++row) {
      Check(layout.row_key_begin[row] == 60 && layout.row_prefix_end[row] == 40,
            "second suffix rows are wrong");
    }
  }

  // Row keys stay non-decreasing, the property the WMMA sweep floor relies on.
  {
    const std::vector<std::vector<std::uint32_t>> seqs{Doc(0, 5), Doc(1, 9), Doc(2, 3)};
    const pack::DedupLayout layout = pack::BuildDedupLayout(seqs, kMinShared);
    Check(layout.shared_prefix == 40, "three documents did not share the head");
    Check(layout.row_key_begin.size() == 40 + 17, "three-doc layout row count is wrong");
    for (std::size_t row = 1; row < layout.row_key_begin.size(); ++row) {
      Check(layout.row_key_begin[row] >= layout.row_key_begin[row - 1],
            "row_key_begin decreased across the layout");
    }
  }

  // A single document has nothing to share.
  {
    const std::vector<std::vector<std::uint32_t>> seqs{Doc(0, 20)};
    const pack::DedupLayout layout = pack::BuildDedupLayout(seqs, kMinShared);
    Check(layout.shared_prefix == 0, "a one-document pack deduped");
    Check(layout.row_key_begin.empty() && layout.row_prefix_end.empty(),
          "a refused layout still emitted row arrays");
  }

  // Documents that differ inside the head share less than the floor: refused.
  {
    std::vector<std::vector<std::uint32_t>> seqs{Doc(0, 20), Doc(1, 20)};
    seqs[1][10] = 999;  // divergence at token 10, below the 32-row floor
    const pack::DedupLayout layout = pack::BuildDedupLayout(seqs, kMinShared);
    Check(layout.shared_prefix == 0, "a 10-token shared prefix under the floor was accepted");
  }

  // The floor is inclusive: exactly 32 shared tokens dedups.
  {
    std::vector<std::vector<std::uint32_t>> seqs{Doc(0, 20), Doc(1, 20)};
    seqs[1][32] = 999;  // divergence just past 32 shared tokens
    const pack::DedupLayout layout = pack::BuildDedupLayout(seqs, kMinShared);
    Check(layout.shared_prefix == 32, "exactly the floor of shared tokens was refused");
  }

  // A document that IS the whole common prefix would have an empty suffix and
  // no answer row of its own: refused.
  {
    const std::vector<std::vector<std::uint32_t>> seqs{Doc(0, 0), Doc(1, 20)};
    const pack::DedupLayout layout = pack::BuildDedupLayout(seqs, kMinShared);
    Check(layout.shared_prefix == 0, "a document equal to the shared prefix was accepted");
  }

  // The mask predicate with prefix_end == 0 is the shipped single-window
  // predicate on a swept (begin, key, query, context) grid.
  {
    for (std::uint32_t begin = 0; begin < 4; ++begin) {
      for (std::uint32_t query = 0; query < 24; ++query) {
        for (std::uint32_t key = 0; key < 24; ++key) {
          const bool shipped = key < 24 && key >= begin && key <= query;
          Check(hipk::AttentionKeyVisible(key, query, 24, begin, 0) == shipped,
                "prefix_end=0 changed the single-window mask");
        }
      }
    }
  }

  // The two-interval form: head rows [0, pe) plus own window [begin, q].
  {
    const std::uint32_t pe = 40;
    const std::uint32_t begin = 60;
    for (std::uint32_t query = 60; query < 70; ++query) {
      for (std::uint32_t key = 0; key < 90; ++key) {
        const bool want = key < 90 && key <= query && (key < pe || key >= begin);
        Check(hipk::AttentionKeyVisible(key, query, 90, begin, pe) == want,
              "the two-interval mask missed the head or leaked the gap");
      }
    }
  }

  // Tile-plan parity on two shapes: the clip binds at the floor (a short
  // third document keeps every block's gap empty) and the long-suffix pack
  // that opens a real multi-tile gap ahead of the last document.
  {
    const std::vector<std::vector<std::uint32_t>> clip_seqs{Doc(0, 20),
                                                            Doc(1, 30)};
    AuditTilePlan(pack::BuildDedupLayout(clip_seqs, kMinShared),
                  "clip-at-floor", /*expect_skips=*/false);
    const std::vector<std::vector<std::uint32_t>> gap_seqs{Doc(0, 20),
                                                           Doc(1, 30),
                                                           Doc(2, 40)};
    AuditTilePlan(pack::BuildDedupLayout(gap_seqs, kMinShared), "long-suffix",
                  /*expect_skips=*/true);
  }

  std::cout << "PASS rerank_dedup_test\n";
  return 0;
}
