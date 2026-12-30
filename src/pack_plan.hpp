#ifndef GUFO_QWEN3_RERANKER_PACK_PLAN_HPP_
#define GUFO_QWEN3_RERANKER_PACK_PLAN_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::qwen3_reranker {

/// Rows one scoring forward may hold. This is the bound that keeps a
/// client-controlled document count from demanding an unbounded device
/// scratch set, and the knob that decides how many documents share one weight
/// read. Every document is already capped below it by the adapter
/// (`kMaxRerankSequenceTokens`), so a document always fits one pack.
/// 8320 = 65 x 128: one ladder rung above 8192, the row headroom that lets a
/// framed 8192-token document pack and quantize whole.
inline constexpr std::size_t kRerankPackMaxRows = 8320;

/// Rows one forward resolves its GEMM plans against. Every projection launch
/// passes the pack's row count as hipBLASLt's batch dimension, and the plan
/// cache is keyed by `(batch, M, K)`, so a pack of 1611 rows and a pack of 1612
/// rows are two different shapes - each one pays a full Tensile algorithm
/// resolution and installs a plan that never gets used again. A fused funnel
/// mints a fresh total nearly every batch, so an unquantized pack both stalls on
/// resolution and grows the plan set without bound. Rounding the row count up a
/// fixed ladder makes the shapes repeat: at most `kRerankPackMaxRows / 128` = 65
/// per projection site, resolved once each over the server's life.
///
/// The padding rows are real rows and cost real FLOPs, so the step is a
/// throughput decision, not a free one: it wastes at most 127 rows, about 1.5%
/// of a full 8320-row pack and 6% of a 2000-row one. A coarser ladder (powers of
/// two) would resolve 7 shapes instead of 64 and waste up to 2x; that trade is
/// not worth taking.
inline constexpr std::size_t kRerankPackShapeStep = 128;

/// The row count a pack of `rows` is padded up to, or `rows` itself when the
/// ladder would cross the operator's `limit` (the fused-forward budget is a
/// ceiling, and silently exceeding it is a defect even when the scratch set
/// could hold it). Never above `kRerankPackMaxRows`, which is what the device
/// row-key buffer is sized for. Idempotent, monotonic, and `rows == 0` maps to
/// `0` because an empty pack is not a forward.
[[nodiscard]] std::size_t QuantizedPackRows(std::size_t rows, std::size_t limit);

/// The row budget the operator asks for. A packed forward holds one row per
/// token, so `--max-batch-tokens` IS the row budget - no conversion and no
/// second budget dimension. The device scratch set is allocated for `ceiling`
/// rows when the runner is constructed, so a wider request is refused down to
/// the ceiling, and a value that is absent or non-positive means the
/// checkpoint's own context window, which is `ceiling`.
[[nodiscard]] std::size_t ClampBatchTokens(std::int64_t requested,
                                           std::size_t ceiling);

/// One device forward: consecutive documents whose assembled sequences are
/// concatenated into a single row range. Rows are pack-local, so the runner
/// hands the kernels the pack's own base pointers.
struct RerankPack {
  /// Indices into the request's `documents`, in request order.
  std::vector<std::size_t> documents;
  /// Per row: the first key row this row may attend to, i.e. the row its own
  /// document starts at. This is the block-diagonal window, and RoPE subtracts
  /// it to restart each document's positions at zero.
  std::vector<std::uint32_t> row_key_begin;
  /// Per row: the end of the shared-prefix interval this row also attends to.
  /// With dedup a row's live keys are `[0, row_prefix_end) ∪
  /// [row_key_begin, row)`; all-zero (or empty) is today's single window.
  std::vector<std::uint32_t> row_prefix_end;
  /// Rows of shared head hoisted to the front of this pack, 0 when none.
  std::size_t shared_prefix{0};
  /// Per document in `documents`: its last row, where the yes/no head reads.
  std::vector<std::size_t> answer_row;
  /// Longest document in the pack, the attention score window to size for.
  std::size_t max_window{0};

  [[nodiscard]] std::size_t rows() const { return row_key_begin.size(); }
};

/// Below this many shared rows a pack keeps its heads per document: copying
/// a shorter head through the forward costs less than the plan-shape churn
/// of hoisting it, and a shared system prefix alone (39 rows) is the floor's
/// reason to exist.
inline constexpr std::size_t kMinSharedPrefixRows = 32;

/// One contiguous span of the forward's token image: document `doc`'s tokens
/// `[begin, end)` written at the current cursor. The deduped layout emits a
/// pack as a segment list - one hoisted head per query group, then each
/// member's suffix - so the token image has exactly one home.
struct PackSegment {
  std::uint32_t doc;
  std::uint32_t begin;
  std::uint32_t end;
};

/// The row layout a deduped pack runs. Documents are bucketed into query
/// groups by exact token-prefix match at pack time: a document joins the
/// first open group whose anchor shares at least the caller's `min_shared`
/// tokens with it and leaves every member a non-empty suffix; a group's
/// hoisted span is the running LCP over its members. Each hoisted group
/// contributes one head of `S_g` rows at `[head_begin_g, head_begin_g + S_g)`,
/// then each member's suffix; a bucket that never hoists stores its documents
/// whole with an empty interval, which degenerates to today's layout. Head
/// rows carry `row_key_begin == head_end` (RoPE origin zero, live keys
/// through their group's interval); suffix rows carry their own document's
/// first packed row and the same interval. `row_key_begin` stays globally
/// non-decreasing. A pack where no bucket hoists returns `shared_prefix == 0`
/// and empty arrays, the caller's signal to run today's path.
struct DedupLayout {
  /// Rows hoisted across all groups (0 when no group hoists).
  std::size_t shared_prefix{0};
  /// Query groups that hoisted a head this pack.
  std::size_t groups{0};
  std::vector<std::uint32_t> row_key_begin;
  /// Per row: the end of this row's query group's head interval.
  std::vector<std::uint32_t> row_prefix_end;
  /// Per row: the start of this row's query group's head interval; 0 for a
  /// single-group pack and for every row of a pack that did not dedup.
  std::vector<std::uint32_t> row_prefix_begin;
  /// The token image as segment runs, in emission order.
  std::vector<PackSegment> segments;
  /// Per document slot in pack order: rows hoisted ahead of its answer row,
  /// so the scatter maps `pack.answer_row[slot] - hoist_offset_per_doc[slot]`.
  std::vector<std::size_t> hoist_offset_per_doc;
};

[[nodiscard]] DedupLayout BuildDedupLayout(
    const std::vector<std::vector<std::uint32_t>>& sequences, std::size_t min_shared);

/// The token image one forward uploads, built from the layout's segment list
/// (one head per query group plus every member's suffix), then zero-padded to
/// exactly `rows` entries. `segment.doc` indexes `sequences` directly, so
/// the caller passes the same vector the layout was built from - under dedup
/// that is the pack-local document list, not global request indices. An empty
/// segment list concatenates every sequence whole - today's un-deduped image.
/// Padding rows carry token 0 and are read
/// by nothing; the exact length is what keeps the device upload inside the
/// host buffer. Throws std::invalid_argument naming both numbers when the
/// assembled rows exceed `rows` - a caller sized the forward wrong.
[[nodiscard]] std::vector<std::uint32_t> BuildForwardTokenImage(
    const std::vector<std::vector<std::uint32_t>>& sequences,
    const std::vector<PackSegment>& segments, std::size_t rows);

/// The single-head shape: the shared head once (first document's first
/// `shared_prefix` tokens) plus every document's suffix when
/// `shared_prefix > 0`, else every document whole. One expression over the
/// segment builder above, kept for callers that describe a one-group pack.
[[nodiscard]] std::vector<std::uint32_t> BuildForwardTokenImage(
    const std::vector<std::vector<std::uint32_t>>& sequences,
    const std::vector<std::size_t>& documents, std::size_t shared_prefix,
    std::size_t rows);

/// Greedy in request order: a document joins the open pack while the packed
/// rows stay within `max_rows`, otherwise it opens the next one. Throws
/// std::invalid_argument naming both numbers when a single document exceeds
/// the budget, which means a caller skipped the length policy.
[[nodiscard]] std::vector<RerankPack> PlanRerankPacks(
    const std::vector<std::size_t>& assembled_lengths,
    std::size_t max_rows = kRerankPackMaxRows);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_PACK_PLAN_HPP_
