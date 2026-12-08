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
inline constexpr std::size_t kRerankPackMaxRows = 8192;

/// Rows one forward resolves its GEMM plans against. Every projection launch
/// passes the pack's row count as hipBLASLt's batch dimension, and the plan
/// cache is keyed by `(batch, M, K)`, so a pack of 1611 rows and a pack of 1612
/// rows are two different shapes - each one pays a full Tensile algorithm
/// resolution and installs a plan that never gets used again. A fused funnel
/// mints a fresh total nearly every batch, so an unquantized pack both stalls on
/// resolution and grows the plan set without bound. Rounding the row count up a
/// fixed ladder makes the shapes repeat: at most `kRerankPackMaxRows / 128` = 64
/// per projection site, resolved once each over the server's life.
///
/// The padding rows are real rows and cost real FLOPs, so the step is a
/// throughput decision, not a free one: it wastes at most 127 rows, about 1.5%
/// of a full 8192-row pack and 6% of a 2000-row one. A coarser ladder (powers of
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
  /// Per document in `documents`: its last row, where the yes/no head reads.
  std::vector<std::size_t> answer_row;
  /// Longest document in the pack, the attention score window to size for.
  std::size_t max_window{0};

  [[nodiscard]] std::size_t rows() const { return row_key_begin.size(); }
};

/// Greedy in request order: a document joins the open pack while the packed
/// rows stay within `max_rows`, otherwise it opens the next one. Throws
/// std::invalid_argument naming both numbers when a single document exceeds
/// the budget, which means a caller skipped the length policy.
[[nodiscard]] std::vector<RerankPack> PlanRerankPacks(
    const std::vector<std::size_t>& assembled_lengths,
    std::size_t max_rows = kRerankPackMaxRows);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_PACK_PLAN_HPP_
