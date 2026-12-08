#ifndef GUFO_QWEN3_RERANKER_BATCH_HPP_
#define GUFO_QWEN3_RERANKER_BATCH_HPP_

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "src/adapter.hpp"

namespace gufo::qwen3_reranker {

/// Funnels the rows of CONCURRENT `Rerank` calls into shared device forwards.
///
/// This is the property the device needs: exactly one forward is in flight at
/// any instant. Upstream calls `RerankRunner::Rerank` concurrently on the
/// server's request threads and requires the runner to serialize the device
/// itself, and serialization by whole-request lock hands the device to one
/// request at a time - a 3-document request blocks 300 waiting single-document
/// rows behind its own packs. Coalescing instead merges the waiting rows into
/// the forward that is already being paid for: same one-forward-in-flight
/// guarantee, and a wave of concurrent streams costs fewer forwards, not more.
///
/// Callers queue in arrival order. When no forward is running, the caller at
/// the front runs one batch on its own thread for itself and the callers behind
/// it, then hands the device on. A lone caller runs at once: there is no collect
/// window and no timer, because one in-flight request is the single-stream case
/// and any wait added to it is a throughput regression paid by every quiet
/// minute of the server.
///
/// A batch takes whole callers, oldest first, while their rows fit `max_rows`.
/// The first caller that does not fit ends the batch, so no caller passes
/// another. Only a caller wider than one batch is split, and only at a row
/// boundary at the start of a batch; it then rejoins the queue behind the
/// callers that arrived during that batch, so they wait for at most one of its
/// batches.
///
/// Rows of different requests are indistinguishable to the device - each row
/// carries its own query, instruction and cap, and per-document isolation comes
/// from the pack's row keys - so ownership lives entirely on this side of the
/// call: the batch records which row range belongs to which caller and scatters
/// the logits into that caller's own destination, in its own order. Nothing
/// about the owning request crosses to the device, which is why this needs no
/// kernel, no pack-planner and no row-tag change.
class RerankBatchScheduler {
public:
  /// Scores one batch: one logit pair per row, in `rows` order, or returns
  /// false with `*status` saying whether the device is gone (kDeviceLost) or
  /// the batch merely failed. Calls never overlap - this is the funnel. A thrown
  /// exception fails the batch like a false return, with the exception's
  /// message. The batch holds pointers into the queued callers' own row vectors
  /// instead of copies: on a merged wave a copied batch memcpy'd every
  /// document's query, instruction and text once more per forward, and the
  /// callers cannot go away - each is blocked inside `Run` until it has an
  /// outcome.
  using Runner = std::function<bool(const std::vector<const RerankRow*>& rows,
                                    std::vector<RerankLogits>* logits,
                                    RunnerStatus* status, std::string* error)>;

  /// The packed-row ceiling of one forward, asked for rather than handed over.
  /// The serving path returns the scorer's live `pack_max_rows()`: a number
  /// cached at construction served a budget that had already moved, which is
  /// what made a test widen the pack and see the old one. Read once per batch
  /// (and once per `Run` for its row check), never per row, so one batch can
  /// never disagree with itself about the shape it is building.
  using Budget = std::function<std::size_t()>;

  /// `budget` must be callable and must not block; it is called with the
  /// scheduler mutex held. `runner` scores one batch. See `Budget`.
  RerankBatchScheduler(Budget budget, Runner runner);

  RerankBatchScheduler(const RerankBatchScheduler&) = delete;
  RerankBatchScheduler& operator=(const RerankBatchScheduler&) = delete;
  RerankBatchScheduler(RerankBatchScheduler&&) = delete;
  RerankBatchScheduler& operator=(RerankBatchScheduler&&) = delete;

  /// Blocks until every row is scored and returns the pairs in input order. A
  /// row whose `assembled_length` is zero or above `max_rows` fails the call
  /// without reaching the device: the caller skipped the length policy.
  /// `is_cancelled` is polled before each batch that would take this call's
  /// rows. The poll runs on the thread that builds the batch, which may belong
  /// to another call, with the scheduler's lock held, so it must not block. It
  /// is not expected to throw either, and one that does fails its OWN call with
  /// kFailed and the exception's message; the batch is built from the remaining
  /// callers and every other caller is scored normally. A cancelled call returns
  /// kCancelled and sends no further rows to the runner. A failed batch returns
  /// its status, with the runner's error, to every call with rows in it.
  /// `forwards`, when given, reports the successful runner calls that carried a
  /// slice of this call: one for a request answered inside one merged batch,
  /// more when its rows spanned batches. It is what coalescing is counted by.
  [[nodiscard]] RunnerStatus Run(const std::vector<RerankRow>& rows,
                                 const std::function<bool()>& is_cancelled,
                                 std::vector<RerankLogits>* logits,
                                 std::string* error,
                                 std::size_t* forwards = nullptr);

  /// Calls waiting for their next batch. Tests use it to wait for callers to
  /// queue; it is not a queue bound.
  [[nodiscard]] std::size_t queued() const;

  /// The packed-row ceiling one forward takes right now, straight from the
  /// budget this scheduler was built with.
  [[nodiscard]] std::size_t max_rows() const { return budget_(); }

private:
  struct Caller;
  struct Slice;
  struct Unwind;

  /// Queues `caller` and serves the device while it is at the front, until it
  /// has an outcome.
  RunnerStatus Wait(Caller& caller, std::string* error);
  /// Runs the next batch. Called with `lock` held and no forward running.
  void RunNextBatch(std::unique_lock<std::mutex>& lock);

  const Budget budget_;
  const Runner runner_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Caller*> queue_;
  bool running_{false};
};

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_BATCH_HPP_
