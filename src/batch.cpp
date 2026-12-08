#include "src/batch.hpp"

#include <exception>
#include <optional>
#include <utility>

namespace gufo::qwen3_reranker {
namespace {

/// Runs `work`, and turns an exception into a false return with its message.
template <typename Work>
bool Guarded(const Work& work, RunnerStatus* status, std::string* error) {
  try {
    return work();
  } catch (const std::exception& failure) {
    *status = RunnerStatus::kFailed;
    *error = failure.what();
  } catch (...) {
    *status = RunnerStatus::kFailed;
    *error = "rerank batch failed with an unknown exception";
  }
  return false;
}

/// Records `text` when the caller asked for a message. The host ABI lets a
/// `Rerank` call pass no error sink at all, so nothing here may assume one.
void Note(std::string* error, std::string text) {
  if (error != nullptr) {
    *error = std::move(text);
  }
}

}  // namespace

/// One `Run` call. It lives on the caller's stack and is touched only under the
/// scheduler mutex until `outcome` is set.
struct RerankBatchScheduler::Caller {
  const std::vector<RerankRow>& rows;
  const std::function<bool()>& is_cancelled;
  std::vector<RerankLogits>& logits;
  /// First row not yet taken into a batch.
  std::size_t next{0};
  /// Packed rows still owed by this caller, summed from `assembled_length`.
  std::size_t remaining_rows{0};
  /// Successful runner calls that have carried a slice of this caller: the
  /// device forwards that answered the request, counted where the batching is
  /// actually visible.
  std::size_t forwards{0};
  std::optional<RunnerStatus> outcome;
  std::string error;
};

/// The rows `[first, last)` of one caller within a batch: the owner tag, and
/// the only place request identity exists.
struct RerankBatchScheduler::Slice {
  Caller* caller;
  std::size_t first;
  std::size_t last;
};

/// Held by `RunNextBatch`. If it exits by exception, it fails every caller it
/// popped that has no outcome, frees the device and wakes the waiters, so an
/// allocation failure cannot wedge the scheduler.
struct RerankBatchScheduler::Unwind {
  ~Unwind() {
    if (std::uncaught_exceptions() == exceptions) {
      return;
    }
    if (!lock.owns_lock()) {
      lock.lock();
    }
    const auto fail = [&](Caller* caller) {
      if (caller == nullptr || caller->outcome.has_value()) {
        return;
      }
      caller->outcome = RunnerStatus::kFailed;
      std::erase(scheduler.queue_, caller);
      try {
        caller->error = "rerank batch failed";
      } catch (...) {  // The caller still fails, with no message.
      }
    };
    if (slices != nullptr) {
      for (const Slice& slice : *slices) {
        fail(slice.caller);
      }
    }
    fail(popped);
    scheduler.running_ = false;
    scheduler.changed_.notify_all();
  }

  RerankBatchScheduler& scheduler;
  std::unique_lock<std::mutex>& lock;
  const std::vector<Slice>* slices{nullptr};
  /// The caller taken off the queue that is not yet in `slices`.
  Caller* popped{nullptr};
  const int exceptions{std::uncaught_exceptions()};
};

RerankBatchScheduler::RerankBatchScheduler(Budget budget, Runner runner)
    : budget_(std::move(budget)), runner_(std::move(runner)) {}

RunnerStatus RerankBatchScheduler::Run(const std::vector<RerankRow>& rows,
                                       const std::function<bool()>& is_cancelled,
                                       std::vector<RerankLogits>* logits,
                                       std::string* error,
                                       std::size_t* forwards) {
  logits->clear();
  if (forwards != nullptr) {
    *forwards = 0;
  }
  if (rows.empty()) {
    return RunnerStatus::kOk;
  }
  // Read once: the row check below and the batches this call joins must be
  // priced against the same ceiling, or a budget that moves mid-call turns a
  // fitting row into a refusal.
  const std::size_t max_rows = budget_();
  std::size_t packed = 0;
  for (const RerankRow& row : rows) {
    if (row.assembled_length == 0 || row.assembled_length > max_rows) {
      Note(error, "a rerank row of " + std::to_string(row.assembled_length) +
                      " tokens does not fit the " + std::to_string(max_rows) +
                      "-token forward budget");
      return RunnerStatus::kFailed;
    }
    packed += row.assembled_length;
  }
  logits->resize(rows.size());
  Caller caller{.rows = rows,
                .is_cancelled = is_cancelled,
                .logits = *logits,
                .remaining_rows = packed,
                .outcome = {},
                .error = {}};
  const RunnerStatus outcome = Wait(caller, error);
  if (outcome != RunnerStatus::kOk) {
    logits->clear();
  }
  if (forwards != nullptr) {
    *forwards = caller.forwards;
  }
  return outcome;
}

RunnerStatus RerankBatchScheduler::Wait(Caller& caller, std::string* error) {
  std::unique_lock lock(mutex_);
  queue_.push_back(&caller);
  // RunNextBatch reports a broken cancellation poll as a failure on this caller,
  // and a message that cannot be stored must not turn into a second failure.
  const auto note_failure = [&](const char* text) {
    if (caller.outcome != RunnerStatus::kFailed) {
      return;
    }
    try {
      caller.error = text;
    } catch (...) {  // The call still fails, with no message.
    }
  };
  while (true) {
    changed_.wait(lock, [&] {
      return caller.outcome.has_value() ||
             (!running_ && !queue_.empty() && queue_.front() == &caller);
    });
    if (caller.outcome.has_value()) {
      break;
    }
    try {
      RunNextBatch(lock);
    } catch (const std::exception& failure) {
      note_failure(failure.what());
    } catch (...) {
      note_failure("rerank batch failed with an unknown exception");
    }
  }
  if (*caller.outcome != RunnerStatus::kOk) {
    Note(error, std::move(caller.error));
  }
  return *caller.outcome;
}

std::size_t RerankBatchScheduler::queued() const {
  const std::lock_guard lock(mutex_);
  return queue_.size();
}

void RerankBatchScheduler::RunNextBatch(std::unique_lock<std::mutex>& lock) {
  // Set before the lock is released, and cleared only by this thread (or by
  // `Unwind`), so the wait predicate above admits exactly one batch at a time:
  // the one forward in flight the device requires.
  running_ = true;
  // The ceiling is read once for the whole batch: every row this pass takes is
  // priced against the same number, and the next batch asks again.
  const std::size_t max_rows = budget_();
  // The head is the calling thread's own caller.
  const Caller* const own = queue_.front();
  std::vector<Slice> slices;
  Unwind unwind{.scheduler = *this, .lock = lock, .slices = &slices};
  std::vector<const RerankRow*> batch;
  std::size_t rows = 0;
  // A poll belongs to its own call but runs here, on another call's thread,
  // with the lock held. One that throws is a defect in that caller: it fails
  // that call alone, with the exception's message, and the batch is built from
  // the callers behind it.
  const auto cancelled = [](Caller* caller) {
    if (!caller->is_cancelled) {
      return false;
    }
    try {
      if (!caller->is_cancelled()) {
        return false;
      }
      // The caller is off the queue from here, so its outcome must be set in
      // the same breath: a popped caller with no outcome can never satisfy the
      // wait predicate again, and its thread would hang with its rows held.
      caller->outcome = RunnerStatus::kCancelled;
      return true;
    } catch (const std::exception& failure) {
      caller->outcome = RunnerStatus::kFailed;
      try {
        caller->error =
            std::string("rerank cancellation poll threw: ") + failure.what();
      } catch (...) {  // The call still fails, with no message.
      }
      return true;
    } catch (...) {
      caller->outcome = RunnerStatus::kFailed;
      try {
        caller->error = "rerank cancellation poll threw an unknown exception";
      } catch (...) {
      }
      return true;
    }
  };
  while (!queue_.empty()) {
    Caller& caller = *queue_.front();
    std::size_t last = caller.next;
    if (caller.remaining_rows <= max_rows - rows) {
      last = caller.rows.size();
    } else if (rows == 0) {
      // Only the head of a fresh batch is split, and only between rows: a
      // document never spans two forwards.
      std::size_t taken = 0;
      while (last < caller.rows.size() &&
             taken + caller.rows[last].assembled_length <= max_rows) {
        taken += caller.rows[last++].assembled_length;
      }
    } else {
      break;
    }
    queue_.pop_front();
    unwind.popped = &caller;
    if (cancelled(&caller)) {
      if (&caller == own) {
        // Leave the batch to the next caller's thread, not this one. Nothing
        // else has been popped yet, so no other caller loses its rows.
        running_ = false;
        changed_.notify_all();
        return;
      }
      continue;
    }
    slices.push_back({&caller, caller.next, last});
    for (std::size_t index = caller.next; index < last; ++index) {
      batch.push_back(&caller.rows[index]);
      rows += caller.rows[index].assembled_length;
      caller.remaining_rows -= caller.rows[index].assembled_length;
    }
    caller.next = last;
    if (last < caller.rows.size()) {
      break;
    }
  }

  // Wakes the callers this pass cancelled or failed above, so a cancelled call
  // returns now rather than at the end of a forward it is no longer part of.
  changed_.notify_all();

  lock.unlock();
  std::vector<RerankLogits> logits;
  RunnerStatus status = RunnerStatus::kFailed;
  std::string error;
  bool ok =
      Guarded([&] { return runner_(batch, &logits, &status, &error); }, &status,
              &error);
  lock.lock();

  // A runner that returns `true` owes one logit pair per row. Nothing else here
  // can tell a complete answer from a short one, and a short one reads past the
  // end of `logits` below, so this is a runtime check: an `assert` compiles out
  // of every build this project produces.
  if (ok && logits.size() != batch.size()) {
    const std::size_t returned = logits.size();
    ok = false;
    logits.clear();
    status = RunnerStatus::kFailed;
    error = "rerank runner returned " + std::to_string(returned) +
            " logits for " + std::to_string(batch.size()) + " rows";
  }
  std::size_t offset = 0;
  for (const Slice& slice : slices) {
    Caller& caller = *slice.caller;
    if (!ok) {
      caller.error = error;
      caller.outcome = status;
      continue;
    }
    ++caller.forwards;
    // Each caller reads its own rows back in its own order; the merge never
    // reaches a response.
    for (std::size_t index = slice.first; index < slice.last; ++index) {
      caller.logits[index] = logits[offset++];
    }
    if (caller.next == caller.rows.size()) {
      caller.outcome = RunnerStatus::kOk;
    } else {
      queue_.push_back(&caller);
    }
  }
  running_ = false;
  changed_.notify_all();
}

}  // namespace gufo::qwen3_reranker
