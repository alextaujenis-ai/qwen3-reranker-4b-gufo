// The funnel: `RerankBatchScheduler` merges the rows of concurrent `Rerank`
// calls into shared device forwards, and holds the device to exactly ONE
// forward in flight. That single property is why >=4 concurrent streams are
// safe to serve, so the assertions here count FORWARDS - a test that only
// checked scores would pass with the funnel deleted.
//
// No device and no adapter here: the scheduler's seam is its `Runner`, so the
// fake is the thing that would be the forward. It counts every call, records
// the rows each call carried, refuses to overlap, and can hold a forward open
// on a gate - which is how a merged batch is made deterministic instead of
// raced for.
//
// Determinism note: a lone caller runs at once (no collect window by design),
// so coalescing is produced by parking a warm-up caller inside a held forward
// while the callers that should merge arrive behind it, then releasing. Every
// wait is on `queued()` or on the device's own tally, never on a sleep.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/batch.hpp"

namespace {

using gufo::qwen3_reranker::RerankBatchScheduler;
using gufo::qwen3_reranker::RerankLogits;
using gufo::qwen3_reranker::RerankRow;
using gufo::qwen3_reranker::RunnerStatus;

/// Non-fatal assertion: every check runs and every failure is reported, so one
/// defect cannot hide the assertions after it. The exit code is the total.
std::size_t g_failures = 0;

void Check(bool condition, const char* what) {
  if (!condition) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

bool HasWord(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

/// Polls `ready` until it holds or the bound expires. Every synchronization in
/// this file goes through here, so a missed wake-up shows up as a named FAIL
/// instead of a hung ctest entry.
template <typename Predicate>
bool WaitFor(const Predicate& ready, int timeout_ms = 2000) {
  for (int waited = 0; waited < timeout_ms; waited += 2) {
    if (ready()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return ready();
}

// ---------------------------------------------------------------------------
// The gate that makes a merged batch deterministic
// ---------------------------------------------------------------------------

/// A one-shot hold. `Wait` blocks the device until `Release`; a disarmed gate
/// lets every forward through, which is the steady state.
class Gate {
public:
  void Arm() {
    const std::lock_guard lock(mutex_);
    held_ = true;
  }

  void Release() {
    {
      const std::lock_guard lock(mutex_);
      held_ = false;
    }
    changed_.notify_all();
  }

  void Wait() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return !held_; });
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool held_{false};
};

// ---------------------------------------------------------------------------
// The fake device: one call in == one device forward
// ---------------------------------------------------------------------------

/// A row's score is derived from its own text, so a score that turns up on a
/// different caller is a scatter defect, never noise.
float ScoreFor(const RerankRow& row) {
  return static_cast<float>(std::atoi(row.text.c_str()));
}

/// The thing `ScoreRows` would be: it counts every forward, records what each
/// one carried, and refuses to overlap. Its own tallies live under a mutex so a
/// funnel that DID let two forwards overlap reports `max_in_flight=2` cleanly
/// instead of racing into undefined behavior.
class FakeDevice {
public:
  bool Run(const std::vector<const RerankRow*>& rows,
           std::vector<RerankLogits>* logits, RunnerStatus* status,
           std::string* error) {
    std::size_t index = 0;
    {
      const std::lock_guard lock(mutex_);
      index = ++forwards_;
      batch_rows_.push_back(rows.size());
      batch_owners_.push_back(OwnerTags(rows));
      const int live = ++in_flight_;
      if (live > max_in_flight_) {
        max_in_flight_ = live;
      }
      if (!rows.empty()) {
        ++non_empty_forwards_;
      }
    }
    // The hold that makes a merged wave deterministic: the device stays busy
    // until the test says so, which is how peers get queued behind a live
    // forward instead of racing to be first.
    gate_.Wait();
    {
      const std::lock_guard lock(mutex_);
      if (throw_on_forward_ == static_cast<int>(index)) {
        --in_flight_;
        throw std::runtime_error("device exploded mid-forward");
      }
      const bool fail = fail_from_forward_ != 0 &&
                        index == static_cast<std::size_t>(fail_from_forward_);
      if (fail) {
        *status = forced_status;
        *error = forced_error;
        --in_flight_;
        return false;
      }
      for (const RerankRow* row : rows) {
        logits->push_back(RerankLogits{-ScoreFor(*row), ScoreFor(*row)});
      }
      if (short_logits_ && !logits->empty()) {
        logits->pop_back();
      }
      --in_flight_;
    }
    return true;
  }

  /// Distinct owning requests in a batch, in first-appearance order. `query` is
  /// the request identity, so this is the coalescing witness.
  static std::vector<std::string> OwnerTags(
      const std::vector<const RerankRow*>& rows) {
    std::vector<std::string> tags;
    for (const RerankRow* row : rows) {
      if (std::find(tags.begin(), tags.end(), row->query) == tags.end()) {
        tags.push_back(row->query);
      }
    }
    return tags;
  }

  Gate& gate() { return gate_; }
  void SetThrowOnForward(int index) { throw_on_forward_ = index; }
  void SetFailFromForward(int index, RunnerStatus status, std::string message) {
    fail_from_forward_ = index;
    forced_status = status;
    forced_error = std::move(message);
  }
  void SetShortLogits(bool value) { short_logits_ = value; }

  std::size_t Forwards() const {
    const std::lock_guard lock(mutex_);
    return forwards_;
  }
  /// Forwards that carried at least one row: the ones a caller was billed for.
  std::size_t NonEmptyForwards() const {
    const std::lock_guard lock(mutex_);
    return non_empty_forwards_;
  }
  std::size_t MaxInFlight() const {
    const std::lock_guard lock(mutex_);
    return static_cast<std::size_t>(max_in_flight_);
  }
  std::vector<std::size_t> BatchRows() const {
    const std::lock_guard lock(mutex_);
    return batch_rows_;
  }
  std::vector<std::vector<std::string>> BatchOwners() const {
    const std::lock_guard lock(mutex_);
    return batch_owners_;
  }

  /// The funnel's device-safety invariant, asserted after every case: no two
  /// forwards were ever in flight at the same instant.
  void CheckOneForwardInFlight(const char* case_name) const {
    Check(MaxInFlight() <= 1, case_name);
  }

  mutable std::mutex mutex_;
  std::size_t forwards_{0};
  std::size_t non_empty_forwards_{0};
  int max_in_flight_{0};
  int in_flight_{0};
  std::vector<std::size_t> batch_rows_;
  std::vector<std::vector<std::string>> batch_owners_;
  Gate gate_;
  int throw_on_forward_{0};
  int fail_from_forward_{0};
  RunnerStatus forced_status{RunnerStatus::kFailed};
  std::string forced_error{"hipErrorLaunchFailure on the fused forward"};
  bool short_logits_{false};
};

// ---------------------------------------------------------------------------
// Callers
// ---------------------------------------------------------------------------

/// One `Run` in flight on its own thread. The result is read through `done`,
/// never through a join: a caller that is stranded (the defect case 3 hunts)
/// must produce a named FAIL, not a hung ctest entry.
struct Call {
  std::vector<RerankRow> rows;
  std::function<bool()> is_cancelled;
  std::atomic<bool> done{false};
  RunnerStatus status{RunnerStatus::kOk};
  std::vector<RerankLogits> logits;
  std::string error;
  std::size_t forwards{0};
};

/// Owns everything a stranded caller may still be pointing at. `Release` frees
/// it only when every call finished; otherwise the test leaks the world on
/// purpose and reports the stranding.
struct World {
  explicit World(std::size_t max_rows) {
    device = new FakeDevice();
    scheduler = new RerankBatchScheduler(
        [max_rows] { return max_rows; },
        [device = device](const std::vector<const RerankRow*>& rows,
                                    std::vector<RerankLogits>* logits,
                                    RunnerStatus* status, std::string* error) {
          return device->Run(rows, logits, status, error);
        });
  }
  ~World() {
    if (!stranded) {
      delete scheduler;
      delete device;
    }
  }

  Call* Submit(std::vector<RerankRow> rows, std::function<bool()> poll = {}) {
    Call* call = new Call();
    call->rows = std::move(rows);
    call->is_cancelled = std::move(poll);
    calls.push_back(call);
    RerankBatchScheduler* scheduler = this->scheduler;
    std::thread([scheduler, call] {
      call->status = scheduler->Run(call->rows, call->is_cancelled, &call->logits,
                                    &call->error, &call->forwards);
      call->done = true;
    }).detach();
    return call;
  }

  /// True when every call reached an outcome. A false return marks the world
  /// stranded so its destructor stops touching memory a live thread owns.
  bool Await(const std::vector<Call*>& group, int timeout_ms = 3000) {
    const bool all = WaitFor(
        [&group] {
          for (const Call* call : group) {
            if (!call->done) {
              return false;
            }
          }
          return true;
        },
        timeout_ms);
    if (!all) {
      stranded = true;
    }
    return all;
  }

  bool AwaitAll(int timeout_ms = 3000) { return Await(calls, timeout_ms); }

  FakeDevice* device{nullptr};
  RerankBatchScheduler* scheduler{nullptr};
  std::vector<Call*> calls;
  bool stranded{false};
};

/// `owner` becomes the row's query so a batch records whose rows it carries;
/// `values` are the per-document scores the fake device will hand back.
std::vector<RerankRow> MakeRows(const std::string& owner,
                                const std::vector<int>& values,
                                std::size_t assembled) {
  std::vector<RerankRow> rows;
  rows.reserve(values.size());
  for (int value : values) {
    RerankRow row;
    row.query = owner;
    row.instruction = "given the query, rank the document";
    row.text = std::to_string(value);
    row.max_length = 64;
    row.assembled_length = assembled;
    rows.push_back(std::move(row));
  }
  return rows;
}

std::vector<float> Probs(const std::vector<RerankLogits>& logits) {
  std::vector<float> out;
  out.reserve(logits.size());
  for (const RerankLogits& logit : logits) {
    out.push_back(1.0F / (1.0F + std::exp(logit.no - logit.yes)));
  }
  return out;
}

/// The scores a caller must get back, in its own input order.
std::vector<float> ExpectedProbs(const std::vector<RerankRow>& rows) {
  std::vector<float> out;
  out.reserve(rows.size());
  for (const RerankRow& row : rows) {
    const float score = ScoreFor(row);
    out.push_back(1.0F / (1.0F + std::exp(-2.0F * score)));
  }
  return out;
}

bool ProbsMatch(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) {
    return false;
  }
  for (std::size_t index = 0; index < want.size(); ++index) {
    if (std::abs(got[index] - want[index]) > 1e-5F) {
      return false;
    }
  }
  return true;
}

/// Rank order of `values`, descending - what the host's sort and top_n see.
std::vector<std::size_t> RankOrder(const std::vector<float>& values) {
  std::vector<std::size_t> order(values.size());
  for (std::size_t index = 0; index < order.size(); ++index) {
    order[index] = index;
  }
  std::sort(order.begin(), order.end(),
            [&values](std::size_t left, std::size_t right) {
              return values[left] > values[right];
            });
  return order;
}

}  // namespace

int main() {
  // ---- Case 6 first: the lone request still works, and costs one forward ----
  // The regression guard for the whole funnel: a quiet server must not pay a
  // collect window, and one request must still be one fused forward.
  {
    World world(1000);
    Call* only = world.Submit(MakeRows("solo", {7, 1, 9, 3}, 8));
    Check(world.AwaitAll(), "a lone request reaches an outcome");
    if (only->done) {
      Check(only->status == RunnerStatus::kOk, "lone request returns kOk");
      Check(only->forwards == 1, "lone request is answered by ONE forward");
      Check(world.device->Forwards() == 1, "the device ran one forward for it");
      Check(ProbsMatch(Probs(only->logits), ExpectedProbs(only->rows)),
            "lone request gets its own scores back, in its own order");
    }
    world.device->CheckOneForwardInFlight("lone request never overlaps");
  }

  // ---- Case 1: concurrent callers coalesce into ONE forward ----
  // The funnel's reason to exist, counted in forwards. A warm-up caller holds
  // the device open on the gate while two callers queue behind it, so the merge
  // is arranged rather than raced for.
  {
    World world(1000);
    world.device->gate().Arm();
    Call* warmup = world.Submit(MakeRows("warmup", {2}, 8));
    Check(WaitFor([&world] { return world.device->Forwards() == 1; }),
          "the warm-up caller got the device");
    Check(WaitFor([&world] { return world.scheduler->queued() == 0; }),
          "the warm-up caller is not queued while it holds the device");

    Call* first = world.Submit(MakeRows("first", {5, 6}, 8));
    Call* second = world.Submit(MakeRows("second", {7, 8, 9}, 8));
    Check(WaitFor([&world] { return world.scheduler->queued() == 2; }),
          "both callers queued behind the live forward");
    world.device->gate().Release();

    Check(world.AwaitAll(), "no caller is stranded by the merge");
    const std::vector<std::vector<std::string>> owners =
        world.device->BatchOwners();
    Check(owners.size() == 2,
          "three callers cost TWO forwards, not three - that is the coalescing");
    if (owners.size() == 2) {
      Check(owners[0].size() == 1 && owners[0][0] == "warmup",
            "the first forward carried the warm-up caller alone");
      Check(owners[1].size() == 2,
            "the second forward carried BOTH callers that queued - one fused "
            "forward for two requests");
    }
    if (first->done && second->done) {
      Check(first->status == RunnerStatus::kOk &&
                second->status == RunnerStatus::kOk,
            "both merged callers return kOk");
      Check(first->forwards == 1 && second->forwards == 1,
            "each merged caller is billed exactly one forward");
      Check(ProbsMatch(Probs(first->logits), ExpectedProbs(first->rows)),
            "the merge never moved first's scores");
      Check(ProbsMatch(Probs(second->logits), ExpectedProbs(second->rows)),
            "the merge never moved second's scores");
    }
    world.device->CheckOneForwardInFlight(
        "a merged wave still never had two forwards in flight");
    (void)warmup;
  }

  // ---- Case 2: budget exhaustion forces a second pack ----
  {
    World world(100);
    Call* wide = world.Submit(MakeRows("wide", {1, 2}, 60));  // 120 > 100
    Check(world.AwaitAll(), "a wider-than-one-batch request completes");
    if (wide->done) {
      Check(wide->status == RunnerStatus::kOk, "a split request still returns kOk");
      Check(wide->forwards == 2,
            "the caller's own forward count reports the split");
      Check(world.device->BatchRows() == std::vector<std::size_t>({1, 1}),
            "the device saw two packs of one row - a document never spans a "
            "forward");
    }
    world.device->CheckOneForwardInFlight("a split request never overlaps");
  }
  {
    // The guard on the other side of the same budget: a single row wider than
    // a whole forward never reaches the device, and the error names both
    // numbers so an operator can see which knob was too small.
    World world(100);
    Call* huge = world.Submit(MakeRows("huge", {4}, 101));
    Check(world.AwaitAll(), "an over-budget row reaches an outcome");
    if (huge->done) {
      Check(huge->status == RunnerStatus::kFailed,
            "a row wider than the forward budget fails the call");
      Check(HasWord(huge->error, "101") && HasWord(huge->error, "100"),
            "the guard names both the row length and the budget");
      Check(world.device->Forwards() == 0,
            "an over-budget row never reaches the device");
    }
  }
  {
    World world(100);
    Call* zero = world.Submit(MakeRows("zero", {4}, 0));
    Check(world.AwaitAll(), "an unpriced row reaches an outcome");
    if (zero->done) {
      Check(zero->status == RunnerStatus::kFailed,
            "a row with no assembled_length fails: the caller skipped the "
            "length policy");
      Check(world.device->Forwards() == 0, "an unpriced row never reaches device");
    }
  }

  // ---- Case 3: a cancelled caller must not strand or corrupt its peers ----
  // The hard correctness case. The cancelled caller is at the head of the queue
  // when the batch is built, so it is the one whose thread builds the batch: it
  // has to hand the device on, not sit on it. A popped caller with no outcome
  // can never satisfy the wait predicate again - that is a leaked request thread
  // per client disconnect, and it is the defect this case was written for.
  {
    World world(1000);
    world.device->gate().Arm();
    world.Submit(MakeRows("warmup", {2}, 8));
    Check(WaitFor([&world] { return world.device->Forwards() == 1; }),
          "cancel case: warm-up holds the device");
    Call* quitter = world.Submit(MakeRows("quitter", {5, 6}, 8), [] { return true; });
    Call* peer = world.Submit(MakeRows("peer", {9, 3, 7}, 8));
    Check(WaitFor([&world] { return world.scheduler->queued() == 2; }),
          "cancel case: both callers queued");
    world.device->gate().Release();

    Check(world.AwaitAll(),
          "NEITHER the cancelled caller nor its peer is stranded");
    if (quitter->done) {
      Check(quitter->status == RunnerStatus::kCancelled,
            "the cancelled call returns kCancelled");
      Check(quitter->logits.empty(), "a cancelled call carries no scores");
      Check(quitter->forwards == 0,
            "a cancelled call is billed no forwards - its rows never reached the "
            "device");
    } else {
      Check(false, "the cancelled caller HUNG: it was popped with no outcome");
    }
    if (peer->done) {
      Check(peer->status == RunnerStatus::kOk,
            "the peer of a cancelled caller still succeeds");
      Check(ProbsMatch(Probs(peer->logits), ExpectedProbs(peer->rows)),
            "the peer's scores are its own, in its own order - the quit did not "
            "shift its offsets");
      Check(peer->forwards == 1, "the peer paid one forward");
    } else {
      Check(false, "the peer HUNG behind a caller that left the queue");
    }
    // The quit must not have cost the device a forward of its own.
    Check(world.device->NonEmptyForwards() == 2,
          "warm-up + peer = two forwards; a cancelled caller sends no rows");
    world.device->CheckOneForwardInFlight("cancel case never overlaps forwards");
  }
  {
    // Cancellation between packs: a caller whose rows are already split leaves
    // before its second pack, and the rows already scored are not served back.
    World world(100);
    std::atomic<bool> cancel_now{false};
    world.device->gate().Arm();  // hold pack 1 open so the cancel lands between
    Call* split = world.Submit(MakeRows("split", {1, 2}, 60),
                               [&cancel_now] { return cancel_now.load(); });
    Check(WaitFor([&world] { return world.device->Forwards() >= 1; }),
          "inter-pack case: the first pack went to the device");
    cancel_now = true;
    world.device->gate().Release();
    Check(world.AwaitAll(), "inter-pack case reaches an outcome");
    if (split->done) {
      Check(split->status == RunnerStatus::kCancelled,
            "a cancel that lands between packs stops the second pack");
      Check(split->logits.empty(),
            "scores are cleared, not left half-filled, when a split request "
            "cancels mid-way");
    }
    world.device->CheckOneForwardInFlight("inter-pack case never overlaps");
  }

  // ---- Case 4: a throwing poll fails its own call, never the process ----
  // Reaching this line at all is part of the assertion: an escaping exception
  // from the batch-build thread would take the process with it.
  {
    World world(1000);
    world.device->gate().Arm();
    world.Submit(MakeRows("warmup", {2}, 8));
    Check(WaitFor([&world] { return world.device->Forwards() == 1; }),
          "throwing-poll case: warm-up holds the device");
    Call* broken = world.Submit(
        MakeRows("broken", {5, 6}, 8), []() -> bool {
          // A body that only throws deduces `void`, which `std::function<bool()>`
          // refuses; the trailing return type is what makes this a poll.
          throw std::runtime_error("poll could not read the cancellation token");
        });
    Call* peer = world.Submit(MakeRows("peer", {8, 1}, 8));
    Check(WaitFor([&world] { return world.scheduler->queued() == 2; }),
          "throwing-poll case: both callers queued");
    world.device->gate().Release();

    Check(world.AwaitAll(), "throwing poll: neither caller is stranded");
    if (broken->done) {
      Check(broken->status == RunnerStatus::kFailed,
            "a throwing poll fails its OWN call with kFailed, not kCancelled - "
            "a broken poll is a defect, not a client cancel");
      Check(HasWord(broken->error, "rerank cancellation poll threw"),
            "the message names the defect");
      Check(HasWord(broken->error, "cancellation token"),
            "and carries the exception's own text");
    }
    if (peer->done) {
      Check(peer->status == RunnerStatus::kOk,
            "a peer is scored normally despite another caller's broken poll");
      Check(ProbsMatch(Probs(peer->logits), ExpectedProbs(peer->rows)),
            "the peer's scores are correct");
    }
    Check(world.device->Forwards() >= 2,
            "the process is alive and the device kept serving after the throw");
    world.device->CheckOneForwardInFlight("throwing poll never overlaps");
  }

  // ---- Case 5: a lost device reaches every caller in the failed batch ----
  {
    World world(1000);
    world.device->gate().Arm();
    world.device->SetFailFromForward(2, RunnerStatus::kDeviceLost,
                                     "HSA_STATUS_ERROR_MEMORY_FAULT on row 4 of "
                                     "a 7 row forward");
    world.Submit(MakeRows("warmup", {2}, 8));
    Check(WaitFor([&world] { return world.device->Forwards() == 1; }),
          "device-lost case: warm-up holds the device");
    Call* first = world.Submit(MakeRows("first", {5, 6}, 8));
    Call* second = world.Submit(MakeRows("second", {7, 8}, 8));
    Check(WaitFor([&world] { return world.scheduler->queued() == 2; }),
          "device-lost case: both callers queued for the doomed batch");
    world.device->gate().Release();

    Check(world.AwaitAll(), "device-lost case: both callers got an outcome");
    if (first->done && second->done) {
      Check(first->status == RunnerStatus::kDeviceLost &&
                second->status == RunnerStatus::kDeviceLost,
            "the lost device propagates to EVERY caller whose rows were in the "
            "failed forward, not just the one that built it");
      Check(first->error == second->error,
            "both callers carry the same device error");
      Check(HasWord(first->error, "4") && HasWord(first->error, "7"),
            "the error names both counts - the row and the forward");
      Check(first->logits.empty() && second->logits.empty(),
            "a failed batch serves no scores");
    }
    world.device->CheckOneForwardInFlight("device-lost case never overlaps");
  }
  {
    // A runner that returns `true` but short: the runtime check is the only
    // thing between this and a read past the end of `logits`.
    World world(1000);
    world.device->SetShortLogits(true);
    Call* shorty = world.Submit(MakeRows("short", {1, 2, 3}, 8));
    Check(world.AwaitAll(), "short-logit case reaches an outcome");
    if (shorty->done) {
      Check(shorty->status == RunnerStatus::kFailed,
            "a runner that returns fewer logits than rows FAILS - it must not "
            "report kOk");
      Check(HasWord(shorty->error, "2") && HasWord(shorty->error, "3"),
            "the short-logit error names both counts");
      Check(shorty->logits.empty(), "no partial scores on a short batch");
    }
  }

  // ---- Case 7: rank order identical under 4 and 8 concurrent streams ----
  // The acceptance property that failed before this funnel existed: at >=4
  // concurrent requests the served ranking drifted (top_k ~0.62) because
  // concurrent forwards corrupted each other. Every caller here holds documents
  // with distinct scores, so a single mis-scattered logit changes the order, and
  // the order must be the same one the same request produces alone.
  for (const std::size_t width : {std::size_t{4}, std::size_t{8}}) {
    const std::vector<int> values{3, 17, 5, 11, 2, 13, 8};
    const std::vector<float> reference = ExpectedProbs(MakeRows("ref", values, 8));
    const std::vector<std::size_t> wanted_order = RankOrder(reference);
    for (int round = 0; round < 3; ++round) {
      World world(1000);
      // The sacrificial leader holds the device while the whole wave arrives, so
      // the wave is genuinely concurrent at the queue instead of a race.
      world.device->gate().Arm();
      world.Submit(MakeRows("leader", {1}, 8));
      Check(WaitFor([&world] { return world.device->Forwards() == 1; }),
            "rank case: the leader took the device");
      std::vector<Call*> wave;
      wave.reserve(width);
      for (std::size_t stream = 0; stream < width; ++stream) {
        wave.push_back(world.Submit(
            MakeRows("stream-" + std::to_string(stream), values, 8)));
      }
      Check(WaitFor([&world, width] { return world.scheduler->queued() == width; }),
            "rank case: the whole wave queued behind the live forward");
      world.device->gate().Release();
      const std::string label =
          "rank order identical at " + std::to_string(width) + " concurrent";
      Check(world.AwaitAll(5000), (label + ": every stream completed").c_str());
      for (Call* call : wave) {
        if (!call->done) {
          Check(false, (label + ": a stream hung").c_str());
          continue;
        }
        Check(call->status == RunnerStatus::kOk,
              (label + ": every stream returns kOk").c_str());
        const std::vector<float> probs = Probs(call->logits);
        Check(probs.size() == values.size(),
              (label + ": one score per document").c_str());
        Check(RankOrder(probs) == wanted_order,
              (label + ": the ranking matches the solo ranking").c_str());
        Check(ProbsMatch(probs, reference),
              (label + ": the scores are the solo scores, not a drift").c_str());
      }
      Check(world.device->MaxInFlight() <= 1,
            (label + ": never two forwards in flight").c_str());
      // And the fusion must be visible in the batch itself: one forward carrying
      // every stream's rows. A funnel that serialized instead of merged would
      // still rank correctly and still be a throughput failure.
      std::size_t widest = 0;
      for (const std::vector<std::string>& tags : world.device->BatchOwners()) {
        widest = std::max(widest, tags.size());
      }
      Check(widest == width,
            (label + ": ONE forward carried all " + std::to_string(width) +
                 " requests").c_str());
    }
  }

  // ---- The row budget is asked for each batch, not remembered at construction
  //
  // The serving path hands the funnel the scorer's live `pack_max_rows()`. A
  // plain number captured in the constructor served whatever the ceiling was at
  // startup, so a caller that widened the pack saw the old one - which is the
  // defect that made six adapter assertions fail at once.
  {
    auto ceiling = std::make_shared<std::size_t>(100);
    FakeDevice* device = new FakeDevice();
    RerankBatchScheduler* scheduler = new RerankBatchScheduler(
        [ceiling] { return *ceiling; },
        [device](const std::vector<const RerankRow*>& rows,
                 std::vector<RerankLogits>* logits, RunnerStatus* status,
                 std::string* error) {
          return device->Run(rows, logits, status, error);
        });
    // 4 rows of 30 tokens: one forward above a 120-row ceiling, two under 100.
    const std::vector<RerankRow> wide = MakeRows("budget", {1, 2, 3, 4}, 30);
    std::vector<RerankLogits> logits;
    std::string error;
    std::size_t forwards = 0;
    Check(scheduler->Run(wide, {}, &logits, &error, &forwards) ==
              RunnerStatus::kOk,
          "budget: the call scores under a 100-row ceiling");
    Check(forwards == 2,
          "budget: a 120-row call splits into two forwards at 100");
    Check(scheduler->max_rows() == 100, "budget: max_rows reports the ceiling");

    *ceiling = 1000;
    logits.clear();
    forwards = 0;
    Check(scheduler->Run(wide, {}, &logits, &error, &forwards) ==
              RunnerStatus::kOk,
          "budget: the same call scores after the ceiling widens");
    Check(forwards == 1,
          "budget: the next batch uses the widened ceiling, not the old one");
    Check(scheduler->max_rows() == 1000, "budget: max_rows follows the ceiling");
    delete scheduler;
    delete device;
  }

  if (g_failures > 0) {
    std::cerr << "batch_test: FAIL (" << g_failures << " assertion(s))\n";
    return 1;
  }
  std::cout << "batch_test: PASS\n";
  return 0;
}
