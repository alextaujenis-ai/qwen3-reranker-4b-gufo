#ifndef GUFO_QWEN3_RERANKER_ADAPTER_HPP_
#define GUFO_QWEN3_RERANKER_ADAPTER_HPP_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gufo/ext/rerank.hpp>

namespace gufo::qwen3_reranker {

// Longest assembled per-document sequence: frame + instruction + query +
// document + generation tail. It lives with the model, not with a transport.
// 16384 = 128 x 128 admits a nominal 8192-token document with 2x tokenizer
// expansion headroom - a character-counted corpus tokenizes past its nominal
// length, proved live at cert-20261230-gufo - and is a `kRerankPackShapeStep`
// rung so full packs quantize. The batched-scalar attention route hard-caps
// a packed score row at 16128 keys (`kBatchedAttentionLdsScoreLimit`) and
// refuses above it; the live wmma route serves the full ceiling.
inline constexpr std::size_t kMaxRerankSequenceTokens = 16384;

// ---------------------------------------------------------------------------
// Length policy
//
// How many tokens of a document body survive the sequence cap. The kept run is
// the body's LEADING tokens: the frame tail - the position the scoring head
// reads - is appended after the body, so truncation shortens the document
// without moving the answer.
// ---------------------------------------------------------------------------

struct SequenceFit {
  std::size_t requested{0};  // frame + body as the caller supplied it
  std::size_t kept{0};       // frame + the body tokens that survive the cap

  [[nodiscard]] bool truncated() const noexcept { return kept < requested; }
  [[nodiscard]] std::size_t dropped() const noexcept { return requested - kept; }
};

[[nodiscard]] inline constexpr std::size_t KeptBodyTokens(
    std::size_t body_tokens, std::size_t frame_tokens,
    std::size_t max_length) noexcept {
  const std::size_t room =
      max_length > frame_tokens ? max_length - frame_tokens : 0;
  return body_tokens < room ? body_tokens : room;
}

[[nodiscard]] inline constexpr SequenceFit FitSequence(
    std::size_t body_tokens, std::size_t frame_tokens,
    std::size_t max_length) noexcept {
  return SequenceFit{.requested = frame_tokens + body_tokens,
                     .kept = frame_tokens + KeptBodyTokens(body_tokens,
                                                           frame_tokens,
                                                           max_length)};
}

// ---------------------------------------------------------------------------
// Internal scoring vocabulary
//
// These types are extension-internal. Upstream `gufo::ext` defines the ABI the
// host calls (RerankRunner, RerankInput, RerankScores); the row-level view
// below is how this model packs work onto the device, and no upstream header
// sees it.
// ---------------------------------------------------------------------------

// One scored document's raw evidence: the two named vocabulary rows at the
// document's answer position. Probability math does NOT happen here - see the
// score-semantics note on Qwen3RerankRunner::Rerank.
struct RerankLogits {
  float no{0.0F};   // row 2152
  float yes{0.0F};  // row 9693
};

// One document as the runner received it, together with the framing context it
// arrived under, so rows from different requests score exactly as they would
// inside their own request.
struct RerankRow {
  std::string query;
  std::string instruction;
  std::string text;
  // The effective per-sequence cap for this row.
  std::size_t max_length{kMaxRerankSequenceTokens};
  // Tokens this row occupies in a fused forward, after the length policy. The
  // batch scheduler budgets a forward on it, so the adapter sets it once the
  // cap has been applied and nothing downstream recomputes it.
  std::size_t assembled_length{0};
};

// Why a device batch did not produce logits. `kInvalidInput` is decided by the
// adapter before any row reaches a scorer, so a scorer never returns it.
enum class RunnerStatus { kOk, kCancelled, kDeviceLost, kFailed };

// The device-facing service an adapter drives. One implementation: the HIP
// runner. `ScoreRows` scores exactly the rows it is handed, in input order, in
// ONE device forward - the caller owns pack planning and guarantees the rows
// fit `pack_max_rows()`, so the row budget keeps exactly one home.
class RowScorer {
public:
  virtual ~RowScorer() = default;


  [[nodiscard]] virtual std::vector<RerankLogits> ScoreRows(
      const std::vector<const RerankRow*>& rows, RunnerStatus* status,
      std::string* error) = 0;

  // Assembled token count per row before the cap: frame + full body. The
  // adapter prices packs against `pack_max_rows` and detects over-length input
  // from this.
  [[nodiscard]] virtual std::vector<std::size_t> AssembledLengths(
      const std::vector<const RerankRow*>& rows) const = 0;

  // Rows one fused forward holds: the `--max-batch-tokens` budget, clamped to
  // the scratch set the device allocated. A packed forward carries one row per
  // token, so this is the token budget and the only budget dimension: the
  // adapter prices packs against it and the batch scheduler groups callers by
  // it. Read it here rather than re-reading the option.
  [[nodiscard]] virtual std::size_t pack_max_rows() const noexcept = 0;

  // Fixed prompt-frame length in tokens: the instruction-, query- and
  // document-independent part of an assembled sequence.
  [[nodiscard]] virtual std::size_t frame_tokens() const = 0;

  // Advisory out-of-band poll: true once the device is known gone.
  [[nodiscard]] virtual bool device_lost() const noexcept = 0;
};

// Builds the HIP scorer, or reports the exact missing tensor or file. Returns
// nullptr on failure with `error` filled; there is no degraded path.
[[nodiscard]] std::unique_ptr<RowScorer> MakeQwen3RerankerScorer(
    const std::filesystem::path& model_root,
    const gufo::ext::ParsedOptions& provider_options, std::string* error);

// ---------------------------------------------------------------------------
// The upstream ABI implementation
// ---------------------------------------------------------------------------

// Bridges the shipped `gufo::ext::RerankRunner` ABI to this model's row-based
// device runner: unpacks multimodal input parts into the text pairs the model
// frames, prices and splits the request into device packs, and converts raw
// yes/no logits into the finished scores the HTTP layer serves.
class RerankBatchScheduler;

class Qwen3RerankRunner : public gufo::ext::RerankRunner {
public:
  // `default_instruction` is the serve-time `--instruction` value: it fills the
  // <Instruct> slot of every request that carries none, and stays empty when the
  // operator configured none so the frame falls back to the checkpoint's own
  // template default. A request that states an instruction always wins.
  Qwen3RerankRunner(std::unique_ptr<RowScorer> scorer, std::string model_id,
                    std::size_t max_length,
                    std::string default_instruction = std::string());

  // Score every document against the query.
  //
  // Score semantics: upstream applies NO normalization between the runner and
  // the wire. `rerank_service.cpp`'s ScoresProblem checks only that each score
  // is finite, and `rerank_api.cpp:462-463` emits
  // `FloatText(scores.scores[index])` verbatim as `relevance_score`. So the
  // runner must hand over a finished, comparable number, and this is where the
  // probability is computed: P(yes) = sigmoid(yes_logit - no_logit) over the
  // two named rows. That is the two-way softmax the Qwen3-Reranker head is
  // trained against, restricted to the yes/no label pair - it lands in [0,1],
  // is always finite, and is rank-identical to the full pair softmax, so the
  // host's sort and `top_n` are unaffected by the choice.
  [[nodiscard]] gufo::ext::RerankStatus Rerank(
      const gufo::ext::RerankInput& query,
      std::span<const gufo::ext::RerankInput> documents,
      const std::function<bool()>& is_cancelled, gufo::ext::RerankScores* out,
      std::string* error = nullptr,
      const gufo::ext::RerankRequestOptions& request = {}) override;

  [[nodiscard]] bool device_lost() const noexcept override;

  [[nodiscard]] std::string ModelId() const override;

  // Defined where `RerankBatchScheduler` is complete (adapter.cpp includes
  // batch.hpp). Declaring it here is what lets a translation unit that only
  // sees this header construct and destroy the runner while the scheduler
  // member stays a forward declaration - including batch.hpp here would put an
  // include cycle ahead of `RerankRow`, which batch.hpp budgets on.
  ~Qwen3RerankRunner() override;

private:
  std::unique_ptr<RowScorer> scorer_;
  std::string model_id_;
  std::size_t max_length_{kMaxRerankSequenceTokens};
  // The serve-time instruction fallback, read once from the provider options.
  std::string default_instruction_;
  // Coalesces the rows of concurrent Rerank calls into shared forwards, so one
  // forward is in flight at any instant. Owned here because the funnel's budget
  // is this model's `pack_max_rows()` and its runner is this model's scorer.
  std::unique_ptr<RerankBatchScheduler> scheduler_;
};

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_ADAPTER_HPP_
