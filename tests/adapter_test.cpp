// The upstream-ABI boundary: Qwen3RerankRunner turns a shipped
// gufo::ext::RerankInput/RerankScores call into row work on a RowScorer and
// back again. No device here -- the scorer is a fake, so every branch of the
// adapter (multimodal refusal, empty input, the length policy, pack planning,
// cancellation between packs, score conversion, status mapping) runs on any
// host. The fake records what the adapter asked for, because who owns pack
// pricing is half of what this file pins.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gufo/ext/rerank.hpp"
#include "src/adapter.hpp"

namespace ext = gufo::ext;
using gufo::qwen3_reranker::FitSequence;
using gufo::qwen3_reranker::Qwen3RerankRunner;
using gufo::qwen3_reranker::RerankLogits;
using gufo::qwen3_reranker::RerankRow;
using gufo::qwen3_reranker::RowScorer;
using gufo::qwen3_reranker::RunnerStatus;

namespace {

/// Non-fatal assertion. Every check runs and every failure is reported, so a
/// single defect cannot hide the assertions that follow it. The process exit code
/// is the total, computed in main.
std::size_t g_failures = 0;

void Check(bool condition, const char* what) {
  if (!condition) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

bool HasWord(const std::string& text, const char* word) {
  return text.find(word) != std::string::npos;
}

// The frame and cap every test runs under: a 10-token prompt frame and a
// 64-token sequence cap, small enough that an over-length document is one
// integer away rather than a fabricated 8K string.
inline constexpr std::size_t kFrameTokens = 10;
inline constexpr std::size_t kMaxLength = 64;

// A RowScorer whose behavior each test sets, and whose calls the test reads
// back. Scores are the row index so a test can assert the adapter placed each
// document's score at the right offset.
class FakeScorer : public RowScorer {
public:
  std::vector<RerankLogits> ScoreRows(const std::vector<const RerankRow*>& rows,
                                      RunnerStatus* status,
                                      std::string* error) override {
    ++score_calls;
    last_batch_rows = rows.size();
    last_instructions.clear();
    for (const RerankRow* row : rows) {
      last_instructions.push_back(row->instruction);
    }
    if (fail_at_pack >= 0 &&
        score_calls > static_cast<std::size_t>(fail_at_pack)) {
      *status = forced_status;
      if (error != nullptr) {
        *error = forced_error;
      }
      return {};
    }
    std::vector<RerankLogits> out;
    out.reserve(rows.size());
    // One score per row, in batch order; the row's own text is irrelevant here.
    for (std::size_t index = 0; index < rows.size(); ++index) {
      out.push_back(logits.empty() ? RerankLogits{-2.0F, 3.0F}
                                   : logits[seen++ % logits.size()]);
    }
    return out;
  }

  std::vector<std::size_t> AssembledLengths(
      const std::vector<const RerankRow*>& rows) const override {
    std::vector<std::size_t> out(rows.size(), assembled);
    if (measured_size_override != 0) {
      out.resize(measured_size_override);
    }
    return out;
  }

  std::size_t pack_max_rows() const noexcept override { return max_rows; }
  std::size_t frame_tokens() const override { return kFrameTokens; }
  bool device_lost() const noexcept override { return device_gone; }

  // Fixture knobs.
  std::size_t assembled{kFrameTokens + 8};  // one short document
  std::size_t max_rows{1024};
  bool device_gone{false};
  int fail_at_pack{-1};                        // 0-based: never fail
  RunnerStatus forced_status{RunnerStatus::kFailed};
  std::string forced_error{"device exploded"};
  std::vector<RerankLogits> logits;            // empty => {-2, 3}
  std::size_t measured_size_override{0};       // nonzero => wrong-count defect
  mutable std::size_t score_calls{0};
  mutable std::size_t last_batch_rows{0};
  // What the adapter handed each row as its instruction, so the `--instruction`
  // chain (request value, else server default, else empty for the frame default)
  // is pinned where the rows leave the adapter rather than in the frame text.
  mutable std::vector<std::string> last_instructions;
  std::size_t seen{0};
};

ext::RerankInput Text(std::string value) {
  ext::RerankInput input;
  input.content.push_back(
      ext::EmbeddingPart{ext::EmbeddingPart::Type::kText, std::move(value)});
  return input;
}

ext::RerankInput Part(ext::EmbeddingPart::Type type, std::string value) {
  ext::RerankInput input;
  input.content.push_back(ext::EmbeddingPart{type, std::move(value)});
  return input;
}

std::vector<ext::RerankInput> Docs(std::vector<std::string> texts) {
  std::vector<ext::RerankInput> out;
  out.reserve(texts.size());
  for (std::string& text : texts) {
    out.push_back(Text(std::move(text)));
  }
  return out;
}

// The happy-path world: a healthy scorer, a text query, two short documents.
// The runner owns the scorer; `scorer` is a borrowed view so a test can read
// the call tally back after Rerank returns.
struct Fixture {
  std::unique_ptr<FakeScorer> owned{std::make_unique<FakeScorer>()};
  FakeScorer* scorer{owned.get()};
  Qwen3RerankRunner runner;
  ext::RerankInput query{Text("which document answers the question")};
  std::vector<ext::RerankInput> documents{Docs({"alpha", "beta"})};
  ext::RerankScores scores;
  std::string error;
  ext::RerankRequestOptions options;

  // `server_instruction` is the serve-time `--instruction` value: empty means
  // the operator configured none, exactly the absent-option case.
  explicit Fixture(std::string server_instruction = std::string())
      : runner(std::move(owned), "qwen3-reranker-4b", kMaxLength,
               std::move(server_instruction)) {}

  ext::RerankStatus Run(std::function<bool()> cancelled = {}) {
    return runner.Rerank(query, documents, cancelled, &scores, &error, options);
  }
};

}  // namespace

int main() {
  // ---- Happy path: two short documents score, in order, with usage ----
  {
    Fixture f;
    Check(f.Run() == ext::RerankStatus::kOk, "happy path returns kOk");
    Check(f.scores.scores.size() == 2, "one score per document");
    Check(f.scores.token_counts.size() == 2, "one token count per document");
    Check(f.scores.token_counts[0] == kFrameTokens + 8,
          "token count is the assembled length the scorer reported");
    Check(f.scorer->score_calls == 1, "one pack, so one device forward");
  }

  // ---- The --instruction knob reaches every row a request produces ----
  {
    Fixture f("Answer only from the document");
    Check(f.Run() == ext::RerankStatus::kOk, "configured instruction scores");
    Check(f.scorer->last_instructions.size() == 2,
          "every row of the request records an instruction");
    Check(f.scorer->last_instructions[0] == "Answer only from the document",
          "a request carrying no instruction gets the serve-time value");
    Check(f.scorer->last_instructions[1] == "Answer only from the document",
          "the serve-time value reaches every document, not just the first");
  }
  {
    Fixture f("Answer only from the document");
    f.options.instruction = "Rank by recency";
    Check(f.Run() == ext::RerankStatus::kOk, "explicit instruction scores");
    Check(f.scorer->last_instructions[0] == "Rank by recency",
          "a request instruction outranks the serve-time value");
  }
  {
    Fixture f;
    Check(f.Run() == ext::RerankStatus::kOk, "unconfigured instruction scores");
    Check(f.scorer->last_instructions[0].empty(),
          "with no request value and no serve-time value the row stays empty, "
          "which is what renders the template default in the frame");
  }

  // ---- Score semantics: P(yes) = sigmoid(yes - no), computed in the adapter ----
  {
    Fixture f;
    f.scorer->logits = {RerankLogits{0.0F, 0.0F}};
    Check(f.Run() == ext::RerankStatus::kOk, "equal logits still score");
    Check(std::abs(f.scores.scores[0] - 0.5F) < 1e-6F, "equal logits score 0.5");
  }
  {
    Fixture f;
    f.scorer->logits = {RerankLogits{-2.0F, 3.0F}, RerankLogits{3.0F, -2.0F}};
    Check(f.Run() == ext::RerankStatus::kOk, "polarity run returns kOk");
    Check(f.scores.scores[0] > 0.5F, "yes above no scores above a half");
    Check(f.scores.scores[1] < 0.5F, "no above yes scores below a half");
    Check(std::isfinite(f.scores.scores[0]) && std::isfinite(f.scores.scores[1]),
          "scores are finite, as rerank_service's isfinite check demands");
    Check(f.scores.scores[0] < 1.0F && f.scores.scores[1] > 0.0F,
          "scores stay inside the open unit interval");
  }

  // ---- Multimodal input is refused, naming the kind and the document ----
  {
    for (const auto& kind : {ext::EmbeddingPart::Type::kImage,
                             ext::EmbeddingPart::Type::kAudio,
                             ext::EmbeddingPart::Type::kVideo}) {
      Fixture f;
      f.documents = {Text("alpha"), Part(kind, "https://example.invalid/x")};
      Check(f.Run() == ext::RerankStatus::kUnsupportedInput,
            "a non-text document part is kUnsupportedInput");
      Check(f.scores.scores.empty(), "nothing is scored on refusal");
      Check(f.scorer->score_calls == 0,
            "refusal happens before any device forward");
      const char* name = kind == ext::EmbeddingPart::Type::kImage
                             ? "image"
                             : (kind == ext::EmbeddingPart::Type::kAudio ? "audio"
                                                                         : "video");
      Check(HasWord(f.error, name), "the error names the unsupported kind");
      Check(HasWord(f.error, "1"), "the error names the offending document index");
    }
  }
  {
    Fixture f;
    f.query = Part(ext::EmbeddingPart::Type::kImage, "https://example.invalid/q");
    Check(f.Run() == ext::RerankStatus::kUnsupportedInput,
          "an image in the query is refused too");
  }

  // ---- Empty query is the one invalid input; empty documents are legal ----
  {
    Fixture f;
    f.query = Text("");
    Check(f.Run() == ext::RerankStatus::kInvalidInput,
          "an empty query is kInvalidInput");
    Check(HasWord(f.error, "query"), "the error names the query");
  }
  {
    Fixture f;
    f.documents = Docs({"", "beta"});
    Check(f.Run() == ext::RerankStatus::kOk,
          "an empty document is legal and scores");
    Check(f.scores.scores.size() == 2, "both documents come back scored");
  }
  {
    Fixture f;
    f.documents.clear();
    Check(f.Run() == ext::RerankStatus::kOk,
          "an empty document list is kOk, not an error");
    Check(f.scores.scores.empty(), "no scores for no documents");
    Check(f.scores.token_counts.empty(), "no usage for no documents");
    Check(f.scorer->score_calls == 0, "no documents means no device work");
  }

  // ---- Length policy: the cap is per sequence, and truncate is the client's ----
  {
    Fixture f;
    f.scorer->assembled = kMaxLength + 500;  // one document over the cap
    Check(f.Run() == ext::RerankStatus::kInputTooLong,
          "over the cap without truncate is kInputTooLong");
    Check(HasWord(f.error, std::to_string(kMaxLength + 500).c_str()),
          "the error states the assembled length");
    Check(HasWord(f.error, "truncate"), "the error names the way out");
    Check(f.scorer->score_calls == 0, "over-length is caught before device work");
  }
  {
    Fixture f;
    f.scorer->assembled = kMaxLength + 500;
    f.documents = Docs({"alpha", "beta", "gamma"});
    f.options.truncate = false;
    Check(f.Run() == ext::RerankStatus::kInputTooLong,
          "the offending index is reported, not a later one");
    Check(f.scores.failed_index == 0, "failed_index names the first offender");
  }
  {
    Fixture f;
    f.scorer->assembled = kMaxLength + 500;
    f.options.truncate = true;
    Check(f.Run() == ext::RerankStatus::kOk,
          "truncate turns the same request into a scored one");
    Check(f.scores.token_counts.size() == 2, "one token count per document");
    const gufo::qwen3_reranker::SequenceFit fit =
        FitSequence(500, kFrameTokens, kMaxLength);
    Check(f.scores.token_counts[0] == fit.kept,
          "billed tokens are the kept sequence, not the requested one");
    Check(f.scores.token_counts[0] == kMaxLength,
          "a truncated sequence bills exactly the cap");
    Check(fit.kept < fit.requested, "the fit really did drop body tokens");
  }

  // ---- Cancellation ----
  {
    Fixture f;
    Check(f.Run([] { return true; }) == ext::RerankStatus::kCancelled,
          "cancelled at entry is kCancelled");
    Check(f.scores.scores.empty(), "nothing is scored after entry cancellation");
    Check(f.scorer->score_calls == 0, "a cancelled request never touches device");
  }
  {
    Fixture f;
    f.documents = Docs({"a", "b", "c", "d", "e", "f"});
    f.scorer->assembled = 40;
    f.scorer->max_rows = 100;  // three packs of two
    // The cancel is driven off what the scorer observed, not off a poll counter:
    // `Rerank` consults the token at entry and once per pack, so a counter here
    // would have to guess that schedule. Flipping after the second pack is
    // scored means the third pack's boundary check is the one that must fire.
    const ext::RerankStatus status =
        f.Run([scorer = f.scorer] { return scorer->score_calls >= 2; });
    Check(status == ext::RerankStatus::kCancelled,
          "a cancel between packs is honoured");
    Check(f.scores.scores.empty(),
          "scores are cleared, not left half-filled, on a mid-request cancel");
    Check(f.scores.token_counts.empty(),
          "token counts are cleared too, so usage cannot bill a dead request");
  }

  // ---- Pack ownership: the adapter packs, the scorer scores what it is given ----
  {
    Fixture f;
    f.documents = Docs({"a", "b", "c", "d", "e", "f"});
    f.scorer->assembled = 40;
    f.scorer->max_rows = 100;  // two documents per pack
    Check(f.Run() == ext::RerankStatus::kOk,
          "a request whose documents sum past one pack still succeeds");
    Check(f.scores.scores.size() == 6, "every document comes back scored");
    Check(f.scorer->score_calls == 3,
          "the adapter issues one ScoreRows per pack, not per document");
    Check(f.scorer->last_batch_rows == 2, "each pack carries its own rows");
  }
  {
    // A ceiling the width of one document: every document gets its own forward,
    // because the funnel splits a caller only between rows and never inside one.
    Fixture f;
    f.scorer->assembled = kMaxLength + 500;
    f.options.truncate = true;
    f.scorer->max_rows = kMaxLength;  // the truncated document exactly
    Check(f.Run() == ext::RerankStatus::kOk,
          "a per-document pack budget splits rather than fails");
    Check(f.scorer->score_calls == 2, "two documents, two forwards");
    Check(f.scorer->last_batch_rows == 1, "each forward carries one document");
  }
  {
    // A ceiling below one document is the operator's misconfiguration, not the
    // client's: `--max-batch-tokens` under `--max-length` leaves a row that no
    // forward can hold. It is refused before the device with both numbers named
    // (see the note in adapter.cpp on the pricing pass).
    Fixture f;
    f.scorer->assembled = kMaxLength + 500;
    f.options.truncate = true;
    f.scorer->max_rows = kMaxLength - 1;
    Check(f.Run() == ext::RerankStatus::kFailed,
          "a row wider than the forward budget is refused, not squeezed in");
    Check(f.scorer->score_calls == 0, "a refused row never reaches the device");
    Check(HasWord(f.error, std::to_string(kMaxLength).c_str()) &&
              HasWord(f.error, std::to_string(kMaxLength - 1).c_str()),
          "the refusal names the row length and the budget");
    Check(f.scores.scores.empty() && f.scores.token_counts.empty(),
          "nothing is billed for a refused row");
  }

  // ---- Scorer defects map to kFailed, naming both counts ----
  {
    Fixture f;
    f.scorer->measured_size_override = 5;  // not the 2 rows asked for
    Check(f.Run() == ext::RerankStatus::kFailed,
          "a wrong measurement count is kFailed");
    Check(HasWord(f.error, "5") && HasWord(f.error, "2"),
          "the measurement error names both counts");
  }
  {
    Fixture f;
    f.scorer->fail_at_pack = 0;
    f.scorer->forced_status = RunnerStatus::kFailed;
    f.scorer->forced_error = "scorer returned 1 scores for 2 rows";
    Check(f.Run() == ext::RerankStatus::kFailed,
          "a scorer failure maps onto kFailed");
    Check(f.scores.scores.empty(), "a failed request carries no partial scores");
  }

  // ---- Status mapping is 1:1 onto the upstream states ----
  {
    for (const auto& pair : {std::pair<RunnerStatus, ext::RerankStatus>{
                                 RunnerStatus::kDeviceLost,
                                 ext::RerankStatus::kDeviceLost},
                             std::pair<RunnerStatus, ext::RerankStatus>{
                                 RunnerStatus::kCancelled,
                                 ext::RerankStatus::kCancelled},
                             std::pair<RunnerStatus, ext::RerankStatus>{
                                 RunnerStatus::kFailed, ext::RerankStatus::kFailed}}) {
      Fixture f;
      f.scorer->fail_at_pack = 0;
      f.scorer->forced_status = pair.first;
      Check(f.Run() == pair.second, "runner status maps 1:1 onto upstream status");
      Check(f.scores.scores.empty() && f.scores.token_counts.empty(),
            "a mapped failure clears both vectors");
    }
  }

  // ---- Out-of-band surface ----
  {
    Fixture f;
    Check(f.runner.ModelId() == "qwen3-reranker-4b", "ModelId names the provider");
    Check(!f.runner.device_lost(), "a healthy scorer reports no lost device");
    f.scorer->device_gone = true;
    Check(f.runner.device_lost(), "device_lost forwards to the scorer");
  }

  if (g_failures > 0) {
    std::cerr << "adapter_test: FAIL (" << g_failures << " assertion(s))\n";
    return 1;
  }
  std::cout << "adapter_test: PASS\n";
  return 0;
}
