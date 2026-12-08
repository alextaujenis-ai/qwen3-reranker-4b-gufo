#include "adapter.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "src/batch.hpp"
#include "src/frame.hpp"

namespace gufo::qwen3_reranker {
namespace {

using gufo::ext::EmbeddingPart;
using gufo::ext::RerankInput;
using gufo::ext::RerankRequestOptions;
using gufo::ext::RerankScores;
using gufo::ext::RerankStatus;

const char* PartKindName(EmbeddingPart::Type type) {
  switch (type) {
    case EmbeddingPart::Type::kText:
      return "text";
    case EmbeddingPart::Type::kImage:
      return "image";
    case EmbeddingPart::Type::kAudio:
      return "audio";
    case EmbeddingPart::Type::kVideo:
      return "video";
  }
  return "unknown";
}

/// Qwen3-Reranker-4B is a text-only cross-encoder: the checkpoint carries no
/// vision or audio tower, so a non-text part cannot be scored at any quality.
/// The request is refused with the part kind named rather than the part dropped
/// and a shorter document scored than the client sent.
bool JoinText(const std::vector<EmbeddingPart>& parts, std::string* out,
              EmbeddingPart::Type* unsupported) {
  out->clear();
  for (const EmbeddingPart& part : parts) {
    if (part.type != EmbeddingPart::Type::kText) {
      *unsupported = part.type;
      return false;
    }
    out->append(part.value);
  }
  return true;
}

RerankStatus FromRunner(RunnerStatus status) {
  switch (status) {
    case RunnerStatus::kOk:
      return RerankStatus::kOk;
    case RunnerStatus::kCancelled:
      return RerankStatus::kCancelled;
    case RunnerStatus::kDeviceLost:
      return RerankStatus::kDeviceLost;
    case RunnerStatus::kFailed:
      return RerankStatus::kFailed;
  }
  return RerankStatus::kFailed;
}

/// P(yes) over the two label rows; see the note on Qwen3RerankRunner::Rerank.
/// `exp(-margin)` saturating to infinity for a large negative margin divides to
/// exactly 0.0, which is the correct answer, so no clamp is needed and the
/// result stays finite for every input the host will accept.
[[nodiscard]] float ProbabilityOfYes(const RerankLogits& logits) {
  const double margin = static_cast<double>(logits.yes) -
                        static_cast<double>(logits.no);
  return static_cast<float>(1.0 / (1.0 + std::exp(-margin)));
}

}  // namespace

Qwen3RerankRunner::Qwen3RerankRunner(std::unique_ptr<RowScorer> scorer,
                                     std::string model_id,
                                     std::size_t max_length,
                                     std::string default_instruction)
    : scorer_(std::move(scorer)),
      model_id_(std::move(model_id)),
      default_instruction_(std::move(default_instruction)),
      max_length_(std::clamp(max_length == 0 ? kMaxRerankSequenceTokens
                                             : max_length,
                             std::size_t{1}, kMaxRerankSequenceTokens)) {
  // One funnel per model instance, budgeted by the scorer that owns the scratch
  // set. The budget is a callable, not a snapshot: `pack_max_rows()` stays the
  // single home of the forward budget and the funnel reads it per batch, so it
  // can never disagree with the device it feeds.
  RowScorer* const device = scorer_.get();
  scheduler_ = std::make_unique<RerankBatchScheduler>(
      [device] { return device->pack_max_rows(); },
      [device](const std::vector<const RerankRow*>& rows,
               std::vector<RerankLogits>* logits, RunnerStatus* status,
               std::string* error) {
        *status = RunnerStatus::kOk;
        *logits = device->ScoreRows(rows, status, error);
        return *status == RunnerStatus::kOk;
      });
}

gufo::ext::RerankStatus Qwen3RerankRunner::Rerank(
    const RerankInput& query, std::span<const RerankInput> documents,
    const std::function<bool()>& is_cancelled, RerankScores* out,
    std::string* error, const RerankRequestOptions& request) {
  *out = {};
  if (documents.empty()) {
    return RerankStatus::kOk;
  }

  EmbeddingPart::Type unsupported = EmbeddingPart::Type::kText;
  std::string query_text;
  if (!JoinText(query.content, &query_text, &unsupported)) {
    if (error) {
      *error = std::string("qwen3-reranker-4b is a text-only reranker and "
                           "cannot score an ") +
               PartKindName(unsupported) + " part";
    }
    return RerankStatus::kUnsupportedInput;
  }
  std::vector<std::string> texts(documents.size());
  for (std::size_t index = 0; index < documents.size(); ++index) {
    if (!JoinText(documents[index].content, &texts[index], &unsupported)) {
      if (error) {
        *error = std::string("qwen3-reranker-4b is a text-only reranker and "
                             "cannot score an ") +
                 PartKindName(unsupported) + " part in document " +
                 std::to_string(index);
      }
      return RerankStatus::kUnsupportedInput;
    }
  }

  // A document may be one empty text part; a query never is (RerankInput's
  // contract). This is the model's only invalid-input condition: BPE encodes
  // any UTF-8, so the tokenizer refuses nothing downstream.
  if (query_text.empty()) {
    if (error) {
      *error = "rerank query must not be empty";
    }
    return RerankStatus::kInvalidInput;
  }
  if (is_cancelled && is_cancelled()) {
    if (error) {
      *error = "rerank request cancelled";
    }
    return RerankStatus::kCancelled;
  }

  std::vector<RerankRow> rows;
  rows.reserve(texts.size());
  const std::string instruction =
      frame::ResolveInstruction(request.instruction, default_instruction_);
  for (std::string& text : texts) {
    rows.push_back(RerankRow{.query = query_text,
                             .instruction = instruction,
                             .text = std::move(text),
                             .max_length = max_length_});
  }
  std::vector<const RerankRow*> pointers;
  pointers.reserve(rows.size());
  for (const RerankRow& row : rows) {
    pointers.push_back(&row);
  }

  // Price every assembled sequence, then apply the request's truncation choice
  // before any device work is committed.
  const std::vector<std::size_t> measured = scorer_->AssembledLengths(pointers);
  if (measured.size() != rows.size()) {
    if (error) {
      *error = "scorer measured " + std::to_string(measured.size()) +
               " sequences for " + std::to_string(rows.size()) + " documents";
    }
    return RerankStatus::kFailed;
  }
  const std::size_t frame = scorer_->frame_tokens();
  for (std::size_t index = 0; index < measured.size(); ++index) {
    const std::size_t body = measured[index] > frame ? measured[index] - frame
                                                     : 0;
    const SequenceFit fit = FitSequence(body, frame, max_length_);
    if (fit.truncated() && !request.truncate) {
      out->failed_index = index;
      if (error) {
        *error = "document " + std::to_string(index) + " assembles to " +
                 std::to_string(fit.requested) +
                 " tokens; the model caps a sequence at " +
                 std::to_string(max_length_) +
                 " (send truncate to score its leading tokens)";
      }
      return RerankStatus::kInputTooLong;
    }
    // The funnel budgets a forward on this, so it is recorded once the cap has
    // been applied. A document that fits the sequence cap but not one forward -
    // the operator set --max-batch-tokens below --max-length - is refused by
    // `RerankBatchScheduler::Run` without touching the device, naming both
    // numbers; a client cannot fix this one.
    rows[index].assembled_length = fit.kept;
    out->token_counts.push_back(fit.kept);
  }

  // One funnel call carries this request's rows. Upstream calls Rerank()
  // concurrently and requires the runner to serialize the device itself, and
  // rows from different requests are indistinguishable to the device - each
  // carries its own query, instruction and cap, and per-document isolation
  // comes from the pack's row keys - so the funnel merges the requests that
  // happen to be waiting and answers this one from the shared forward.
  out->scores.assign(texts.size(), 0.0F);
  std::vector<RerankLogits> logits;
  const RunnerStatus status =
      scheduler_->Run(rows, is_cancelled, &logits, error);
  if (status != RunnerStatus::kOk) {
    out->scores.clear();
    out->token_counts.clear();
    return FromRunner(status);
  }
  for (std::size_t index = 0; index < logits.size(); ++index) {
    out->scores[index] = ProbabilityOfYes(logits[index]);
  }
  return RerankStatus::kOk;
}

Qwen3RerankRunner::~Qwen3RerankRunner() = default;

bool Qwen3RerankRunner::device_lost() const noexcept {
  return scorer_->device_lost();
}

std::string Qwen3RerankRunner::ModelId() const {
  return model_id_;
}

}  // namespace gufo::qwen3_reranker
