// The over-capacity length policy: what a document keeps and what it drops.
// Header contract with no device in it, so it runs in every build. The
// truncation log line the in-tree version also tested belongs to the serving
// layer, which upstream owns; only the arithmetic that feeds it lives here.
#include "src/adapter.hpp"

#include <cstddef>
#include <cstdio>

namespace {

using gufo::qwen3_reranker::FitSequence;
using gufo::qwen3_reranker::KeptBodyTokens;
using gufo::qwen3_reranker::SequenceFit;

// The shipped per-sequence ceiling, as the cert length sweep sees it.
constexpr std::size_t kCeiling = gufo::qwen3_reranker::kMaxRerankSequenceTokens;

int failures = 0;

void Check(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}

constexpr std::size_t kFrame = 48;
constexpr std::size_t kCap = 8192;

}  // namespace

int main() {
  // A document inside the cap is scored whole.
  Check(KeptBodyTokens(40, kFrame, kCap) == 40, "short body keeps every token");
  const SequenceFit short_document = FitSequence(40, kFrame, kCap);
  Check(short_document.requested == 88, "requested is frame plus full body");
  Check(short_document.kept == 88, "kept is frame plus full body");
  Check(!short_document.truncated(), "a short document is not truncated");
  Check(short_document.dropped() == 0, "a short document drops nothing");

  // A document past the cap lands exactly on it, and the accounting says how
  // far past it was.
  const SequenceFit overlong = FitSequence(16000, kFrame, kCap);
  Check(overlong.requested == 16048, "over-capacity requested length");
  Check(overlong.kept == kCap, "over-capacity kept length is the cap");
  Check(overlong.truncated(), "over-capacity is truncated");
  Check(overlong.dropped() == 7856, "over-capacity dropped token count");

  // The body gives up its right side only: what survives is the leading
  // `kept` tokens, so the frame tail - the position the scoring head reads -
  // stays the last token of the sequence.
  Check(KeptBodyTokens(16000, kFrame, kCap) == kCap - kFrame,
        "the kept body is the body's leading run");
  Check(KeptBodyTokens(16000, kFrame, kFrame) == 0,
        "a cap at the frame length keeps the frame whole and no body");
  Check(KeptBodyTokens(16000, kFrame, 16) == 0,
        "a cap below the frame keeps no body rather than underflowing");
  Check(FitSequence(16000, kFrame, kFrame).kept == kFrame,
        "a cap at the frame length scores the frame alone");
  Check(FitSequence(0, kFrame, kCap).kept == kFrame,
        "an empty body still carries the frame");

  // The cert length sweep: an 8192-token body arrives with the 48-token
  // frame and must be scored whole - the shipped ceiling admits the full
  // document, so nothing truncates and nothing drops.
  Check(kCeiling >= 8192 + kFrame,
        "the shipped ceiling truncates an 8192-token document");
  const SequenceFit sweep = FitSequence(8192, kFrame, kCeiling);
  Check(!sweep.truncated(), "an 8192-token document truncates at the ceiling");
  Check(sweep.dropped() == 0, "an 8192-token document drops tokens");
  Check(sweep.kept == 8192 + kFrame, "the framed sweep document is not whole");

  // The cert len_8192 corpus (session cert-20261230-gufo): documents are
  // 32,768 deterministic characters - nominal 8192 tokens - and the server
  // rejected every framed assembly at the old 8320 ceiling (9x HTTP 400
  // context_length_exceeded in ~40 ms, no forward started). A character-
  // counted corpus tokenizes past its nominal length, so the ceiling must
  // admit a nominal document with up to 2x tokenizer expansion whole:
  // 16384 framed tokens, 128 x 128, the certified ceiling.
  Check(kCeiling == 16384, "the per-sequence ceiling is not 16384");
  const SequenceFit expanded = FitSequence(16384 - kFrame, kFrame, kCeiling);
  Check(!expanded.truncated(), "a framed document at the ceiling truncates");
  Check(expanded.kept == 16384, "a framed document at the ceiling is not whole");
  Check(FitSequence(16384, kFrame, kCeiling).truncated(),
        "a body past the framed ceiling is not truncated");

  if (failures != 0) {
    std::printf("FAILED %d length policy checks\n", failures);
    return 1;
  }
  std::printf("PASS qwen3_reranker_4b_length_policy_test\n");
  return 0;
}
