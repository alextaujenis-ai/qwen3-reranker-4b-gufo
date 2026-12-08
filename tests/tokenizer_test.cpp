// HTN 1.4.1: tokenizer load, frame encoding, and label-id validation.
// Real-vocabulary assertions run against the model directory named by
// GUFO_QWEN3_RERANKER_DIR (skipped with 77 when absent); the label-mismatch
// rejection runs on a synthetic minimal vocabulary so it executes anywhere.
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "src/frame.hpp"
#include "src/tokenizer.hpp"

namespace fs = std::filesystem;
namespace reranker = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_tokenizer_test: " << message << '\n';
    std::exit(1);
  }
}

std::size_t CountId(const std::vector<std::uint32_t>& ids, std::uint32_t id) {
  return static_cast<std::size_t>(
      std::count(ids.begin(), ids.end(), id));
}

// Frozen frame text: the pinned chat template of
// the reference frame fixture named by `GUFO_RERANK_FRAME_FIXTURE` with a fixed query/document.
std::string FrameText() {
  return "<|im_start|>system\nJudge whether the Document meets the "
         "requirements based on the Query and the Instruct provided. Note "
         "that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
         "<|im_start|>user\n<Instruct>: Given a web search query, retrieve "
         "relevant passages that answer the query\n<Query>: what is a "
         "safetensors file\n<Document>: Safetensors is a safe format for "
         "storing machine learning tensors.<|im_end|>\n<|im_start|>assistant\n"
         "<think>\n\n</think>\n\n";
}

// Minimal HF tokenizer.json shape with a tampered "no" id (7 instead of
// 2152): the loader must refuse it by name, not mis-resolve the label.
constexpr const char* kTamperedVocab = R"json({
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Split", "pattern": {"Regex": "(?i:'s|'t)"},
       "behavior": "Isolated", "invert": false},
      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
       "use_regex": false}
    ]
  },
  "model": {
    "type": "BPE", "dropout": null, "byte_fallback": false,
    "ignore_merges": false, "continuing_subword_prefix": "",
    "end_of_word_suffix": "",
    "vocab": {"no": 7, "yes": 9693, "t": 3, "e": 4, "n": 5, "s": 6},
    "merges": []
  },
  "added_tokens": []
})json";

void TestRealVocabulary() {
  const char* dir = std::getenv("GUFO_QWEN3_RERANKER_DIR");
  if (dir == nullptr || *dir == '\0') {
    std::cout << "SKIP qwen3_reranker_tokenizer_test: GUFO_QWEN3_RERANKER_DIR "
                 "names no checkpoint directory\n";
    std::exit(77);
  }
  const fs::path root(dir);
  if (!fs::exists(root / "tokenizer.json")) {
    std::cout << "SKIP qwen3_reranker_tokenizer_test: no "
              << (root / "tokenizer.json").string() << '\n';
    std::exit(77);
  }
  std::string error;
  auto tokenizer = reranker::Tokenizer::Load(root, &error);
  Check(tokenizer != nullptr, ("load failed: " + error).c_str());
  Check(tokenizer->no_token_id() == 2152 && tokenizer->yes_token_id() == 9693,
        "label ids mis-resolved");
  Check(tokenizer->DecodeToken(2152) == "no" &&
            tokenizer->DecodeToken(9693) == "yes",
        "label ids do not decode back to their words");
  Check(tokenizer->vocab_size() == 151669, "vocab size disagrees with config");

  // The instruction the pinned template substitutes for a request that omits one,
  // priced against the real vocabulary: 13 tokens, which is exactly the per-document
  // gap measured between gufo and both llama.cpp and the reference server on a
  // gfx1151 host.
  const auto default_tokens =
      tokenizer->Encode(std::string(reranker::frame::kDefaultInstruction));
  Check(default_tokens.size() == 13,
        ("the template default instruction is not 13 tokens: it is " +
         std::to_string(default_tokens.size())).c_str());
  std::cout << "default instruction tokens=" << default_tokens.size() << '\n';

  // The generation tail must carry the vocabulary's own reasoning tokens
  // (ids 151667, 151668) exactly once each, adjacent but for the template's
  // line-feed pair between them. A tail assembled from a pipe-shaped stand-in
  // is not a vocabulary entry: it shatters into subwords at the position the
  // scoring head reads, which is the +8 tokens per document and the rank flips.
  Check(tokenizer->DecodeToken(151667).size() == 7 &&
            tokenizer->DecodeToken(151668).size() == 8,
        "reasoning ids do not decode to their pinned byte lengths");
  const std::string tail = reranker::frame::GenerationTurn(*tokenizer);
  const auto tail_ids = tokenizer->Encode(tail);
  Check(CountId(tail_ids, 151667) == 1, "reasoning-open id is not in the tail");
  Check(CountId(tail_ids, 151668) == 1, "reasoning-close id is not in the tail");
  const auto open_at =
      std::find(tail_ids.begin(), tail_ids.end(), 151667) - tail_ids.begin();
  const auto close_at =
      std::find(tail_ids.begin(), tail_ids.end(), 151668) - tail_ids.begin();
  Check(tail_ids.size() == 9, "generation tail is not nine tokens");
  Check(tail_ids.front() == 151645 && tail_ids[2] == 151644,
        "generation tail does not open with the chat delimiters");
  Check(open_at == 5 && close_at == 7,
        "subword ids sit between the reasoning tokens");
  // The line feeds around the reasoning block, pinned by id because the token
  // COUNT is nine either way and cannot see the difference: the pinned template
  // writes two line feeds inside and two after the empty reasoning block, which
  // merge to one token (271), where a single line feed is a different token
  // (198). The answer position is the one immediately after the last of them, so
  // a tail that writes one line feed scores the margin at a token the checkpoint
  // was never trained to see there.
  Check(tail_ids[open_at + 1] == 271 && tail_ids[close_at + 1] == 271,
        "the reasoning block is not bracketed by merged line-feed pairs");
  Check(tail_ids.back() == 271,
        "the generation tail does not end on the merged line-feed pair");
  const auto prefix_ids = tokenizer->Encode(reranker::frame::SystemTurn());
  Check(prefix_ids.size() + tail_ids.size() == 48,
        "fixed frame is not 39 prefix + 9 suffix tokens");
  std::cout << "tail tokens=" << tail_ids.size() << " open_at=" << open_at
            << " close_at=" << close_at
            << " frame=" << prefix_ids.size() + tail_ids.size() << '\n';

  const auto first = tokenizer->Encode(FrameText());
  const auto second = tokenizer->Encode(FrameText());
  Check(first == second && !first.empty(), "encoding is nondeterministic");
  Check(first.front() == 151644, "frame does not open with <|im_start|>");
  // The frozen frame text and the compiled frame end identically, so neither can
  // drift from the template on its own.
  Check(std::equal(tail_ids.begin(), tail_ids.end(), first.end() - 9),
        "the frozen frame text and the compiled generation tail disagree");
  // The answer slot: "no" and "yes" encode to their single label ids.
  const auto no_tokens = tokenizer->Encode("no");
  const auto yes_tokens = tokenizer->Encode("yes");
  Check(no_tokens.size() == 1 && no_tokens[0] == 2152,
        "\"no\" is not one label token");
  Check(yes_tokens.size() == 1 && yes_tokens[0] == 9693,
        "\"yes\" is not one label token");
  // Non-ASCII runs must encode, not throw: the matcher counts UTF-16 code
  // units of the NFC-normalized run while the plain-run cut counts UTF-8
  // bytes, so a single 0xC3 lead byte in any document threw this defect
  // (LightRAG incident 2026-11-22: every real-corpus request poisoned the
  // device with "tokenizer regex did not consume the plain run").
  const auto accented = tokenizer->Encode(
      "caf\u00e9 na\u00efve \u2018quoted\u2019 \u4e2d\u6587 end");
  Check(!accented.empty(), "non-ascii run rejected by the tokenizer");
  const auto accented_again = tokenizer->Encode(
      "caf\u00e9 na\u00efve \u2018quoted\u2019 \u4e2d\u6587 end");
  Check(accented == accented_again, "non-ascii encoding is nondeterministic");

  std::cout << "frame tokens=" << first.size()
            << " first=" << first.front() << " last=" << first.back() << '\n';
}

void TestTamperedLabels() {
  const auto dir = fs::temp_directory_path() / "qwen3_reranker_tampered";
  fs::create_directories(dir);
  { std::ofstream(dir / "tokenizer.json") << kTamperedVocab; }
  std::string error;
  auto tokenizer = reranker::Tokenizer::Load(dir, &error);
  Check(tokenizer == nullptr && error.find("no") != std::string::npos &&
            error.find("2152") != std::string::npos,
        "tampered label vocabulary accepted");
  std::cout << "expected rejection: " << error << '\n';
  fs::remove_all(dir);
}

}  // namespace

int main() {
  TestRealVocabulary();
  TestTamperedLabels();
  std::cout << "PASS qwen3_reranker_tokenizer_test\n";
  return 0;
}
