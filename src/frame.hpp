#ifndef GUFO_QWEN3_RERANKER_FRAME_HPP_
#define GUFO_QWEN3_RERANKER_FRAME_HPP_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "tokenizer.hpp"

// The rerank prompt frame, in one home: the text between which the scoring
// head reads its answer position. Assembling it here keeps the byte contract
// testable against the real vocabulary without a device in the loop.
namespace gufo::qwen3_reranker::frame {

// The checkpoint's reasoning-block vocabulary ids. Their shapes are NOT the
// pipe-shaped chat-delimiter pattern, so they are only ever obtained from the
// tokenizer by id - a pipe-shaped string built from the same words is not a
// vocabulary entry and shatters into subwords at the answer position.
inline constexpr std::uint32_t kThinkOpenTokenId = 151667;
inline constexpr std::uint32_t kThinkCloseTokenId = 151668;

/// The pipe-shaped chat delimiters of the Qwen3 vocabulary, assembled from
/// their five parts (angle bracket, bar, word, bar, angle bracket) so this
/// source carries no control-token literal. Correct for that pattern only.
[[nodiscard]] inline std::string Delimiter(std::string_view word) {
  return std::string("<") + std::string("|") + std::string(word) +
         std::string("|") + std::string(">");
}

/// Verbatim from the pinned chat template: the system turn of every rerank
/// frame, independent of instruction, query and document.
[[nodiscard]] inline const std::string& SystemTurn() {
  static const std::string text =
      Delimiter("im_start") + "system\n" +
      "Judge whether the Document meets the requirements based on the Query "
      "and the Instruct provided. Note that the answer can only be \"yes\" or "
      "\"no\"." +
      Delimiter("im_end") + "\n" + Delimiter("im_start") + "user\n";
  return text;
}

/// The newline run the pinned template writes inside and after its empty
/// reasoning block. It is score-determining, not formatting: two line feeds
/// merge to one vocabulary id (271) where one is another (198), and the
/// scoring head reads the answer position immediately after the last of them.
/// A single line feed here conditions the model on a token it was never
/// trained to see at that position and collapses the yes/no margin.
inline constexpr std::string_view kThinkBlockNewlines = "\n\n";

/// The generation-prompt tail from the two reasoning words. Byte-for-byte the
/// template's own tail: `tests/frame_test.cpp` reads the pinned template, drops
/// the file's final line feed (the renderer's `keep_trailing_newline` rule) and
/// compares what remains against this text.
[[nodiscard]] inline std::string GenerationTail(std::string_view open,
                                                std::string_view close) {
  return Delimiter("im_end") + "\n" + Delimiter("im_start") + "assistant\n" +
         std::string(open) + std::string(kThinkBlockNewlines) +
         std::string(close) + std::string(kThinkBlockNewlines);
}

/// `GenerationTail` with the words this vocabulary hands out for the reasoning
/// token ids, so the frame is emitted from the tokens themselves rather than
/// from any spelling typed here.
[[nodiscard]] inline std::string GenerationTurn(const Tokenizer& tokenizer) {
  const std::string open = tokenizer.DecodeToken(kThinkOpenTokenId);
  const std::string close = tokenizer.DecodeToken(kThinkCloseTokenId);
  if (open.empty() || close.empty()) {
    throw std::runtime_error(
        "qwen3-reranker-4b: reasoning token ids " +
        std::to_string(kThinkOpenTokenId) + "/" +
        std::to_string(kThinkCloseTokenId) +
        " carry no word in this vocabulary");
  }
  return GenerationTail(open, close);
}

/// Verbatim from the pinned chat template's `default(...)` clause on the
/// instruction clause, recovered from the llama GGUF metadata and captured in
/// the reference frame fixture named by `GUFO_RERANK_FRAME_FIXTURE`. This is the single home for that
/// contract: the instruction slot sits INSIDE the per-document frame, so every
/// document is framed with these 13 BPE tokens whether or not the request supplies an
/// instruction. There is no frame without an instruction - an explicit empty
/// instruction collapses to this default rather than to nothing.
inline constexpr std::string_view kDefaultInstruction =
    "Given a web search query, retrieve relevant passages that answer the query";

/// The instruction that fills the <Instruct> slot for one request: the
/// instruction the request carries, else the server's `--instruction` value
/// supplied at serve time, else empty so ContentSlot substitutes the template
/// default below. The request always wins; the operator's value is a fallback,
/// so a server configured for one task still answers a client that states
/// another.
[[nodiscard]] inline std::string ResolveInstruction(
    const std::string& request_instruction,
    const std::string& configured_instruction) {
  if (!request_instruction.empty()) {
    return request_instruction;
  }
  return configured_instruction;
}

/// The reranker content slot, per the pinned content template. An empty
/// instruction - the request omitted the key, or sent "" - substitutes
/// kDefaultInstruction, exactly as the template's `default()` clause does.
[[nodiscard]] inline std::string ContentSlot(const std::string& instruction,
                                             const std::string& query,
                                             const std::string& document) {
  return "<Instruct>: " + (instruction.empty() ? std::string(kDefaultInstruction)
                                                : instruction) +
         "\n<Query>: " + query + "\n<Document>: " + document;
}

}  // namespace gufo::qwen3_reranker::frame

#endif  // GUFO_QWEN3_RERANKER_FRAME_HPP_
