// The frame's instruction contract. The pinned chat template supplies a default
// instruction for a request that carries none, and that default sits INSIDE the
// per-document slot, so every scored document is wider by its token count - the exact
// gap measured between gufo and both llama.cpp and the reference server on a
// gfx1151 host.
//
// Nothing here is retyped. The template is read at run time from the fixture file, the
// expected slot text is rendered from the template's own content clause, and the compiled
// constant is compared against the template's own default clause. A fixture that cannot be
// found fails the test by naming the paths it tried: a silently skipped gate is precisely
// the defect this contract exists to close, so this test has no skip path at all.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/json.hpp"
#include "src/frame.hpp"

namespace {

namespace frame = gufo::qwen3_reranker::frame;

constexpr const char* kEnvPath = "GUFO_RERANK_FRAME_FIXTURE";
constexpr const char* kBoxPath = "/opt/gufo/share/rerank-frame-capture.json";

int checks = 0;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL qwen3_reranker_frame_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
  ++checks;
}

// The template bytes, read from the fixture. GUFO_RERANK_FRAME_FIXTURE overrides the
// install location so the door can point the test at wherever it landed the file.
std::string LoadTemplate() {
  std::vector<std::string> candidates;
  if (const char* env = std::getenv(kEnvPath); env != nullptr && *env != '\0') {
    candidates.emplace_back(env);
  }
  candidates.emplace_back(kBoxPath);
#ifdef GUFO_RERANK_FRAME_FIXTURE_DIR
  // The repo's own captured fixture, compiled in by extension.cmake. The
  // operator's install path stays first so a box that provisions its own
  // capture still wins; this candidate is what lets a fresh clone run the
  // byte contract with nothing installed.
  candidates.emplace_back(std::string(GUFO_RERANK_FRAME_FIXTURE_DIR) +
                          "/rerank-frame-capture.json");
#endif
  std::string tried;
  for (const std::string& path : candidates) {
    std::ifstream in(path);
    if (!in) {
      tried += " " + path;
      continue;
    }
    std::ostringstream buf;
    buf << in.rdbuf();
    try {
      const gufo::json::Value root = gufo::json::parse(buf.str());
      const gufo::json::Value* tmpl = root.find("chat_template_jinja");
      if (tmpl == nullptr) {
        tried += " " + path + " (no chat_template_jinja key)";
        continue;
      }
      std::string text = tmpl->get_str();
      if (text.empty()) {
        tried += " " + path + " (empty chat_template_jinja)";
        continue;
      }
      std::cout << "fixture=" << path << " template_bytes=" << text.size()
              << '\n';
      return text;
    } catch (const std::exception& error) {
      tried += " " + path + " (parse: " + error.what() + ")";
    }
  }
  // No skip path. The fixture is operator-supplied, so a missing file means an
  // unprovisioned box - but a suite that skips reports green without having
  // compared a single byte, which is how a broken frame ships. Fail instead,
  // naming every path tried and the knob that points at the fixture.
  Fail(std::string("no chat template fixture found; tried:") + tried +
       " - point " + kEnvPath + " at rerank-frame-capture.json to run the byte contract");
}

// The argument of the template's default(...) clause, or empty when there is none.
std::string_view DefaultClauseArgument(std::string_view tmpl) {
  constexpr std::string_view kOpen = "default(\"";
  const std::size_t open = tmpl.find(kOpen);
  if (open == std::string_view::npos) {
    return std::string_view();
  }
  const std::size_t start = open + kOpen.size();
  const std::size_t end = tmpl.find('"', start);
  return end == std::string_view::npos ? std::string_view()
                                        : tmpl.substr(start, end - start);
}

// The template's own content clause: from the Instruct marker through the closing
// braces of the document placeholder. Located by marker, never transcribed.
std::string ContentClause(std::string_view tmpl) {
  constexpr std::string_view kStart = "<Instruct>: ";
  constexpr std::string_view kDocumentMarker = "<Document>: ";
  const std::size_t begin = tmpl.find(kStart);
  if (begin == std::string_view::npos) {
    return std::string();
  }
  const std::size_t doc = tmpl.find(kDocumentMarker, begin);
  if (doc == std::string_view::npos) {
    return std::string();
  }
  const std::size_t braces = tmpl.find("}}", doc);
  if (braces == std::string_view::npos) {
    return std::string();
  }
  return std::string(tmpl.substr(begin, braces + 2 - begin));
}

void ReplaceAll(std::string* text, const std::string& from,
               const std::string& to) {
  std::size_t at = 0;
  while ((at = text->find(from, at)) != std::string::npos) {
    text->replace(at, from.size(), to);
    at += to.size();
  }
}

// The frozen query and document the frame is exercised with. Plain ASCII, no frame text.
constexpr const char* kQuery = "what is a safetensors file";
constexpr const char* kDocument =
    "Safetensors is a safe format for storing machine learning tensors.";

// The compiled constant IS the template's default clause. One prompt, pinned in code.
void TestConstantIsTheTemplateDefault() {
  const std::string tmpl = LoadTemplate();
  const std::string_view derived = DefaultClauseArgument(tmpl);
  Check(!derived.empty(),
        "the template carries no default(...) clause to compare against");
  Check(derived == frame::kDefaultInstruction,
        "kDefaultInstruction is not the template's default: template says [" +
            std::string(derived) + "] compiled says [" +
            std::string(frame::kDefaultInstruction) + "]");
  std::cout << "default-clause bytes=" << derived.size()
            << " equals the compiled constant\n";
}

// The C++ slot renders exactly what the template's content clause renders.
void TestSlotRendersTheTemplateClause() {
  const std::string tmpl = LoadTemplate();
  const std::string clause = ContentClause(tmpl);
  Check(!clause.empty(), "no content clause located in the template");
  std::string expected = clause;
  ReplaceAll(&expected, "{{ instruction }}",
             std::string(frame::kDefaultInstruction));
  ReplaceAll(&expected, "{{ query_text }}", kQuery);
  ReplaceAll(&expected, "{{ document_text }}", kDocument);
  const std::string actual = frame::ContentSlot(
      std::string(frame::kDefaultInstruction), kQuery, kDocument);
  Check(actual == expected,
        "the C++ slot diverges from the template clause: got [" + actual +
            "] template renders [" + expected + "]");
  std::cout << "slot bytes=" << actual.size()
            << " equals the rendered template clause\n";
}

// An omitted instruction and an explicit default are one frame; the empty
// instruction is the defect and must never appear in a produced frame.
void TestEmptyInstructionCollapsesToTheDefault() {
  const std::string default_text(frame::kDefaultInstruction);
  const std::string with_default =
      frame::ContentSlot(default_text, kQuery, kDocument);
  const std::string omitted = frame::ContentSlot("", kQuery, kDocument);
  Check(omitted == with_default,
        "an omitted instruction does not render the template default");
  Check(with_default.find("<Instruct>: \n") == std::string::npos,
        "a produced frame carries an empty instruction slot");
  const std::string explicit_other =
      frame::ContentSlot("Answer the question", kQuery, kDocument);
  Check(explicit_other.find("Answer the question") != std::string::npos,
        "an explicit instruction did not reach the slot");
  Check(explicit_other.find(default_text) == std::string::npos,
        "the default leaked over an explicit instruction");
  std::cout << "slot bytes omitted=" << omitted.size()
            << " explicit=" << explicit_other.size() << '\n';
}

// The serve-time `--instruction` value stands in for a request that carries
// none; the request always wins, and neither value present leaves the slot to
// the template default. Fixture-independent, so it runs before the fixture read
// and reports even on a box with no chat template installed.
void TestServerInstructionFillsAnOmittedRequest() {
  const std::string server = "Answer only from the document";
  Check(frame::ResolveInstruction("", server) == server,
        "a request carrying no instruction does not take the serve-time value");
  Check(frame::ResolveInstruction("Rank by recency", server) ==
            "Rank by recency",
        "a request instruction does not outrank the serve-time value");
  Check(frame::ResolveInstruction("", "").empty(),
        "neither value present does not leave the slot to the template default");
  const std::string slot =
      frame::ContentSlot(frame::ResolveInstruction("", server), kQuery,
                         kDocument);
  Check(slot.rfind("<Instruct>: " + server + "\n", 0) == 0,
        "the serve-time value does not reach the <Instruct> slot");
  std::cout << "instruction-chain checks pinned without the fixture\n";
}

// The template's own generation tail: the assistant opener through the end of
// the file, less the file's final line feed, which the renderer drops (jinja
// keeps no trailing newline). Located by marker, never transcribed.
// The bytes between the scored content and the reasoning block: the close of
// the user turn and the assistant header.
std::string AssistantOpener() {
  return frame::Delimiter("im_end") + "\n" + frame::Delimiter("im_start") +
         "assistant\n";
}

std::string RenderedTemplateTail(std::string_view tmpl) {
  const std::string opener = AssistantOpener();
  const std::size_t at = tmpl.rfind(opener);
  if (at == std::string_view::npos) {
    return std::string();
  }
  std::string tail(tmpl.substr(at));
  if (!tail.empty() && tail.back() == '\n') {
    tail.pop_back();
  }
  return tail;
}

// The reasoning block as the template writes it: the two words and the newline
// runs around them, read out of the template so this test types none of them.
struct ReasoningBlock {
  std::string open;
  std::string close;
  std::string inner;
  std::string trailing;
  bool ok = false;
};

ReasoningBlock ParseReasoningBlock(std::string_view after_opener) {
  ReasoningBlock block;
  const std::size_t inner_start = after_opener.find('\n');
  if (inner_start == std::string_view::npos) {
    return block;
  }
  block.open = std::string(after_opener.substr(0, inner_start));
  std::size_t close_start = inner_start;
  while (close_start < after_opener.size() && after_opener[close_start] == '\n') {
    ++close_start;
  }
  block.inner =
      std::string(after_opener.substr(inner_start, close_start - inner_start));
  const std::size_t trailing_start = after_opener.find('\n', close_start);
  if (trailing_start == std::string_view::npos) {
    return block;
  }
  block.close =
      std::string(after_opener.substr(close_start, trailing_start - close_start));
  block.trailing = std::string(after_opener.substr(trailing_start));
  block.ok = !block.open.empty() && !block.close.empty();
  return block;
}

// The compiled generation tail IS the template's rendered tail, byte for byte.
// The newline runs are the point: two line feeds merge to one vocabulary token
// (271) where one line feed is another (198), and the scoring head reads the
// answer position immediately after the last of them, so a tail that writes one
// line feed scores the yes/no margin at a token the checkpoint was never trained
// to see there. The token count is nine either way, which is exactly why the
// count cannot be the gate and this byte comparison has to be.
void TestGenerationTailIsTheTemplateTail() {
  const std::string tmpl = LoadTemplate();
  const std::string opener = AssistantOpener();
  const std::string rendered = RenderedTemplateTail(tmpl);
  Check(!rendered.empty(), "no assistant opener located in the template");
  Check(rendered.rfind(opener, 0) == 0,
        "the rendered tail does not open with the assistant header");
  const ReasoningBlock block = ParseReasoningBlock(rendered.substr(opener.size()));
  Check(block.ok, "the template tail carries no reasoning open and close pair");
  Check(block.inner == frame::kThinkBlockNewlines,
        "the template does not bracket its reasoning block with " +
            std::string(frame::kThinkBlockNewlines) + ": it writes [" +
            std::to_string(block.inner.size()) + " line feeds]");
  Check(block.trailing == frame::kThinkBlockNewlines,
        "the template does not end its reasoning block with " +
            std::string(frame::kThinkBlockNewlines) + ": it writes [" +
            std::to_string(block.trailing.size()) + " line feeds]");
  const std::string actual = frame::GenerationTail(block.open, block.close);
  Check(actual == rendered,
        "the compiled generation tail diverges from the template: compiled [" +
            std::to_string(actual.size()) + " bytes] template [" +
            std::to_string(rendered.size()) + " bytes]");
  std::cout << "generation tail bytes=" << actual.size()
            << " equals the rendered template tail\n";
}

}  // namespace

int main() {
  TestServerInstructionFillsAnOmittedRequest();
  TestConstantIsTheTemplateDefault();
  TestSlotRendersTheTemplateClause();
  TestEmptyInstructionCollapsesToTheDefault();
  TestGenerationTailIsTheTemplateTail();
  std::cout << "PASS qwen3_reranker_frame_test checks=" << checks << '\n';
  return 0;
}
