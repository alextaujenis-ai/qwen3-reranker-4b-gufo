#include "tokenizer.hpp"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>

#include <cmath>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <stdexcept>

namespace gufo::qwen3_reranker {
namespace {

[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error(message);
}

json::Value ReadJson(const std::filesystem::path& path, std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    Fail("missing " + path.string());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  try {
    return json::parse(buffer.str());
  } catch (const std::exception& failure) {
    Fail(path.string() + ": " + failure.what());
  }
}

bool IsId(const json::Value* value) {
  return value != nullptr && value->is_number() &&
         std::isfinite(value->as_double()) && value->as_double() >= 0 &&
         value->as_double() < 1'000'000 &&
         value->as_double() == std::floor(value->as_double());
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::Load(const std::filesystem::path& root,
                                           std::string* error) {
  try {
    const json::Value config = ReadJson(root / "tokenizer.json", error);
    const json::Value* model = config.find("model");
    const json::Value* vocab = model ? model->find("vocab") : nullptr;
    const json::Value* merges = model ? model->find("merges") : nullptr;
    const json::Value* added = config.find("added_tokens");
    const json::Value* pre = config.find("pre_tokenizer");
    const json::Value* sequence = pre ? pre->find("pretokenizers") : nullptr;
    if (vocab == nullptr || !vocab->is_object() || merges == nullptr ||
        !merges->is_array() || added == nullptr || !added->is_array() ||
        sequence == nullptr || !sequence->is_array() || sequence->size() != 2) {
      Fail("tokenizer.json must carry model.vocab, model.merges, "
           "added_tokens and a two-stage pre_tokenizer");
    }
    const json::Value& split = sequence->items()[0];
    const json::Value& byte_level = sequence->items()[1];
    const json::Value* regex = split.find("pattern");
    const auto require_false = [](const json::Value& object, const char* key) {
      const json::Value* value = object.find(key);
      if (value == nullptr || !value->is_bool() || value->as_bool()) {
        Fail(std::string("unsupported tokenizer setting: ") + key);
      }
    };
    if (split.member_str("type") != "Split" || regex == nullptr ||
        byte_level.member_str("type") != "ByteLevel" ||
        model->member_str("type") != "BPE" ||
        split.member_str("behavior") != "Isolated" ||
        !model->member_str("continuing_subword_prefix").empty() ||
        !model->member_str("end_of_word_suffix").empty()) {
      Fail("unsupported Qwen3 pre_tokenizer or BPE configuration");
    }
    require_false(split, "invert");
    require_false(byte_level, "add_prefix_space");
    require_false(byte_level, "use_regex");
    require_false(*model, "byte_fallback");
    require_false(*model, "ignore_merges");
    if (const json::Value* dropout = model->find("dropout");
        dropout == nullptr || !dropout->is_null()) {
      Fail("tokenizer dropout must be null");
    }
    if (const json::Value* normalizer = config.find("normalizer");
        normalizer == nullptr || normalizer->member_str("type") != "NFC") {
      Fail("unsupported tokenizer normalizer (NFC required)");
    }
    auto tokenizer = std::unique_ptr<Tokenizer>(new Tokenizer());
    tokenizer->pattern_ = regex->member_str("Regex");
    if (tokenizer->pattern_.empty()) {
      Fail("tokenizer.json pre_tokenizer is missing its Split regex");
    }
    const auto install = [&](std::uint32_t id, const std::string& word) {
      if (word.empty()) {
        Fail("tokenizer entry has an empty word");
      }
      if (id >= tokenizer->words_by_id_.size()) {
        tokenizer->words_by_id_.resize(id + 1);
      }
      if (!tokenizer->words_by_id_[id].empty() &&
          tokenizer->words_by_id_[id] != word) {
        Fail("duplicate tokenizer id " + std::to_string(id));
      }
      tokenizer->words_by_id_[id] = word;
    };
    for (const auto& [word, id] : vocab->members()) {
      if (!IsId(&id)) {
        Fail("invalid tokenizer id for '" + word + "'");
      }
      install(static_cast<std::uint32_t>(id.as_double()), word);
    }
    for (const auto& entry : added->items()) {
      for (const char* key : {"single_word", "lstrip", "rstrip", "normalized"}) {
        require_false(entry, key);
      }
      const json::Value* id = entry.find("id");
      if (!IsId(id)) {
        Fail("invalid added_tokens id");
      }
      const std::string word = entry.member_str("content");
      install(static_cast<std::uint32_t>(id->as_double()), word);
      tokenizer->specials_.emplace(word,
                                   static_cast<std::uint32_t>(id->as_double()));
    }
    std::vector<std::string> pairs;
    for (const auto& merge : merges->items()) {
      if (merge.is_string()) {
        pairs.push_back(merge.str());
      } else if (merge.is_array() && merge.size() == 2 &&
                 merge.items()[0].is_string() &&
                 merge.items()[1].is_string()) {
        pairs.push_back(merge.items()[0].str() + " " + merge.items()[1].str());
      } else {
        Fail("invalid tokenizer merge");
      }
    }
    // Label validation before anything else touches the ids: the scoring
    // contract reads logits at exactly these two rows, so a vocabulary that
    // spells them differently is a different model.
    const auto label = [&](const char* word, std::uint32_t expected) {
      const json::Value* id = vocab->find(word);
      if (id == nullptr || !IsId(id) ||
          static_cast<std::uint32_t>(id->as_double()) != expected) {
        Fail(std::string("label token '") + word + "' resolves to " +
             (id == nullptr ? "nothing" : std::to_string(static_cast<std::uint32_t>(id->as_double()))) +
             ", expected " + std::to_string(expected));
      }
    };
    label("no", kNoTokenId);
    label("yes", kYesTokenId);
    // A vocabulary that cannot write the chat frame is refused rather than
    // served with a frame that shatters into subwords at the position the
    // scoring head reads. Ordered after the label pins so a tampered label is
    // still reported as a tampered label, and before the vocabulary-size pin so
    // a fixture short on words reaches this reason and not the size one.
    if (tokenizer->specials_.empty()) {
      Fail("tokenizer.json declares no control token, so the chat frame cannot "
           "be assembled");
    }
    const auto require_frame_special = [&](std::uint32_t id, const char* role) {
      const std::string word =
          id < tokenizer->words_by_id_.size() ? tokenizer->words_by_id_[id]
                                              : std::string();
      if (word.empty() || !tokenizer->HasSpecial(word)) {
        Fail(std::string("tokenizer.json provides no ") + role +
             " control token (id " + std::to_string(id) +
             "), so the chat frame cannot be assembled");
      }
    };
    require_frame_special(kTurnOpenTokenId, "turn-open");
    require_frame_special(kTurnCloseTokenId, "turn-close");
    tokenizer->vocab_size_ = static_cast<std::uint32_t>(
        tokenizer->words_by_id_.size());
    if (tokenizer->vocab_size_ != kPinnedVocabSize) {
      Fail("tokenizer vocabulary holds " +
           std::to_string(tokenizer->vocab_size_) + " ids, expected " +
           std::to_string(kPinnedVocabSize));
    }
    std::string bpe_error;
    tokenizer->bpe_ = tokenization::QwenTokenizer::CreateFromVocabulary(
        tokenizer->words_by_id_, pairs, tokenizer->specials_, &bpe_error,
        {.eager_decoded_tokens = false});
    if (tokenizer->bpe_ == nullptr) {
      Fail("QwenTokenizer rejected the vocabulary: " + bpe_error);
    }
    return tokenizer;
  } catch (const std::exception& failure) {
    if (error) {
      *error = failure.what();
    }
    return nullptr;
  }
}

std::vector<std::uint32_t> Tokenizer::EncodeWith(std::string_view text,
                                                bool control_tokens) const {
  std::vector<std::uint32_t> result;
  UErrorCode status = U_ZERO_ERROR;
  const auto pattern =
      std::unique_ptr<icu::RegexPattern>(icu::RegexPattern::compile(
          icu::UnicodeString::fromUTF8(pattern_), 0, status));
  if (U_FAILURE(status) || pattern == nullptr) {
    throw std::runtime_error("invalid tokenizer regex");
  }
  while (!text.empty()) {
    // The control door cuts the run at the earliest special token, BPEs the
    // plain text before it, then emits the special id and continues past it.
    // The text door never cuts: `length` stays 0, so the whole input is one
    // plain run that NFC normalizes, passes the Split regex, and reaches the BPE
    // in shards. A control-token spelling therefore has no path to an id - the
    // regex separates its punctuation from its letters, and the BPE only ever
    // emits ids for text inside the shard it is given.
    std::size_t cut = text.size();
    std::size_t length = 0;
    std::uint32_t special_id = 0;
    if (control_tokens) {
      for (const auto& [special, id] : specials_) {
        const auto offset = text.find(special);
        if (offset < cut || (offset == cut && special.size() > length)) {
          cut = offset;
          length = special.size();
          special_id = id;
        }
      }
    }
    const auto original = icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<int>(cut)));
    icu::UnicodeString normalized;
    const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("NFC initialization failed");
    }
    normalizer->normalize(original, normalized, status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("NFC normalization failed");
    }
    const auto matcher =
        std::unique_ptr<icu::RegexMatcher>(pattern->matcher(normalized, status));
    if (U_FAILURE(status) || matcher == nullptr) {
      throw std::runtime_error("tokenizer regex failed to run");
    }
    int consumed = 0;
    while (matcher->find(status)) {
      if (matcher->start(status) != consumed) {
        throw std::runtime_error("tokenizer left unmatched text");
      }
      std::string piece;
      matcher->group(status).toUTF8String(piece);
      const auto ids = bpe_->Encode(piece, {.parse_special_tokens = false});
      result.insert(result.end(), ids.begin(), ids.end());
      consumed = matcher->end(status);
    }
    if (static_cast<std::size_t>(consumed) !=
        static_cast<std::size_t>(normalized.length())) {
      throw std::runtime_error("tokenizer regex did not consume the plain run");
    }
    if (length == 0) {
      break;
    }
    result.push_back(special_id);
    text.remove_prefix(cut + length);
  }
  return result;
}

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  return EncodeWith(text, true);
}

std::vector<std::uint32_t> Tokenizer::EncodeText(std::string_view text) const {
  return EncodeWith(text, false);
}

std::string Tokenizer::DecodeToken(std::uint32_t token_id) const {
  if (token_id >= words_by_id_.size()) {
    return {};
  }
  return words_by_id_[token_id];
}

}  // namespace gufo::qwen3_reranker
