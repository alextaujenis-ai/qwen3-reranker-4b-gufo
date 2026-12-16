#ifndef GUFO_QWEN3_RERANKER_TOKENIZER_HPP_
#define GUFO_QWEN3_RERANKER_TOKENIZER_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gufo/ext/families/qwen/text/tokenizer.hpp>

namespace gufo::qwen3_reranker {

/// The pinned yes/no label ids: vocab.json id 2152 is "no" and id 9693 is
/// "yes", matching 1_LogitScore/config.json false/true_token_id. A
/// checkpoint whose vocabulary resolves either word elsewhere is not this
/// model and refuses to load.
inline constexpr std::uint32_t kNoTokenId = 2152;
inline constexpr std::uint32_t kYesTokenId = 9693;
inline constexpr std::uint32_t kPinnedVocabSize = 151669;

/// The Qwen3 chat delimiters: id 151644 opens a turn, id 151645 closes one.
/// `frame::` writes both into every scored frame, so a vocabulary that hands
/// out neither cannot frame a request and `Load` refuses it.
inline constexpr std::uint32_t kTurnOpenTokenId = 151644;
inline constexpr std::uint32_t kTurnCloseTokenId = 151645;

/// Qwen3 BPE over the checkpoint's tokenizer.json (NFC normalizer,
/// Split + ByteLevel pre-tokenizer, added control tokens). Load validates
/// the label ids in both directions before handing out an instance.
///
/// Two encode doors over one implementation. `EncodeText` takes text the caller
/// does not control - the instruction, query and document of a request - and
/// never maps a control-token spelling to a control id: the spelling survives as
/// the ordinary subwords its characters spell, so nothing a client sends can
/// open or close a turn. `Encode` maps spellings eagerly and takes only frame
/// text this extension assembles itself, which makes it the sole origin of
/// control ids in a scored prompt. The naming follows core's own reranker
/// (`qwen3_reranker/prompt.hpp`); the eager door is named for what it parses
/// rather than for what is safe to hand it, so the caller owns that choice.
class Tokenizer {
public:
  [[nodiscard]] static std::unique_ptr<Tokenizer> Load(
      const std::filesystem::path& root, std::string* error);

  /// Frame text this extension assembles: a control-token spelling in it
  /// becomes that control id. Assembler-owned text only, never request text.
  [[nodiscard]] std::vector<std::uint32_t> Encode(std::string_view text) const;
  /// Request text: every byte is text, so a control-token spelling stays text.
  [[nodiscard]] std::vector<std::uint32_t> EncodeText(
      std::string_view text) const;
  [[nodiscard]] std::string DecodeToken(std::uint32_t token_id) const;

  /// How many control tokens this vocabulary declares. Every loaded tokenizer
  /// declares at least the two chat delimiters.
  [[nodiscard]] std::size_t special_token_count() const noexcept {
    return specials_.size();
  }
  /// True when `word` is one of this vocabulary's control tokens.
  [[nodiscard]] bool HasSpecial(std::string_view word) const {
    return specials_.find(std::string(word)) != specials_.end();
  }

  [[nodiscard]] std::uint32_t vocab_size() const { return vocab_size_; }
  [[nodiscard]] std::uint32_t no_token_id() const { return kNoTokenId; }
  [[nodiscard]] std::uint32_t yes_token_id() const { return kYesTokenId; }

  Tokenizer(Tokenizer&&) = delete;
  Tokenizer& operator=(Tokenizer&&) = delete;
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;
  ~Tokenizer() = default;

private:
  Tokenizer() = default;
  /// Both doors: `control_tokens` decides whether a spelling resolves.
  [[nodiscard]] std::vector<std::uint32_t> EncodeWith(std::string_view text,
                                                      bool control_tokens) const;
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unordered_map<std::string, std::uint32_t> specials_;
  std::vector<std::string> words_by_id_;
  std::string pattern_;
  std::uint32_t vocab_size_ = 0;
};

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_TOKENIZER_HPP_
