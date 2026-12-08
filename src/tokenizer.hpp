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

/// Qwen3 BPE over the checkpoint's tokenizer.json (NFC normalizer,
/// Split + ByteLevel pre-tokenizer, added control tokens). Load validates
/// the label ids in both directions before handing out an instance.
class Tokenizer {
public:
  [[nodiscard]] static std::unique_ptr<Tokenizer> Load(
      const std::filesystem::path& root, std::string* error);

  [[nodiscard]] std::vector<std::uint32_t> Encode(std::string_view text) const;
  [[nodiscard]] std::string DecodeToken(std::uint32_t token_id) const;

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
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unordered_map<std::string, std::uint32_t> specials_;
  std::vector<std::string> words_by_id_;
  std::string pattern_;
  std::uint32_t vocab_size_ = 0;
};

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_TOKENIZER_HPP_
