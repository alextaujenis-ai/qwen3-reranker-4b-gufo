#include "probe.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "config.hpp"

namespace gufo::qwen3_reranker {
namespace {

bool ReadJson(const std::filesystem::path& path, json::Value* out,
              std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    if (error) {
      *error = "missing " + path.string();
    }
    return false;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  try {
    *out = json::parse(buffer.str());
  } catch (const std::exception& failure) {
    if (error) {
      *error = path.string() + ": " + failure.what();
    }
    return false;
  }
  return true;
}

bool NumberEquals(const json::Value& object, const char* source, const char* key,
                  double expected, std::string* error) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_number() ||
      value->as_double() != expected) {
    if (error) {
      *error = std::string(source) + ' ' + key + " must be " +
               std::to_string(expected);
    }
    return false;
  }
  return true;
}

}  // namespace

bool ProbeQwen3Reranker(const std::string& model_root, std::string* error) {
  const auto root = std::filesystem::path(model_root);
  // Dense shape first: the same parse the loader uses, pinned values only.
  Qwen3RerankerConfig config;
  if (!LoadQwen3RerankerConfig(root, &config, error)) {
    return false;
  }
  // The explicit reranker identity: the sentence-transformers LogitScore head
  // naming exactly the yes/no vocabulary rows the scoring contract uses. A
  // Qwen3-Embedding checkpoint passes the shape above and fails here.
  json::Value logit_score;
  if (!ReadJson(root / "1_LogitScore" / "config.json", &logit_score, error)) {
    return false;
  }
  constexpr const char* kHead = "1_LogitScore/config.json";
  if (!logit_score.is_object() ||
      !NumberEquals(logit_score, kHead, "true_token_id", 9693, error) ||
      !NumberEquals(logit_score, kHead, "false_token_id", 2152, error)) {
    return false;
  }
  return true;
}

}  // namespace gufo::qwen3_reranker
