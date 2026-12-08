#include "config.hpp"

#include <cmath>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

namespace gufo::qwen3_reranker {
namespace {

struct Field {
  const char* key;
  double value;  // expected when pinned; 0 means "any positive"
  bool required_positive;
};

bool ReadNumber(const json::Value& object, const char* key, double* out,
                std::string* error) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_number() ||
      !std::isfinite(value->as_double())) {
    if (error) {
      *error = std::string("config.json ") + key +
               " must be a finite number, got " +
               (value == nullptr ? "nothing" : "a non-number");
    }
    return false;
  }
  *out = value->as_double();
  return true;
}

bool ReadInteger(const json::Value& object, const char* key,
                 std::uint32_t* out, std::string* error) {
  double value = 0.0;
  if (!ReadNumber(object, key, &value, error)) {
    return false;
  }
  if (value <= 0.0 || value != std::floor(value)) {
    if (error) {
      *error = std::string("config.json ") + key + " must be a positive integer, got " +
               std::to_string(value);
    }
    return false;
  }
  *out = static_cast<std::uint32_t>(value);
  return true;
}

bool RequireInteger(const json::Value& object, const char* key,
                    std::uint32_t expected, std::uint32_t* out,
                    std::string* error) {
  if (!ReadInteger(object, key, out, error)) {
    return false;
  }
  if (*out != expected) {
    if (error) {
      *error = std::string("config.json ") + key + " must be " +
               std::to_string(expected) + ", got " + std::to_string(*out);
    }
    return false;
  }
  return true;
}

}  // namespace

bool IsPinnedRerankerShape(const Qwen3RerankerConfig& config) {
  return config.num_hidden_layers == 36 && config.hidden_size == 2560 &&
         config.vocab_size == 151669 && config.num_key_value_heads == 8 &&
         config.head_dim == 128 && config.num_attention_heads == 32 &&
         config.intermediate_size == 9728 && config.tie_word_embeddings;
}

bool ParseQwen3RerankerConfig(const std::string& text,
                              Qwen3RerankerConfig* out, std::string* error) {
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& failure) {
    if (error) {
      *error = std::string("config.json: ") + failure.what();
    }
    return false;
  }
  if (!root.is_object()) {
    if (error) {
      *error = "config.json must be an object";
    }
    return false;
  }
  const json::Value* architectures = root.find("architectures");
  if (architectures == nullptr || !architectures->is_array() ||
      architectures->size() != 1 || !architectures->items()[0].is_string() ||
      architectures->items()[0].str() != "Qwen3ForCausalLM") {
    if (error) {
      *error = "config.json architectures must be exactly [Qwen3ForCausalLM]";
    }
    return false;
  }
  const json::Value* model_type = root.find("model_type");
  if (model_type == nullptr || !model_type->is_string() ||
      model_type->str() != "qwen3") {
    if (error) {
      *error = "config.json model_type must be 'qwen3'";
    }
    return false;
  }
  Qwen3RerankerConfig config;
  if (!RequireInteger(root, "num_hidden_layers", 36, &config.num_hidden_layers,
                      error) ||
      !RequireInteger(root, "hidden_size", 2560, &config.hidden_size, error) ||
      !RequireInteger(root, "vocab_size", 151669, &config.vocab_size, error) ||
      !RequireInteger(root, "intermediate_size", 9728,
                      &config.intermediate_size, error) ||
      !RequireInteger(root, "num_attention_heads", 32,
                      &config.num_attention_heads, error) ||
      !RequireInteger(root, "num_key_value_heads", 8,
                      &config.num_key_value_heads, error) ||
      !RequireInteger(root, "head_dim", 128, &config.head_dim, error)) {
    return false;
  }
  const json::Value* tie = root.find("tie_word_embeddings");
  if (tie == nullptr || !tie->is_bool() || !tie->as_bool()) {
    if (error) {
      *error = "config.json tie_word_embeddings must be true";
    }
    return false;
  }
  config.tie_word_embeddings = true;
  if (!ReadNumber(root, "rope_theta", &config.rope_theta, error) ||
      !ReadNumber(root, "rms_norm_eps", &config.rms_norm_eps, error)) {
    return false;
  }
  *out = config;
  return true;
}

bool LoadQwen3RerankerConfig(const std::filesystem::path& root,
                             Qwen3RerankerConfig* out, std::string* error) {
  std::ifstream input(root / "config.json", std::ios::binary);
  if (!input) {
    if (error) {
      *error = "missing " + (root / "config.json").string();
    }
    return false;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return ParseQwen3RerankerConfig(buffer.str(), out, error);
}

}  // namespace gufo::qwen3_reranker
