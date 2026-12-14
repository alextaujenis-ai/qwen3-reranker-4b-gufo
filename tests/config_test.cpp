// HTN 1.4.1: config.json parse + validation for the pinned Qwen3 dense shape.
// The reranker and the Qwen3-Embedding checkpoint carry the same dense
// config.json, so the values below are the pinned contract, not a sniff.
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/config.hpp"

namespace reranker = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_config_test: " << message << '\n';
    std::exit(1);
  }
}

// Pinned values read from the Strix Halo host
// /opt/models/gufo/qwen3-reranker-4b/config.json (revision
// 22e683669bc0f0bd69640a1354a6d0aebcfeede5).
// Rewrites one exact `"key": value` pair inside the frozen config text.
std::string ConfigWith(const std::string& from, const std::string& to) {
  std::string text = R"json({
    "architectures": ["Qwen3ForCausalLM"],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000,
    "tie_word_embeddings": true,
    "vocab_size": 151669
  })json";
  const auto at = text.find(from);
  if (at == std::string::npos) {
    std::cerr << "FAIL: fixture rewrite target missing: " << from << '\n';
    std::exit(1);
  }
  text.replace(at, from.size(), to);
  return text;
}

}  // namespace

int main() {
  reranker::Qwen3RerankerConfig config;
  std::string error;
  Check(reranker::ParseQwen3RerankerConfig(
            ConfigWith("\"vocab_size\": 151669", "\"vocab_size\": 151669"),
            &config, &error),
        "pinned config rejected");
  Check(config.vocab_size == 151669 && config.num_hidden_layers == 36 &&
            config.hidden_size == 2560 && config.num_key_value_heads == 8 &&
            config.head_dim == 128 && config.num_attention_heads == 32 &&
            config.intermediate_size == 9728 && config.tie_word_embeddings,
        "parsed shape disagrees with the pinned checkpoint");
  Check(config.query_group_size() == 4, "GQA group size wrong");

  // A vocab mismatch (the embedding variant's 151936) must fail, naming the key.
  error.clear();
  Check(!reranker::ParseQwen3RerankerConfig(
            ConfigWith("\"vocab_size\": 151669", "\"vocab_size\": 151936"),
            &config, &error) &&
            error.find("vocab_size") != std::string::npos,
        "wrong vocab accepted");
  std::cout << "expected rejection: " << error << '\n';

  // Misshapen head geometry (head_dim * heads != projection width is caught
  // by the pinned value, not arithmetic) and a false tie flag both fail.
  Check(!reranker::ParseQwen3RerankerConfig(
            ConfigWith("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 4"),
            &config, &error),
        "wrong kv heads accepted");
  Check(!reranker::ParseQwen3RerankerConfig(
            ConfigWith("\"tie_word_embeddings\": true",
                       "\"tie_word_embeddings\": false"),
            &config, &error),
        "untied embeddings accepted");
  Check(!reranker::ParseQwen3RerankerConfig("not json", &config, &error) &&
            !error.empty(),
        "unparseable config accepted silently");
  std::cout << "expected rejection: " << error << '\n';

  std::cout << "PASS qwen3_reranker_config_test\n";
  return 0;
}
