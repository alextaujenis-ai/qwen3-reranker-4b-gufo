// HTN 1.1.3: the probe is the GPU-free identity check for the reranker
// directory. Identity is the 1_LogitScore label config plus the pinned dense
// shape - never a directory-name or architecture sniff (the Qwen3-Embedding
// checkpoint carries the same config.json).
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "src/probe.hpp"

namespace fs = std::filesystem;
namespace reranker = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_probe_test: " << message << '\n';
    std::exit(1);
  }
}

// The pinned config.json of Qwen/Qwen3-Reranker-4B revision
// 22e683669bc0f0bd69640a1354a6d0aebcfeede5, read from the Strix Halo host
// /opt/models/gufo/qwen3-reranker-4b/config.json (quoted in
// the operator's runtime-1.4 capture record).
constexpr const char* kConfig = R"json(
{
  "architectures": ["Qwen3ForCausalLM"],
  "attention_bias": false,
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
  "torch_dtype": "bfloat16",
  "vocab_size": 151669
}
)json";

constexpr const char* kLogitScore =
    R"json({"true_token_id": 9693, "false_token_id": 2152})json";

// The Qwen3-Embedding shape: same dense config, pooling head instead of a
// LogitScore head. The probe must refuse it even though config.json matches.
constexpr const char* kPooling = R"json({
  "pooling_mode": "LAST_TOKEN",
  "query_pooling_mode": "LAST_TOKEN"
})json";

fs::path MakeDir(const std::string& name) {
  const auto path = fs::temp_directory_path() / ("qwen3_rerank_probe_" + name);
  fs::remove_all(path);
  fs::create_directories(path);
  return path;
}

void Write(const fs::path& path, const std::string& text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out << text;
}

}  // namespace

int main() {
  // Happy path: pinned config plus the LogitScore label head.
  const auto good = MakeDir("good");
  Write(good / "config.json", kConfig);
  Write(good / "1_LogitScore/config.json", kLogitScore);
  Check(reranker::ProbeQwen3Reranker(good.string()), "pinned reranker rejected");

  // Missing config.json.
  Check(!reranker::ProbeQwen3Reranker((fs::temp_directory_path() /
                                       "qwen3_rerank_probe_absent").string()),
        "missing directory accepted");

  // Embedding-shaped checkpoint: dense config, no LogitScore head.
  const auto pooling = MakeDir("pooling");
  Write(pooling / "config.json", kConfig);
  Write(pooling / "2_Pooling/config.json", kPooling);
  Check(!reranker::ProbeQwen3Reranker(pooling.string()),
        "pooling (embedding) checkpoint accepted");

  // LogitScore head with the wrong label ids is not this model.
  const auto wrong = MakeDir("wrong_labels");
  Write(wrong / "config.json", kConfig);
  Write(wrong / "1_LogitScore/config.json",
        R"json({"true_token_id": 1, "false_token_id": 2})json");
  Check(!reranker::ProbeQwen3Reranker(wrong.string()),
        "foreign label ids accepted");

  // Misshapen dense config is refused with a named error.
  const auto misshapen = MakeDir("misshapen");
  Write(misshapen / "config.json",
        std::string(kConfig).replace(std::string(kConfig).find("151669"), 6,
                                     "151936"));
  Write(misshapen / "1_LogitScore/config.json", kLogitScore);
  std::string error;
  Check(!reranker::ProbeQwen3Reranker(misshapen.string(), &error) &&
            !error.empty(),
        "misshapen config accepted silently");
  std::cout << "expected rejection: " << error << '\n';

  fs::remove_all(good);
  fs::remove_all(pooling);
  fs::remove_all(wrong);
  fs::remove_all(misshapen);
  std::cout << "PASS qwen3_reranker_probe_test\n";
  return 0;
}
