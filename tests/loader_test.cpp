// HTN 1.4.2: safetensors indexing over the pinned checkpoint. Error paths
// run anywhere on tiny real-format fixtures written below; the 398-tensor
// sweep and the VmRSS bound run against the checkpoint directory named by
// GUFO_QWEN3_RERANKER_DIR (skipped with 77 when that variable is unset or
// points at no checkpoint).
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "src/config.hpp"
#include "src/loader.hpp"

namespace fs = std::filesystem;
namespace reranker = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_loader_test: " << message << '\n';
    std::exit(1);
  }
}

void Write(const fs::path& path, const std::string& bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string LittleEndian64(std::uint64_t value) {
  std::string bytes(8, '\0');
  for (std::size_t i = 0; i < 8; ++i) {
    bytes[i] = static_cast<char>((value >> (8U * i)) & 0xFF);
  }
  return bytes;
}

// One-tensor real safetensors file: 8-byte header length, JSON header, then
// `payload_bytes` of data.
std::string Shard(const std::string& header_json, std::size_t payload_bytes) {
  return LittleEndian64(header_json.size()) + header_json +
         std::string(payload_bytes, '\7');
}

reranker::Qwen3RerankerConfig PinnedConfig() {
  reranker::Qwen3RerankerConfig config;
  config.vocab_size = 151669;
  config.num_hidden_layers = 36;
  config.hidden_size = 2560;
  config.intermediate_size = 9728;
  config.num_attention_heads = 32;
  config.num_key_value_heads = 8;
  config.head_dim = 128;
  config.tie_word_embeddings = true;
  return config;
}

long ReadVmKb(const char* key) {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind(key, 0) == 0) {
      return std::atol(line.c_str() + strlen(key));
    }
  }
  return -1;
}

// --- local, no weights needed ------------------------------------------------

void TestErrorPaths() {
  const auto root = fs::temp_directory_path() / "qwen3_reranker_loader_fixture";
  fs::remove_all(root);
  const auto config = PinnedConfig();
  std::string error;

  // Missing index.
  Check(reranker::LoadQwen3RerankerWeights(root, config, &error) == nullptr &&
            error.find("index") != std::string::npos,
        "missing index accepted");

  // Index names a tensor the shard header does not carry.
  Write(root / "model.safetensors.index.json",
        R"json({"weight_map":{"model.embed_tokens.weight":"s.safetensors"}})json");
  Write(root / "s.safetensors",
        Shard(R"json({"model.norm.weight":{"dtype":"BF16","shape":[2560],
              "data_offsets":[0,5120]}})json", 5120));
  Check(reranker::LoadQwen3RerankerWeights(root, config, &error, false) ==
                nullptr &&
            error.find("model.embed_tokens.weight") != std::string::npos,
        "index/shard mismatch accepted silently");
  std::cout << "expected rejection: " << error << '\n';

  // Mis-dtype'd tensor is refused by name.
  Write(root / "s.safetensors",
        Shard(R"json({"model.embed_tokens.weight":{"dtype":"F32",
              "shape":[151669,2560],"data_offsets":[0,10]}})json", 10));
  Check(reranker::LoadQwen3RerankerWeights(root, config, &error, false) ==
                nullptr &&
            error.find("BF16") != std::string::npos,
        "non-BF16 tensor accepted");
  std::cout << "expected rejection: " << error << '\n';

  // Mis-shaped tensor is refused with both shapes in the message.
  Write(root / "s.safetensors",
        Shard(R"json({"model.embed_tokens.weight":{"dtype":"BF16",
              "shape":[151936,2560],"data_offsets":[0,10]}})json", 10));
  Check(reranker::LoadQwen3RerankerWeights(root, config, &error, false) ==
                nullptr &&
            error.find("151936") != std::string::npos &&
            error.find("151669") != std::string::npos,
        "mis-shaped tensor accepted");
  std::cout << "expected rejection: " << error << '\n';

  // Offsets past end-of-file are refused.
  Write(root / "s.safetensors",
        Shard(R"json({"model.embed_tokens.weight":{"dtype":"BF16",
              "shape":[151669,2560],"data_offsets":[0,99999999]}})json", 10));
  Check(reranker::LoadQwen3RerankerWeights(root, config, &error, false) ==
                nullptr &&
            error.find("exceed") != std::string::npos,
        "out-of-range offsets accepted");
  std::cout << "expected rejection: " << error << '\n';

  // require_all sweep: a valid but tiny shard fails naming the first absent
  // pinned tensor.
  Write(root / "model.safetensors.index.json",
        R"json({"weight_map":{"model.norm.weight":"s.safetensors"}})json");
  Write(root / "s.safetensors",
        Shard(R"json({"model.norm.weight":{"dtype":"BF16","shape":[2560],
              "data_offsets":[0,5120]}})json", 5120));
  Check(reranker::LoadQwen3RerankerWeights(root, config, &error) == nullptr &&
            error.find("missing tensor") != std::string::npos,
        "incomplete checkpoint accepted");
  std::cout << "expected rejection: " << error << '\n';

  // A complete-enough tiny fixture: norm only, require_all off, and the
  // layer lookup misses cleanly (nullptr, not a crash).
  auto weights =
      reranker::LoadQwen3RerankerWeights(root, config, &error, false);
  Check(weights != nullptr, ("valid tiny load failed: " + error).c_str());
  Check(weights->tensor_count() == 1 &&
            weights->Find("model.norm.weight")->bytes == 5120,
        "tiny fixture located wrong");
  Check(weights->Layer(0, "self_attn.q_proj.weight") == nullptr,
        "absent layer tensor not reported as null");
  Check(weights->LmHeadRow(0) == nullptr,
        "tied row handed out without embed_tokens");
  fs::remove_all(root);
}

// --- gated: the real checkpoint ----------------------------------------------

void TestRealCheckpoint() {
  const char* dir = std::getenv("GUFO_QWEN3_RERANKER_DIR");
  if (dir == nullptr || *dir == '\0') {
    std::cout << "SKIP qwen3_reranker_loader_test real-checkpoint part: "
                 "GUFO_QWEN3_RERANKER_DIR names no checkpoint directory\n";
    std::exit(77);
  }
  const fs::path root(dir);
  if (!fs::exists(root / "model.safetensors.index.json")) {
    std::cout << "SKIP qwen3_reranker_loader_test real-checkpoint part: no "
              << (root / "model.safetensors.index.json").string() << '\n';
    std::exit(77);
  }
  const auto config = PinnedConfig();
  std::string error;
  const long rss_before_kb = ReadVmKb("VmRSS:");
  auto weights = reranker::LoadQwen3RerankerWeights(root, config, &error);
  Check(weights != nullptr, ("real load failed: " + error).c_str());
  Check(weights->tensor_count() == 398,
        "expected 398 tensors in the pinned checkpoint");
  const std::uint64_t gib = 1ULL << 30;
  Check(weights->total_tensor_bytes() > 7ULL * gib &&
            weights->total_tensor_bytes() < 9ULL * gib,
        "total tensor bytes disagree with the 8.0 GB checkpoint");

  // Every pinned name resolves; spot-check shapes on first/last layer.
  Check(weights->Layer(0, "self_attn.q_proj.weight")->shape[0] == 4096,
        "layer 0 q_proj rows wrong");
  Check(weights->Layer(35, "mlp.down_proj.weight")->shape[1] == 9728,
        "layer 35 down_proj cols wrong");
  const reranker::TensorView* norm = weights->Find("model.norm.weight");
  Check(norm != nullptr && norm->bytes == 2560 * 2, "final norm bytes wrong");

  // Tied lm_head: row 2152 ("no") is embed_tokens row 2152 and readable.
  const std::byte* row = weights->LmHeadRow(2152);
  Check(row != nullptr, "tied lm_head row for the label id is null");
  Check(row == weights->Find("model.embed_tokens.weight")->data +
                    2152ULL * 2560 * 2,
        "tied lm_head row is not the embedding row");
  volatile std::byte first = row[0];
  (void)first;  // fault the page in; proof the view is live

  const long rss_after_kb = ReadVmKb("VmRSS:");
  std::printf(
      "loaded 398 tensors, %.2f GiB address-mapped; VmRSS %ld KiB -> %ld KiB "
      "(bound 2 GiB)\n",
      static_cast<double>(weights->total_tensor_bytes()) /
          static_cast<double>(gib),
      rss_before_kb, rss_after_kb);
  Check(rss_after_kb > 0 && rss_after_kb < 2LL * 1024 * 1024,
        "VmRSS exceeded 2 GiB after mapping the shards");
}

}  // namespace

int main() {
  TestErrorPaths();
  TestRealCheckpoint();
  std::cout << "PASS qwen3_reranker_loader_test\n";
  return 0;
}
