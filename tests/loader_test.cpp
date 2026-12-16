// HTN 1.4.2: safetensors indexing over the pinned checkpoint. Error paths
// run anywhere on tiny real-format fixtures written below; the 398-tensor
// sweep and the VmRSS bound run against the checkpoint directory named by
// GUFO_QWEN3_RERANKER_DIR (skipped with 77 when absent - on the Strix Halo host that is
// /opt/models/gufo/qwen3-reranker-4b).
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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

// --- shard names stay inside the model directory -----------------------------

// Every case here is a name the loader would otherwise join onto the model
// root, so the escaping shard is a real file: without the guard the load
// succeeds and the case fails.
void TestShardPathGuards() {
  const auto scratch = fs::temp_directory_path();
  const auto root = scratch / "qwen3_reranker_loader_paths";
  fs::remove_all(root);
  const auto config = PinnedConfig();
  std::string error;

  const std::string norm_header =
      R"json({"model.norm.weight":{"dtype":"BF16","shape":[2560],
        "data_offsets":[0,5120]}})json";
  fs::create_directories(root / "sub");
  Write(root / "s.safetensors", Shard(norm_header, 5120));
  Write(root / "sub" / "s.safetensors", Shard(norm_header, 5120));

  // Reachable only through a name that leaves `root`.
  const fs::path escape = scratch / "qwen3_reranker_loader_escape.safetensors";
  Write(escape, Shard(norm_header, 5120));

  const auto index_for = [&](const std::string& shard_name) {
    Write(root / "model.safetensors.index.json",
          R"json({"weight_map":{"model.norm.weight":")json" + shard_name +
              R"json("}})json");
  };

  // Plain relative names - including one in a subdirectory - still load.
  for (const std::string& name : {std::string("s.safetensors"),
                                  std::string("sub/s.safetensors")}) {
    index_for(name);
    auto weights =
        reranker::LoadQwen3RerankerWeights(root, config, &error, false);
    Check(weights != nullptr && weights->tensor_count() == 1,
          ("refused a relative shard name: " + name + " - " + error).c_str());
  }

  const std::vector<std::string> escaping = {
      "../" + escape.filename().string(),   // parent of the model dir
      escape.string(),                      // absolute path
      "sub/../../" + escape.filename().string(),  // escape mid-name
      "..",                                 // the directory itself
      "sub/../..",                          // escape with a trailing component
  };
  for (const std::string& name : escaping) {
    index_for(name);
    auto weights =
        reranker::LoadQwen3RerankerWeights(root, config, &error, false);
    Check(weights == nullptr &&
              error.find("outside the model directory") != std::string::npos &&
              error.find(name) != std::string::npos,
          ("escaping shard name accepted: " + name).c_str());
    std::cout << "expected rejection: " << error << '\n';
  }
  fs::remove_all(root);
  fs::remove(escape);
  std::cout << "PASS qwen3_reranker_loader_test shard-path guards\n";
}

// --- tensor bytes must match shape x 2, and offsets must not overflow --------

void TestTensorLengthGuards() {
  const auto root = fs::temp_directory_path() / "qwen3_reranker_loader_lengths";
  fs::remove_all(root);
  const auto config = PinnedConfig();
  std::string error;

  // One tensor named `tensor`, whose header entry text is `entry`, in a shard
  // whose data section is `payload` bytes long.
  const auto load_one = [&](const std::string& tensor, const std::string& entry,
                            std::size_t payload) {
    Write(root / "model.safetensors.index.json",
          "{\"weight_map\":{\"" + tensor + "\":\"s.safetensors\"}}");
    const std::string header = "{\"" + tensor + "\":" + entry + "}";
    Write(root / "s.safetensors", Shard(header, payload));
    return reranker::LoadQwen3RerankerWeights(root, config, &error, false);
  };
  const auto rejects = [&](const std::string& tensor, const std::string& entry,
                           std::size_t payload, const char* needle,
                           const char* message) {
    auto weights = load_one(tensor, entry, payload);
    Check(weights == nullptr && error.find(needle) != std::string::npos,
          message);
    std::cout << "expected rejection: " << error << '\n';
  };

  // Two bytes short of its own shape: the view would read past the mapping.
  rejects("model.norm.weight",
          R"json({"dtype":"BF16","shape":[2560],"data_offsets":[0,5118]})json",
          5118, "requires exactly 5120", "short tensor accepted");

  // Empty coverage for a non-empty shape.
  rejects("model.norm.weight",
          R"json({"dtype":"BF16","shape":[2560],"data_offsets":[0,0]})json",
          0, "requires exactly 5120", "zero-length tensor accepted");

  // Two bytes long: the contract is exact in both directions.
  rejects("model.norm.weight",
          R"json({"dtype":"BF16","shape":[2560],"data_offsets":[0,5122]})json",
          5122, "requires exactly 5120", "over-long tensor accepted");

  // A fractional offset is not a byte position.
  rejects("model.norm.weight",
          R"json({"dtype":"BF16","shape":[2560],"data_offsets":[0,5120.5]})json",
          5120, "exceed", "fractional offset accepted");

  // A shape dimension past the sanity cap, and a negative one that must not
  // wrap into a huge extent.
  rejects("model.norm.weight",
          R"json({"dtype":"BF16","shape":[4000000000],"data_offsets":[0,2]})json",
          2, "between 0 and 1000000000", "out-of-cap dimension accepted");
  rejects("model.norm.weight",
          R"json({"dtype":"BF16","shape":[-1],"data_offsets":[0,2]})json",
          2, "between 0 and 1000000000", "negative dimension accepted");

  // Dimensions whose product overflows 64-bit byte arithmetic. The name is not
  // one the pinned config implies, so only the length check can catch it.
  rejects("extra.overflow.weight",
          R"json({"dtype":"BF16","shape":[1000000000,1000000000,1000000000],
             "data_offsets":[0,2]})json",
          2, "overflows 64-bit arithmetic", "overflowing shape accepted");

  // An offset end that wraps `payload + end` past 2^64. The header is padded
  // past 2040 bytes so the sum really does roll over: the pre-fix bound
  // `payload + end > file_size` then compares a wrapped value, accepts, and
  // hands out a tensor claiming 2^64 - 2048 bytes.
  {
    const std::string entry =
        R"json({"dtype":"BF16","shape":[2560],
             "data_offsets":[0,18446744073709549568]})json";
    const std::string header =
        "{ " + std::string(4096, ' ') + "\"model.norm.weight\":" + entry + "}";
    Write(root / "model.safetensors.index.json",
          R"json({"weight_map":{"model.norm.weight":"s.safetensors"}})json");
    Write(root / "s.safetensors", Shard(header, 5120));
    auto weights =
        reranker::LoadQwen3RerankerWeights(root, config, &error, false);
    // Only "not accepted" is asserted: the load must refuse the file, whatever
    // the header parse reports.
    Check(weights == nullptr, "wrapping data offset accepted");
    std::cout << "expected rejection: " << error << '\n';
  }

  // Positive controls: the pinned tensor at exactly shape x 2, and a tensor the
  // config does not pin, both load with the right views.
  auto norm = load_one("model.norm.weight",
                       R"json({"dtype":"BF16","shape":[2560],
                          "data_offsets":[0,5120]})json",
                       5120);
  Check(norm != nullptr,
        ("exact-length pinned tensor refused: " + error).c_str());
  Check(norm->tensor_count() == 1 && norm->total_tensor_bytes() == 5120 &&
            norm->Find("model.norm.weight")->bytes == 5120,
        "exact-length pinned tensor located wrong");

  auto extra = load_one("extra.mlp.weight",
                        R"json({"dtype":"BF16","shape":[4,4],
                           "data_offsets":[0,32]})json",
                        32);
  Check(extra != nullptr,
        ("exact-length unpinned tensor refused: " + error).c_str());
  const reranker::TensorView* view = extra->Find("extra.mlp.weight");
  Check(view != nullptr && view->bytes == 32 && view->shape.size() == 2,
        "exact-length unpinned tensor located wrong");
  volatile std::byte last = view->data[31];
  (void)last;  // the last byte of the tensor is inside the mapping
  fs::remove_all(root);
  std::cout << "PASS qwen3_reranker_loader_test tensor-length guards\n";
}

// --- gated: the real checkpoint ----------------------------------------------

void TestRealCheckpoint() {
  const char* dir = std::getenv("GUFO_QWEN3_RERANKER_DIR");
  const fs::path root = dir != nullptr && *dir != '\0'
                            ? fs::path(dir)
                            : fs::path("/opt/models/gufo/qwen3-reranker-4b");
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
  // The guard suites run first and print their own PASS line: on a box with no
  // checkpoint TestRealCheckpoint exits 77 (ctest skip), so ordering them after
  // it would hide their result, and a broken guard exits 1 (a real failure)
  // whether or not the checkpoint is present.
  TestShardPathGuards();
  TestTensorLengthGuards();
  TestErrorPaths();
  TestRealCheckpoint();
  std::cout << "PASS qwen3_reranker_loader_test\n";
  return 0;
}
