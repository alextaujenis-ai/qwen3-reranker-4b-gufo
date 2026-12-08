#include "loader.hpp"

#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>

#include <fstream>
#include <sstream>

namespace gufo::qwen3_reranker {
namespace {

constexpr std::uint64_t kHeaderLengthBytes = 8;

std::uint64_t ReadLittleEndian64(const std::byte* bytes) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    value |= static_cast<std::uint64_t>(bytes[i]) << (8U * i);
  }
  return value;
}

struct ExpectedTensor {
  std::string name;
  std::vector<std::uint64_t> shape;
};

/// The full pinned tensor set: 36 layers x 11 tensors plus the embedding and
/// final norm (398 in total). Names and shapes derive from the validated
/// dense config, so a checkpoint that dropped or renamed a tensor fails by
/// that tensor's name.
std::vector<ExpectedTensor> ExpectedTensors(const Qwen3RerankerConfig& config) {
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t q_width =
      static_cast<std::uint64_t>(config.num_attention_heads) * config.head_dim;
  const std::uint64_t kv_width =
      static_cast<std::uint64_t>(config.num_key_value_heads) * config.head_dim;
  std::vector<ExpectedTensor> expected = {
      {"model.embed_tokens.weight", {config.vocab_size, hidden}},
      {"model.norm.weight", {hidden}},
  };
  for (std::uint32_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    expected.insert(
        expected.end(),
        {
            {p + "input_layernorm.weight", {hidden}},
            {p + "mlp.down_proj.weight", {hidden, config.intermediate_size}},
            {p + "mlp.gate_proj.weight", {config.intermediate_size, hidden}},
            {p + "mlp.up_proj.weight", {config.intermediate_size, hidden}},
            {p + "post_attention_layernorm.weight", {hidden}},
            {p + "self_attn.k_norm.weight", {config.head_dim}},
            {p + "self_attn.k_proj.weight", {kv_width, hidden}},
            {p + "self_attn.o_proj.weight", {hidden, q_width}},
            {p + "self_attn.q_norm.weight", {config.head_dim}},
            {p + "self_attn.q_proj.weight", {q_width, hidden}},
            {p + "self_attn.v_proj.weight", {kv_width, hidden}},
        });
  }
  return expected;
}

bool ReadJsonFile(const std::filesystem::path& path, json::Value* out,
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

std::string Describe(const std::vector<std::uint64_t>& shape) {
  std::ostringstream text;
  text << '[';
  for (std::size_t i = 0; i < shape.size(); ++i) {
    text << (i ? "," : "") << shape[i];
  }
  text << ']';
  return text.str();
}

}  // namespace

struct Qwen3RerankerWeights::Shard {
  platform::RawMappedFile mapping;
  ~Shard() { mapping.Close(); }
};

Qwen3RerankerWeights::Qwen3RerankerWeights() = default;
Qwen3RerankerWeights::~Qwen3RerankerWeights() = default;

const TensorView* Qwen3RerankerWeights::Find(std::string_view name) const noexcept {
  const auto at = tensors_.find(std::string(name));
  return at == tensors_.end() ? nullptr : &at->second;
}

const std::byte* Qwen3RerankerWeights::LmHeadRow(
    std::uint32_t token_id) const noexcept {
  const TensorView* embedding = Find("model.embed_tokens.weight");
  if (embedding == nullptr || embedding->rows() == 0 ||
      token_id >= embedding->rows()) {
    return nullptr;
  }
  // Tied word embeddings (config.json tie_word_embeddings=true, validated at
  // config load): the lm_head row for a token is its embedding row.
  const std::size_t row_stride =
      static_cast<std::size_t>(embedding->bytes / embedding->rows());
  return embedding->data + static_cast<std::size_t>(token_id) * row_stride;
}

const TensorView* Qwen3RerankerWeights::Layer(
    std::uint32_t layer, std::string_view suffix) const noexcept {
  return Find("model.layers." + std::to_string(layer) + "." +
              std::string(suffix));
}

std::unique_ptr<Qwen3RerankerWeights> LoadQwen3RerankerWeights(
    const std::filesystem::path& root, const Qwen3RerankerConfig& config,
    std::string* error, bool require_all) {
  json::Value index;
  if (!ReadJsonFile(root / "model.safetensors.index.json", &index, error)) {
    return nullptr;
  }
  const json::Value* weight_map = index.find("weight_map");
  if (weight_map == nullptr || !weight_map->is_object()) {
    if (error) {
      *error = "model.safetensors.index.json has no weight_map object";
    }
    return nullptr;
  }

  // Group the index by shard so each header is parsed exactly once.
  std::unordered_map<std::string, std::vector<std::string>> by_shard;
  for (const auto& [name, shard_value] : weight_map->members()) {
    if (!shard_value.is_string()) {
      if (error) {
        *error = "weight_map entry for " + name + " is not a file name";
      }
      return nullptr;
    }
    by_shard[shard_value.str()].push_back(name);
  }

  std::unordered_map<std::string, std::vector<std::uint64_t>> expected;
  for (const auto& tensor : ExpectedTensors(config)) {
    expected.emplace(tensor.name, tensor.shape);
  }

  auto weights = std::make_unique<Qwen3RerankerWeights>();
  for (const auto& [shard_file, names] : by_shard) {
    auto shard = std::make_shared<Qwen3RerankerWeights::Shard>();
    std::string map_error;
    if (!shard->mapping.Open(root / shard_file, platform::MapHint::kNone,
                             &map_error)) {
      if (error) {
        *error = "cannot map " + shard_file + ": " + map_error;
      }
      return nullptr;
    }
    const auto* base = static_cast<const std::byte*>(shard->mapping.data);
    const std::size_t file_size = shard->mapping.size;
    if (file_size < kHeaderLengthBytes + 1) {
      if (error) {
        *error = shard_file + " is too small to hold a safetensors header";
      }
      return nullptr;
    }
    const std::uint64_t header_size = ReadLittleEndian64(base);
    if (header_size == 0 || header_size > file_size - kHeaderLengthBytes) {
      if (error) {
        *error = "invalid safetensors header length in " + shard_file;
      }
      return nullptr;
    }
    json::Value header;
    try {
      header = json::parse(std::string_view(
          reinterpret_cast<const char*>(base + kHeaderLengthBytes),
          static_cast<std::size_t>(header_size)));
    } catch (const std::exception& failure) {
      if (error) {
        *error = shard_file + ": unparsable safetensors header: " +
                 failure.what();
      }
      return nullptr;
    }
    if (!header.is_object()) {
      if (error) {
        *error = shard_file + ": safetensors header is not an object";
      }
      return nullptr;
    }
    const std::uint64_t payload = kHeaderLengthBytes + header_size;
    for (const auto& name : names) {
      const json::Value* entry = header.find(name);
      if (entry == nullptr) {
        if (error) {
          *error = name + ": the index names it in " + shard_file +
                   " but the shard header does not contain it";
        }
        return nullptr;
      }
      const json::Value* dtype = entry->find("dtype");
      if (dtype == nullptr || !dtype->is_string() || dtype->str() != "BF16") {
        if (error) {
          *error = name + ": dtype must be BF16, got " +
                   (dtype != nullptr && dtype->is_string() ? dtype->str()
                                                           : "nothing");
        }
        return nullptr;
      }
      const json::Value* shape = entry->find("shape");
      if (shape == nullptr || !shape->is_array()) {
        if (error) {
          *error = name + ": safetensors entry has no shape array";
        }
        return nullptr;
      }
      std::vector<std::uint64_t> tensor_shape;
      for (const auto& dim : shape->items()) {
        if (!dim.is_number()) {
          if (error) {
            *error = name + ": non-numeric shape dimension";
          }
          return nullptr;
        }
        tensor_shape.push_back(static_cast<std::uint64_t>(dim.as_double()));
      }
      const auto want = expected.find(name);
      if (want != expected.end() && want->second != tensor_shape) {
        if (error) {
          *error = name + ": shape " + Describe(tensor_shape) +
                   " but the pinned config needs " + Describe(want->second);
        }
        return nullptr;
      }
      const json::Value* offsets = entry->find("data_offsets");
      if (offsets == nullptr || !offsets->is_array() || offsets->size() != 2) {
        if (error) {
          *error = name + ": safetensors entry has no data_offsets pair";
        }
        return nullptr;
      }
      const std::uint64_t begin =
          static_cast<std::uint64_t>(offsets->items()[0].as_double());
      const std::uint64_t end =
          static_cast<std::uint64_t>(offsets->items()[1].as_double());
      if (end < begin || payload + end > file_size) {
        if (error) {
          *error = name + ": data offsets [" + std::to_string(begin) + "," +
                   std::to_string(end) + "] exceed " + shard_file + " size";
        }
        return nullptr;
      }
      TensorView view;
      view.shape = std::move(tensor_shape);
      view.data = base + payload + begin;
      view.bytes = end - begin;
      weights->total_tensor_bytes_ += view.bytes;
      weights->tensors_.emplace(name, std::move(view));
    }
    weights->shards_.push_back(std::move(shard));
  }

  if (require_all) {
    for (const auto& [name, shape] : expected) {
      if (weights->tensors_.find(name) == weights->tensors_.end()) {
        if (error) {
          *error = "missing tensor " + name +
                   " required by the pinned dense config";
        }
        return nullptr;
      }
    }
  }
  return weights;
}

}  // namespace gufo::qwen3_reranker
