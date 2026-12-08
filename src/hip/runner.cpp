// HIP scoring runner for Qwen3-Reranker-4B: one causal forward per document
// pack over the mmap'd BF16 shards, returning the raw (no, yes) logit pair at
// each document's answer position. Probability math belongs to the adapter,
// not to this file.
#include "src/hip/runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/options.hpp>

#include "src/config.hpp"
#include "src/frame.hpp"
#include "src/hip/failure.hpp"
#include "src/hip/portable/ops.hpp"
#include "src/loader.hpp"
#include "src/pack_plan.hpp"
#include "src/tokenizer.hpp"

namespace gufo::qwen3_reranker {
namespace {

using gufo::hip::LaunchBatchedAttention;
using gufo::hip::LaunchBatchedEmbeddingLookup;
using gufo::hip::LaunchBatchedFusedQKNormRoPEKvWrite;
using gufo::hip::LaunchBatchedResidualAdd;
using gufo::hip::LaunchBatchedRMSNorm;
using gufo::hip::LaunchBatchedSwiGLUActivation;
using gufo::hip::LaunchFloatToBfloat16;
using gufo::hip::LaunchGEMV;
using gufo::hip::LaunchHipblasGEMMBF16;
using gufo::hip::LaunchQwenWmmaAttention;
using gufo::hip::LaunchRMSNorm;

constexpr std::size_t kHeadRows = 2;
constexpr std::size_t kUploadStagingBytes = 32ULL << 20;

[[nodiscard]] void* Allocate(std::size_t bytes) {
  void* pointer = nullptr;
  HIP_CHECK(hipMalloc(&pointer, bytes));
  return pointer;
}

/// One device scratch set, sized for the longest sequence run so far.
struct Scratch {
  std::uint32_t* tokens{nullptr};
  float* hidden{nullptr};
  hip_bfloat16* staging{nullptr};  // bf16 activations for the projections
  float* q{nullptr};
  float* k{nullptr};
  float* v{nullptr};
  float* attn{nullptr};
  float* proj{nullptr};
  float* gate{nullptr};
  float* up{nullptr};
  hip_bfloat16* key_cache{nullptr};
  hip_bfloat16* value_cache{nullptr};
  float* final_row{nullptr};
  std::size_t capacity{0};

  void Free() {
    const auto release = [](void* p) {
      if (p != nullptr) {
        gufo::hip::LogCleanupError(hipFree(p));
      }
    };
    release(tokens);
    release(hidden);
    release(staging);
    release(q);
    release(k);
    release(v);
    release(attn);
    release(proj);
    release(gate);
    release(up);
    release(key_cache);
    release(value_cache);
    release(final_row);
    *this = Scratch{};
  }
};

/// Device-resident copies of the tensors one forward multiplies against. The
/// loader hands out pointers into an mmap'd shard, which a kernel cannot
/// dereference, so every projection is uploaded once at Create.
struct LayerWeights {
  const std::byte* q_proj{nullptr};
  const std::byte* k_proj{nullptr};
  const std::byte* v_proj{nullptr};
  const std::byte* o_proj{nullptr};
  const std::byte* gate_proj{nullptr};
  const std::byte* up_proj{nullptr};
  const std::byte* down_proj{nullptr};
};

/// Streams one tensor from the read-only mapping into device memory. The
/// mapping is pageable, so the copy transits a pinned staging buffer; a
/// hipMemcpy straight off the mapping pins it page by page and crawls.
[[nodiscard]] void* UploadTensor(const TensorView& tensor, void* staging) {
  constexpr std::uint64_t staging_bytes = kUploadStagingBytes;
  auto* device = static_cast<std::byte*>(Allocate(tensor.bytes));
  const auto* source = static_cast<const std::byte*>(tensor.data);
  for (std::uint64_t offset = 0; offset < tensor.bytes;
       offset += staging_bytes) {
    const std::uint64_t chunk = std::min(staging_bytes, tensor.bytes - offset);
    std::memcpy(staging, source + offset, chunk);
    HIP_CHECK(
        hipMemcpy(device + offset, staging, chunk, hipMemcpyHostToDevice));
  }
  return device;
}

/// Per-layer norm gains: small BF16 checkpoint vectors converted once to FP32
/// at load, because every norm kernel reads FP32 weights.
struct LayerGains {
  const float* attn_norm{nullptr};
  const float* ffn_norm{nullptr};
  const float* q_norm{nullptr};
  const float* k_norm{nullptr};
};

}  // namespace

class Qwen3RerankerRunner final : public RowScorer {
public:
  Qwen3RerankerRunner(Qwen3RerankerConfig config,
                      std::unique_ptr<Tokenizer> tokenizer,
                      std::unique_ptr<Qwen3RerankerWeights> weights,
                      std::size_t batch_row_budget);
  ~Qwen3RerankerRunner() override;

  /// Frames every row, packs the merged lengths into the single forward the
  /// caller guaranteed fits, and reads each document's raw pair at its own
  /// answer row. Rows from different requests are ordinary documents here: the
  /// pack's row keys give each one its own rope origin and key window, so a
  /// merged batch needs no second isolation mechanism and no kernel change.
  [[nodiscard]] std::vector<RerankLogits> ScoreRows(
      const std::vector<const RerankRow*>& rows, RunnerStatus* status,
      std::string* error) override;

  /// The fused-forward row budget: `--max-batch-tokens` clamped to the scratch
  /// set this device allocated. One home for the number every packer works to -
  /// the adapter's pricing pass and the batch scheduler both read it here.
  [[nodiscard]] std::size_t pack_max_rows() const noexcept override {
    return batch_row_budget_;
  }

  [[nodiscard]] std::size_t frame_tokens() const override {
    return prefix_tokens_.size() + suffix_tokens_.size();
  }

  /// Assembled token count per row (frame + full body, before the cap).
  [[nodiscard]] std::vector<std::size_t> AssembledLengths(
      const std::vector<const RerankRow*>& rows) const override;

  /// Device forwards the most recent `ScoreRows` issued: one per pack of up to
  /// `kRerankPackMaxRows` rows, which is what packing is measured by.
  [[nodiscard]] std::size_t forward_count() const noexcept {
    return forward_count_;
  }

  /// Transformer layers in the loaded checkpoint: one attention launch per
  /// layer per forward, which is what the WMMA launch-count assertion pins.
  [[nodiscard]] std::size_t layer_count() const noexcept {
    return config_.num_hidden_layers;
  }

  [[nodiscard]] bool device_lost() const noexcept override {
    return device_lost_;
  }

  /// Uploads the tensors a forward multiplies against: the tied embedding
  /// matrix and the seven projections of every layer, ~8 GiB in BF16. Missing
  /// or mis-shaped tensors fail the create through `Required`.
  void LoadDeviceWeights();

  /// Loads the gains for every layer and the final norm, in checkpoint order.
  void LoadGains();

private:
  /// Registers a device allocation for release in the destructor.
  [[nodiscard]] void* Own(void* pointer) {
    device_allocations_.push_back(pointer);
    return pointer;
  }

  [[nodiscard]] const std::byte* UploadLayer(std::uint32_t layer,
                                             std::string_view suffix,
                                             std::uint64_t row_count,
                                             void* staging) {
    const std::string name =
        "model.layers." + std::to_string(layer) + "." + std::string(suffix);
    return static_cast<const std::byte*>(
        Own(UploadTensor(*Required(name, row_count), staging)));
  }

  [[nodiscard]] const TensorView* LayerTensor(std::uint32_t layer,
                                              std::string_view suffix,
                                              std::uint64_t row_count) const {
    const std::string name =
        "model.layers." + std::to_string(layer) + "." + std::string(suffix);
    return Required(name, row_count);
  }

  [[nodiscard]] const TensorView* Required(std::string_view name,
                                           std::uint64_t row_count) const {
    const TensorView* tensor = weights_->Find(name);
    if (tensor == nullptr || tensor->rows() != row_count) {
      throw std::runtime_error("qwen3-reranker-4b: missing tensor " +
                               std::string(name));
    }
    return tensor;
  }

  [[nodiscard]] float* UploadGains(const TensorView* tensor);

  /// Grows the scratch to hold `rows` sequence positions; the KV caches stride
  /// on the same capacity, so one growth covers a longer document.
  void EnsureCapacity(std::size_t rows);

  /// One causal forward over a pack of documents. Every row of the pack sees
  /// only its own document's keys, and each document's raw pair is written to
  /// `logits` at its index in the batch.
  void ForwardPack(const RerankPack& pack,
                   const std::vector<std::vector<std::uint32_t>>& sequences,
                   std::vector<RerankLogits>* logits);

  /// Two logits per packed document, grown for the widest pack seen so far.
  void EnsureHeadCapacity(std::size_t documents);

  /// Frame + content, truncated from the right so the answer position stays
  /// the last token.
  [[nodiscard]] std::vector<std::uint32_t> Assemble(
      const std::string& instruction, const std::string& query,
      const std::string& document, std::size_t max_length) const;

  Qwen3RerankerConfig config_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<Qwen3RerankerWeights> weights_;
  std::vector<std::uint32_t> prefix_tokens_;
  std::vector<std::uint32_t> suffix_tokens_;
  std::vector<LayerWeights> layers_;
  std::vector<LayerGains> gains_;
  const std::byte* embedding_{nullptr};
  const float* final_norm_{nullptr};
  std::vector<void*> device_allocations_;
  hip_bfloat16* head_rows_{nullptr};
  float* head_logits_{nullptr};
  std::size_t head_logit_rows_{0};
  std::uint32_t* pack_row_keys_{nullptr};
  // Rows one fused forward holds, from `--max-batch-tokens`. Scratch is sized
  // for kRerankPackMaxRows, so any budget at or below it is representable.
  std::size_t batch_row_budget_{kRerankPackMaxRows};
  std::size_t forward_count_{0};
  Scratch scratch_;
  hipblasHandle_t blas_{nullptr};
  bool device_lost_{false};
  /// One tokenizer, no internal lock. The adapter measures assembled lengths on
  /// the arriving thread while another thread may be assembling a forward, so
  /// encoding is serialized here rather than on the whole scored call.
  mutable std::mutex tokenize_mutex_;
  /// Serializes the device across the whole forward. Every activation buffer
  /// lives in the single `scratch_` set, and `EnsureCapacity` frees and
  /// reallocates it when a longer sequence arrives, so two overlapping forwards
  /// would both overwrite each other's activations and read freed memory. The
  /// host calls `Rerank` concurrently and the capability contract requires the
  /// runner to serialize the device itself, so the lock is taken here rather
  /// than in the caller. Held for the full forward, never across tokenization.
  mutable std::mutex device_mutex_;
};

Qwen3RerankerRunner::Qwen3RerankerRunner(
    Qwen3RerankerConfig config, std::unique_ptr<Tokenizer> tokenizer,
    std::unique_ptr<Qwen3RerankerWeights> weights, std::size_t batch_row_budget)
    : config_(config),
      tokenizer_(std::move(tokenizer)),
      weights_(std::move(weights)),
      batch_row_budget_(batch_row_budget) {
  const std::byte* no_row = weights_->LmHeadRow(kNoTokenId);
  const std::byte* yes_row = weights_->LmHeadRow(kYesTokenId);
  if (no_row == nullptr || yes_row == nullptr) {
    throw std::runtime_error(
        "qwen3-reranker-4b: tied head rows are unavailable");
  }
  std::vector<hip_bfloat16> head(kHeadRows * config_.hidden_size);
  std::memcpy(head.data(), no_row,
              config_.hidden_size * sizeof(hip_bfloat16));
  std::memcpy(head.data() + config_.hidden_size, yes_row,
              config_.hidden_size * sizeof(hip_bfloat16));
  head_rows_ = static_cast<hip_bfloat16*>(
      Own(Allocate(head.size() * sizeof(hip_bfloat16))));
  HIP_CHECK(hipMemcpy(head_rows_, head.data(),
                      head.size() * sizeof(hip_bfloat16),
                      hipMemcpyHostToDevice));
  // One window start per packed row, uploaded once per forward; the pack row
  // budget is fixed, so this is allocated once for the runner's lifetime.
  pack_row_keys_ = static_cast<std::uint32_t*>(Own(
      Allocate(kRerankPackMaxRows * sizeof(std::uint32_t))));
  prefix_tokens_ = tokenizer_->Encode(frame::SystemTurn());
  suffix_tokens_ = tokenizer_->Encode(frame::GenerationTurn(*tokenizer_));
  HIPBLAS_CHECK(hipblasCreate(&blas_));
}

Qwen3RerankerRunner::~Qwen3RerankerRunner() {
  for (void* pointer : device_allocations_) {
    gufo::hip::LogCleanupError(hipFree(pointer));
  }
  if (head_logits_ != nullptr) {
    gufo::hip::LogCleanupError(hipFree(head_logits_));
  }
  scratch_.Free();
  gufo::hip::LogCleanupError(hipblasDestroy(blas_));
}

float* Qwen3RerankerRunner::UploadGains(const TensorView* tensor) {
  const auto count = static_cast<std::size_t>(tensor->rows());
  std::vector<float> host(count);
  // BF16 is the high half of an FP32, so the gain converts by bit shift.
  const auto* bits = reinterpret_cast<const std::uint16_t*>(tensor->data);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t widened = static_cast<std::uint32_t>(bits[i]) << 16;
    std::memcpy(&host[i], &widened, sizeof(host[i]));
  }
  auto* device = static_cast<float*>(Own(Allocate(count * sizeof(float))));
  HIP_CHECK(
      hipMemcpy(device, host.data(), count * sizeof(float), hipMemcpyHostToDevice));
  return device;
}

void Qwen3RerankerRunner::LoadDeviceWeights() {
  void* raw_staging = nullptr;
  HIP_CHECK(hipHostMalloc(&raw_staging, kUploadStagingBytes));
  std::unique_ptr<void, void (*)(void*)> staging(raw_staging, [](void* pointer) {
    gufo::hip::LogCleanupError(hipHostFree(pointer));
  });
  embedding_ = static_cast<const std::byte*>(Own(UploadTensor(
      *Required("model.embed_tokens.weight", config_.vocab_size),
      staging.get())));
  layers_.resize(config_.num_hidden_layers);
  const std::size_t q_width = config_.q_width();
  const std::size_t kv_width = config_.kv_width();
  const std::size_t inter = config_.intermediate_size;
  for (std::uint32_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    LayerWeights& weights = layers_[layer];
    weights.q_proj =
        UploadLayer(layer, "self_attn.q_proj.weight", q_width, staging.get());
    weights.k_proj =
        UploadLayer(layer, "self_attn.k_proj.weight", kv_width, staging.get());
    weights.v_proj =
        UploadLayer(layer, "self_attn.v_proj.weight", kv_width, staging.get());
    weights.o_proj = UploadLayer(layer, "self_attn.o_proj.weight",
                                 config_.hidden_size, staging.get());
    weights.gate_proj =
        UploadLayer(layer, "mlp.gate_proj.weight", inter, staging.get());
    weights.up_proj =
        UploadLayer(layer, "mlp.up_proj.weight", inter, staging.get());
    weights.down_proj = UploadLayer(layer, "mlp.down_proj.weight",
                                    config_.hidden_size, staging.get());
  }
}

void Qwen3RerankerRunner::LoadGains() {
  gains_.resize(config_.num_hidden_layers);
  for (std::uint32_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    gains_[layer].attn_norm = UploadGains(LayerTensor(
        layer, "input_layernorm.weight", config_.hidden_size));
    gains_[layer].ffn_norm = UploadGains(LayerTensor(
        layer, "post_attention_layernorm.weight", config_.hidden_size));
    gains_[layer].q_norm = UploadGains(
        LayerTensor(layer, "self_attn.q_norm.weight", config_.head_dim));
    gains_[layer].k_norm = UploadGains(
        LayerTensor(layer, "self_attn.k_norm.weight", config_.head_dim));
  }
  final_norm_ = UploadGains(
      Required("model.norm.weight", config_.hidden_size));
}

void Qwen3RerankerRunner::EnsureCapacity(std::size_t rows) {
  if (rows <= scratch_.capacity) {
    return;
  }
  scratch_.Free();
  const std::size_t hidden = config_.hidden_size;
  const std::size_t q_width = config_.q_width();
  const std::size_t kv_width = config_.kv_width();
  const std::size_t inter = config_.intermediate_size;
  const std::size_t layers = config_.num_hidden_layers;
  const std::size_t activation = std::max(inter, std::max(q_width, hidden));
  scratch_.capacity = rows;
  scratch_.tokens =
      static_cast<std::uint32_t*>(Allocate(rows * sizeof(std::uint32_t)));
  scratch_.hidden = static_cast<float*>(Allocate(rows * hidden * sizeof(float)));
  scratch_.proj = static_cast<float*>(Allocate(rows * hidden * sizeof(float)));
  scratch_.staging = static_cast<hip_bfloat16*>(
      Allocate(rows * activation * sizeof(hip_bfloat16)));
  scratch_.q = static_cast<float*>(Allocate(rows * q_width * sizeof(float)));
  scratch_.attn = static_cast<float*>(Allocate(rows * q_width * sizeof(float)));
  scratch_.k = static_cast<float*>(Allocate(rows * kv_width * sizeof(float)));
  scratch_.v = static_cast<float*>(Allocate(rows * kv_width * sizeof(float)));
  scratch_.gate = static_cast<float*>(Allocate(rows * inter * sizeof(float)));
  scratch_.up = static_cast<float*>(Allocate(rows * inter * sizeof(float)));
  scratch_.key_cache = static_cast<hip_bfloat16*>(Allocate(
      layers * rows * kv_width * sizeof(hip_bfloat16)));
  scratch_.value_cache = static_cast<hip_bfloat16*>(Allocate(
      layers * rows * kv_width * sizeof(hip_bfloat16)));
  scratch_.final_row = static_cast<float*>(Allocate(hidden * sizeof(float)));
}

std::vector<std::uint32_t> Qwen3RerankerRunner::Assemble(
    const std::string& instruction, const std::string& query,
    const std::string& document, std::size_t max_length) const {
  std::vector<std::uint32_t> body =
      tokenizer_->Encode(frame::ContentSlot(instruction, query, document));
  const std::size_t fixed_frame = frame_tokens();
  body.resize(KeptBodyTokens(body.size(), fixed_frame, max_length));
  std::vector<std::uint32_t> tokens;
  tokens.reserve(fixed_frame + body.size());
  tokens.insert(tokens.end(), prefix_tokens_.begin(), prefix_tokens_.end());
  tokens.insert(tokens.end(), body.begin(), body.end());
  tokens.insert(tokens.end(), suffix_tokens_.begin(), suffix_tokens_.end());
  return tokens;
}

std::vector<std::size_t> Qwen3RerankerRunner::AssembledLengths(
    const std::vector<const RerankRow*>& rows) const {
  const std::lock_guard tokenize(tokenize_mutex_);
  std::vector<std::size_t> lengths;
  lengths.reserve(rows.size());
  for (const RerankRow* row : rows) {
    const std::size_t body =
        tokenizer_
            ->Encode(frame::ContentSlot(row->instruction, row->query, row->text))
            .size();
    lengths.push_back(frame_tokens() + body);
  }
  return lengths;
}

void Qwen3RerankerRunner::EnsureHeadCapacity(std::size_t documents) {
  if (documents <= head_logit_rows_) {
    return;
  }
  if (head_logits_ != nullptr) {
    gufo::hip::LogCleanupError(hipFree(head_logits_));
  }
  head_logit_rows_ = documents;
  head_logits_ = static_cast<float*>(Allocate(2 * documents * sizeof(float)));
}

void Qwen3RerankerRunner::ForwardPack(
    const RerankPack& pack,
    const std::vector<std::vector<std::uint32_t>>& sequences,
    std::vector<RerankLogits>* logits) {
  // One forward at a time: `scratch_`, `pack_row_keys_` and `head_logits_` are
  // shared by every forward and `EnsureCapacity` may reallocate them, so an
  // unguarded concurrent forward corrupts scores and can fault the device.
  const std::lock_guard<std::mutex> device(device_mutex_);
  const std::size_t real_rows = pack.rows();
  // Rows the forward actually runs: the pack padded up the shape ladder so the
  // hipBLASLt (batch, M, K) plan repeats instead of resolving on every fused
  // batch. A padding row carries token 0 and a row key of its own index, so it
  // attends to exactly one key and its activations are read by nothing - and
  // because a row's window only ever reaches backwards, no real row can see a
  // row appended after it. `answer_row` and the scatter below stay on the real
  // rows, so a padded row cannot reach a score.
  const std::size_t rows = QuantizedPackRows(real_rows, batch_row_budget_);
  const std::size_t hidden = config_.hidden_size;
  const std::size_t q_width = config_.q_width();
  const std::size_t kv_width = config_.kv_width();
  const std::size_t inter = config_.intermediate_size;
  const float eps = static_cast<float>(config_.rms_norm_eps);
  EnsureCapacity(rows);
  // The KV caches stride on the scratch capacity, which every forward writes
  // and reads inside, so no document can address a row outside the buffer.
  const auto context = static_cast<std::uint32_t>(scratch_.capacity);

  std::vector<std::uint32_t> packed_tokens;
  packed_tokens.reserve(rows);
  for (std::size_t index : pack.documents) {
    const std::vector<std::uint32_t>& tokens = sequences[index];
    packed_tokens.insert(packed_tokens.end(), tokens.begin(), tokens.end());
  }
  std::vector<std::uint32_t> padded_keys;
  const std::uint32_t* row_keys = pack.row_key_begin.data();
  if (rows != real_rows) {
    packed_tokens.resize(rows, 0);
    padded_keys = pack.row_key_begin;
    for (std::size_t row = real_rows; row < rows; ++row) {
      padded_keys.push_back(static_cast<std::uint32_t>(row));
    }
    row_keys = padded_keys.data();
  }
  HIP_CHECK(hipMemcpy(scratch_.tokens, packed_tokens.data(),
                      rows * sizeof(std::uint32_t), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(pack_row_keys_, row_keys,
                      rows * sizeof(std::uint32_t), hipMemcpyHostToDevice));
  ++forward_count_;
  LaunchBatchedEmbeddingLookup(embedding_, core::GgmlType::kBF16,
                               scratch_.tokens, scratch_.hidden, rows, hidden,
                               nullptr);

  for (std::uint32_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const LayerGains& gains = gains_[layer];
    const LayerWeights& weights = layers_[layer];
    // The FP32 norm row is dead here: every projection below reads the BF16
    // staging copy, so the norm writes only that (rows * hidden * 4 bytes per
    // layer of store traffic that was read by nothing).
    LaunchBatchedRMSNorm(scratch_.hidden, gains.attn_norm, nullptr,
                         scratch_.staging, rows, hidden, eps, nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.q_proj, scratch_.staging, scratch_.q,
                          rows, q_width, hidden, nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.k_proj, scratch_.staging, scratch_.k,
                          rows, kv_width, hidden, nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.v_proj, scratch_.staging, scratch_.v,
                          rows, kv_width, hidden, nullptr);
    // `pack_row_keys_` subtracts each document's first packed row, so every
    // document's rope positions start at zero while the KV row stays absolute.
    LaunchBatchedFusedQKNormRoPEKvWrite(
        scratch_.q, scratch_.k, scratch_.v, gains.q_norm, gains.k_norm,
        scratch_.q, scratch_.k, nullptr, nullptr, scratch_.key_cache,
        scratch_.value_cache, layer, 0, rows, context,
        config_.num_attention_heads, config_.num_key_value_heads,
        config_.head_dim, config_.head_dim,
        static_cast<float>(config_.rope_theta), eps, nullptr, nullptr,
        pack_row_keys_);
    // Matrix cores first. The WMMA tile is instantiated for exactly the head
    // geometries on the policy shape table and reads the FP16 KV cache the
    // fused kernel above already wrote, so it needs no pack step; the
    // per-document key window travels in the same pack_row_keys_ array the
    // scalar kernel uses. Any geometry without an instantiation returns false
    // and the scalar kernel below answers it.
    if (!LaunchQwenWmmaAttention(
            scratch_.q, scratch_.k, scratch_.v, nullptr, nullptr, nullptr,
            scratch_.key_cache, scratch_.value_cache, scratch_.attn, layer, 0,
            rows, context, config_.num_attention_heads,
            config_.num_key_value_heads, config_.head_dim, nullptr, nullptr, 0,
            /*skip_kv_write=*/true, {}, {}, 0, pack_row_keys_)) {
      LaunchBatchedAttention(
          scratch_.q, scratch_.k, scratch_.v, nullptr, nullptr, nullptr,
          scratch_.key_cache, scratch_.value_cache, scratch_.attn, layer, 0,
          rows, context, config_.num_attention_heads,
          config_.num_key_value_heads, config_.head_dim, nullptr,
          /*skip_kv_write=*/true, nullptr, pack_row_keys_, pack.max_window);
    }
    LaunchFloatToBfloat16(scratch_.attn, scratch_.staging, rows * q_width,
                          nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.o_proj, scratch_.staging,
                          scratch_.proj, rows, hidden, q_width, nullptr);
    LaunchBatchedResidualAdd(scratch_.hidden, scratch_.proj, scratch_.hidden,
                             rows, hidden, nullptr);

    LaunchBatchedRMSNorm(scratch_.hidden, gains.ffn_norm, nullptr,
                         scratch_.staging, rows, hidden, eps, nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.gate_proj, scratch_.staging,
                          scratch_.gate, rows, inter, hidden, nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.up_proj, scratch_.staging, scratch_.up,
                          rows, inter, hidden, nullptr);
    LaunchBatchedSwiGLUActivation(scratch_.gate, scratch_.up, nullptr,
                                  scratch_.staging, rows * inter, nullptr);
    LaunchHipblasGEMMBF16(blas_, weights.down_proj, scratch_.staging,
                          scratch_.proj, rows, hidden, inter, nullptr);
    LaunchBatchedResidualAdd(scratch_.hidden, scratch_.proj, scratch_.hidden,
                             rows, hidden, nullptr);
  }

  // Each document answers from its own last row through the same final norm
  // and the same two tied head rows an unpacked forward uses, so the head math
  // is unchanged; one device-to-host copy carries the whole pack.
  EnsureHeadCapacity(pack.documents.size());
  std::vector<float> pairs(2 * pack.documents.size());
  for (std::size_t slot = 0; slot < pack.documents.size(); ++slot) {
    LaunchRMSNorm(scratch_.hidden + pack.answer_row[slot] * hidden, final_norm_,
                  scratch_.final_row, hidden, eps, nullptr);
    LaunchGEMV(head_rows_, core::GgmlType::kBF16, scratch_.final_row,
               head_logits_ + 2 * slot, 1, hidden, nullptr);
    LaunchGEMV(head_rows_ + hidden, core::GgmlType::kBF16, scratch_.final_row,
               head_logits_ + 2 * slot + 1, 1, hidden, nullptr);
  }
  HIP_CHECK(hipMemcpy(pairs.data(), head_logits_,
                      pairs.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (std::size_t slot = 0; slot < pack.documents.size(); ++slot) {
    (*logits)[pack.documents[slot]] =
        RerankLogits{.no = pairs[2 * slot], .yes = pairs[2 * slot + 1]};
  }
}

std::vector<RerankLogits> Qwen3RerankerRunner::ScoreRows(
    const std::vector<const RerankRow*>& rows, RunnerStatus* status,
    std::string* error) {
  std::vector<RerankLogits> logits(rows.size());
  forward_count_ = 0;
  try {
    // Frame every row, then run the one forward the adapter priced. The planner
    // is reused as the contract check: rows that overflow the pack budget come
    // back as more than one pack, which means the caller skipped its pricing
    // pass, and that is a server-side fault rather than something to score.
    std::vector<std::vector<std::uint32_t>> sequences;
    std::vector<std::size_t> lengths;
    {
      const std::lock_guard tokenize(tokenize_mutex_);
      sequences.reserve(rows.size());
      lengths.reserve(rows.size());
      for (const RerankRow* row : rows) {
        sequences.push_back(Assemble(row->instruction, row->query, row->text,
                                     row->max_length));
        lengths.push_back(sequences.back().size());
      }
    }
    const std::vector<RerankPack> packs =
        PlanRerankPacks(lengths, batch_row_budget_);
    if (packs.size() != 1) {
      throw std::invalid_argument(
          "qwen3-reranker-4b: ScoreRows got " + std::to_string(rows.size()) +
          " rows spanning " + std::to_string(packs.size()) +
          " forwards; the caller packs one forward per call");
    }
    ForwardPack(packs.front(), sequences, &logits);
  } catch (const std::exception& failure) {
    // Only a checked device call ends the device. A tokenizer, shape, or
    // capacity failure is this request's problem: it answers 500 with the
    // runner's own text and the next request is served normally, so one bad
    // client can never turn the endpoint into 503-until-restart.
    if (ClassifyRerankFailure(failure) == RerankFailureClass::kDeviceLost) {
      device_lost_ = true;
      if (status != nullptr) {
        *status = RunnerStatus::kDeviceLost;
      }
    } else if (status != nullptr) {
      *status = RunnerStatus::kFailed;
    }
    if (error != nullptr) {
      *error = failure.what();
    }
    return {};
  }
  if (status != nullptr) {
    *status = RunnerStatus::kOk;
  }
  return logits;
}

std::size_t RerankForwardCount(const RowScorer& scorer) {
  const auto* runner = dynamic_cast<const Qwen3RerankerRunner*>(&scorer);
  return runner == nullptr ? 0 : runner->forward_count();
}

std::size_t RerankLayerCount(const RowScorer& scorer) {
  const auto* runner = dynamic_cast<const Qwen3RerankerRunner*>(&scorer);
  return runner == nullptr ? 0 : runner->layer_count();
}

std::unique_ptr<RowScorer> MakeQwen3RerankerScorer(
    const std::filesystem::path& model_root,
    const gufo::ext::ParsedOptions& provider_options, std::string* error) {
  // Cold setting, read once here: it bounds how many documents share one weight
  // read, so it is fixed for the lifetime of the runner.
  const std::int64_t* requested = gufo::ext::FindOption<std::int64_t>(
      provider_options, "--max-batch-tokens");
  const std::size_t batch_row_budget = ClampBatchTokens(
      requested == nullptr ? 0 : *requested, kRerankPackMaxRows);
  try {
    Qwen3RerankerConfig config;
    if (!LoadQwen3RerankerConfig(model_root, &config, error)) {
      return nullptr;
    }
    std::unique_ptr<Tokenizer> tokenizer = Tokenizer::Load(model_root, error);
    if (tokenizer == nullptr) {
      return nullptr;
    }
    std::string load_error;
    std::unique_ptr<Qwen3RerankerWeights> weights =
        LoadQwen3RerankerWeights(model_root, config, &load_error);
    if (weights == nullptr) {
      if (error != nullptr) {
        *error = "qwen3-reranker-4b: " + load_error;
      }
      return nullptr;
    }
    auto runner = std::make_unique<Qwen3RerankerRunner>(
        config, std::move(tokenizer), std::move(weights), batch_row_budget);
    runner->LoadDeviceWeights();
    runner->LoadGains();
    return runner;
  } catch (const std::exception& failure) {
    if (error != nullptr) {
      *error = std::string("qwen3-reranker-4b: ") + failure.what();
    }
    return nullptr;
  }
}

}  // namespace gufo::qwen3_reranker

#endif  // defined(ENGINE_ENABLE_HIP)
