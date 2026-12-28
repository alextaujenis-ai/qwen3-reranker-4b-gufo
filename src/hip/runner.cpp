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
#include <cstdio>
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
#include "src/hip/kernels/ops.hpp"
#include "src/hip/portable/launch_thunks.hpp"
#include "src/hip/tuned_gemm.hpp"
#include "src/hip/weight_pitch.hpp"
#include "src/loader.hpp"
#include "src/pack_plan.hpp"
#include "src/tokenizer.hpp"

namespace gufo::qwen3_reranker {
namespace {

// The two launches this extension still takes from the host are forwarded by
// its own device TU (`src/hip/portable/launch_thunks.hip`), which includes the
// public qwen kernel headers under hipcc and re-exports each call, because
// those headers also define device code a host compiler here cannot parse.
// The stock hipBLAS projection entry point is no longer among them: this file
// calls `hipblasGemmEx` itself, because the pitched weight upload gives A a
// row stride the core thunk's baked-in lda = k would read as wrong data.
using gufo::qwen3_reranker::hip::LaunchBatchedEmbeddingLookup;
using gufo::qwen3_reranker::hip::LaunchGEMV;

// Everything else the reranker launches is compiled into this extension from
// src/hip/kernels and lives in namespace gufo::qwen3_reranker::hip, aliased
// here: the packed-document attention trio and the five launches ported from
// gufo v0.43.0 (`b4ffa663`) - norm.hip, prefill_norm.hip, prefill_residual.hip,
// prefill_swiglu.hip, prefill_gemm.hip. The namespace keeps these definitions
// from ever colliding with the host's same-named `gufo::hip` exports.
namespace rr = gufo::qwen3_reranker::hip;
using rr::LaunchBatchedResidualAdd;
using rr::LaunchBatchedRMSNorm;
using rr::LaunchBatchedSwiGLUActivation;
using rr::LaunchFloatToBfloat16;
using rr::LaunchRMSNorm;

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

/// Streams one tensor from the read-only mapping into device memory, flat.
/// The mapping is pageable, so the copy transits a pinned staging buffer; a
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

/// Streams one projection tensor into a device buffer pitched at `ld_elems`
/// elements per row: rows copy verbatim at the wider stride and the padding
/// is zeroed once up front, the in-tree recipe at gufo v0.43.0 (engine.cpp
/// `put_pitched` :266-275 over `UploadRows` :179-186). The copy rides the same
/// pinned staging as the flat upload, chunked by whole rows, and each chunk
/// synchronizes before the staging is overwritten — the in-tree pageable-
/// memory caveat applies to a recycled staging buffer whatever its memory
/// type.
[[nodiscard]] void* UploadTensorPitched(const TensorView& tensor,
                                        void* staging,
                                        std::size_t ld_elems) {
  const std::uint64_t rows = tensor.rows();
  // BF16: the row width in elements is half the row bytes.
  const std::uint64_t k = tensor.bytes / (2 * rows);
  const std::uint64_t row_bytes = k * 2;
  const std::uint64_t pitch_bytes = ld_elems * 2;
  auto* device = static_cast<std::byte*>(Allocate(rows * pitch_bytes));
  HIP_CHECK(hipMemset(device, 0, rows * pitch_bytes));
  const auto* source = static_cast<const std::byte*>(tensor.data);
  const std::uint64_t rows_per_chunk = kUploadStagingBytes / row_bytes;
  for (std::uint64_t row0 = 0; row0 < rows; row0 += rows_per_chunk) {
    const std::uint64_t count = std::min(rows_per_chunk, rows - row0);
    std::memcpy(staging, source + row0 * row_bytes, count * row_bytes);
    HIP_CHECK(hipMemcpy2D(device + row0 * pitch_bytes, pitch_bytes, staging,
                          row_bytes, row_bytes, count, hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());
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

  /// Cumulative WMMA attention launches across every forward this runner has
  /// run. The matrix-core and scalar routes answer within the same tolerance, so
  /// this count -- not a score -- is what says which one served: a forward that
  /// scored documents with zero launches went through the scalar fallback. It is
  /// also the removal proof for the matrix-core route.
  [[nodiscard]] std::uint64_t wmma_launches() const noexcept {
    return wmma_launches_;
  }

  /// Route telemetry for the test that asserts the packed projections went
  /// through the tuned route; the removal proof fails on this accessor.
  [[nodiscard]] const TunedProjectionGemm& tuned_gemm() const noexcept {
    return *tuned_;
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
  /// Reports the attention route one forward took, derived from the WMMA launch
  /// counter across that forward and never from a constant. One `gufo.dispatch`
  /// line on every route change in either direction -- the same channel and
  /// key=value shape as the hipBLASLt telemetry in `tuned_gemm.cpp` -- so a
  /// silent fallback to the scalar kernel is a line in the log rather than an
  /// absent one.
  void ReportAttentionRoute(std::uint64_t launches_before, std::size_t rows);

  /// Registers a device allocation for release in the destructor.
  [[nodiscard]] void* Own(void* pointer) {
    device_allocations_.push_back(pointer);
    return pointer;
  }

  /// Uploads one projection weight pitched at `WeightPitch(k)` elements per
  /// row; `k` is the input dim, `row_count` the output dim.
  [[nodiscard]] const std::byte* UploadLayer(std::uint32_t layer,
                                             std::string_view suffix,
                                             std::uint64_t row_count,
                                             std::size_t k, void* staging) {
    const std::string name =
        "model.layers." + std::to_string(layer) + "." + std::string(suffix);
    return static_cast<const std::byte*>(Own(UploadTensorPitched(
        *Required(name, row_count), staging, WeightPitch(k))));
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

  /// One packed projection GEMM: the extension-owned tuned route takes the
  /// shapes the arena policy admits, and everything it declines — below the
  /// boundary, refused by the library, a wedged enqueue, a null operand —
  /// runs on this file's hipBLAS leg, which owns Y either way. Both legs
  /// address the weights at `WeightPitch(k)`.
  void LaunchProjection(const void* a_bf16, const void* x_bf16, float* y,
                        std::size_t rows, std::size_t m, std::size_t k);

  /// The o_proj/down_proj legs: the residual add rides inside the tuned
  /// hipBLASLt epilogue (C = `hidden` with beta = 1, D = `hidden` — the
  /// fp32 epilogue add is bit-identical to the separate add, probed on
  /// gfx1151). When the tuned route declines, this is exactly the old two
  /// calls: hipBLAS writes the scratch at beta = 0, the scalar kernel adds
  /// it into `hidden`.
  void LaunchProjectionResidual(const void* a_bf16, const void* x_bf16,
                                float* hidden, float* scratch,
                                std::size_t rows, std::size_t m, std::size_t k);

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
  // Per-row shared-prefix interval ends for a deduped pack, allocated beside
  // `pack_row_keys_`; a pack that does not dedup never uploads or reads it.
  std::uint32_t* pack_row_prefixes_{nullptr};
  // Per-row shared-prefix interval starts, the second half of the same
  // descriptor: a pack hoists one head per query group, so an interval no
  // longer starts at row 0. Uploaded and read under the same discipline as
  // `pack_row_prefixes_`.
  std::uint32_t* pack_row_prefix_begins_{nullptr};
  // Rows one fused forward holds, from `--max-batch-tokens`. Scratch is sized
  // for kRerankPackMaxRows, so any budget at or below it is representable.
  std::size_t batch_row_budget_{kRerankPackMaxRows};
  std::size_t forward_count_{0};
  // Forwards since the runner was created, which is what the route telemetry's
  // restatement cadence counts (`forward_count_` restarts every request).
  std::size_t forwards_total_{0};
  std::uint64_t wmma_launches_{0};
  // Restatement cadence for the attention route line while the route holds.
  static constexpr std::size_t kAttentionTelemetryEveryForwards{64};
  // -1 until the first forward reports, then 1 for the matrix-core route and 0
  // for the scalar fallback.
  int attention_route_state_{-1};
  // Rows of the last reported forward, so a pack that changes size restates the
  // route line instead of waiting out the restatement cadence.
  std::size_t attention_rows_state_{0};
  Scratch scratch_;
  hipblasHandle_t blas_{nullptr};
  /// The extension's own hipBLASLt instance, plans, and (m, k) memo. Created
  /// with the runner and destroyed with it, while the HIP context is alive —
  /// the lifetime the host branch gives its own arena instance.
  std::unique_ptr<TunedProjectionGemm> tuned_;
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
  pack_row_prefixes_ = static_cast<std::uint32_t*>(Own(
      Allocate(kRerankPackMaxRows * sizeof(std::uint32_t))));
  pack_row_prefix_begins_ = static_cast<std::uint32_t*>(Own(
      Allocate(kRerankPackMaxRows * sizeof(std::uint32_t))));
  prefix_tokens_ = tokenizer_->Encode(frame::SystemTurn());
  suffix_tokens_ = tokenizer_->Encode(frame::GenerationTurn(*tokenizer_));
  HIPBLAS_CHECK(hipblasCreate(&blas_));
  tuned_ = std::make_unique<TunedProjectionGemm>();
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
  const std::size_t hidden = config_.hidden_size;
  const std::size_t q_width = config_.q_width();
  const std::size_t kv_width = config_.kv_width();
  const std::size_t inter = config_.intermediate_size;
  for (std::uint32_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    LayerWeights& weights = layers_[layer];
    // The trailing `k` is the input dim whose rows get the pitch; the count
    // before it is the output dim (rows).
    weights.q_proj = UploadLayer(layer, "self_attn.q_proj.weight", q_width,
                                 hidden, staging.get());
    weights.k_proj = UploadLayer(layer, "self_attn.k_proj.weight", kv_width,
                                 hidden, staging.get());
    weights.v_proj = UploadLayer(layer, "self_attn.v_proj.weight", kv_width,
                                 hidden, staging.get());
    weights.o_proj = UploadLayer(layer, "self_attn.o_proj.weight", hidden,
                                 q_width, staging.get());
    weights.gate_proj = UploadLayer(layer, "mlp.gate_proj.weight", inter,
                                    hidden, staging.get());
    weights.up_proj =
        UploadLayer(layer, "mlp.up_proj.weight", inter, hidden, staging.get());
    weights.down_proj = UploadLayer(layer, "mlp.down_proj.weight", hidden,
                                    inter, staging.get());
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
  // Request text through the text door: a control-token spelling in the
  // instruction, query or document stays text, so the frame below is the only
  // one in the stream. AssembledLengths prices the same door.
  std::vector<std::uint32_t> body =
      tokenizer_->EncodeText(frame::ContentSlot(instruction, query, document));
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
    // The same door as Assemble, so the length the packer and the truncation
    // cap are priced with is the length the device stream carries.
    const std::size_t body =
        tokenizer_->EncodeText(
            frame::ContentSlot(row->instruction, row->query, row->text))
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

namespace {

/// The stock hipBLAS projection leg for pitched weights, mirroring core's
/// `LaunchHipblasGEMMBF16` (gufo v0.43.0 hipblas_gemm.hip:88-101) except for
/// lda: the weights upload at `lda` elements per row, and the core thunk's
/// baked lda = K would read wrong data over a pitched buffer. The null-operand
/// refusal contract is kept whole: a null operand is a rejected request, not a
/// lost device, so it throws the same failure type core's checked macros
/// throw, and Y is left unwritten.
void LaunchHipblasGEMMBF16Pitched(hipblasHandle_t handle, const void* a_bf16,
                                  const void* x_bf16, float* y,
                                  std::size_t batch_size, std::size_t m,
                                  std::size_t k, std::size_t lda) {
  if (batch_size == 0 || m == 0 || k == 0) {
    return;
  }
  if (a_bf16 == nullptr || x_bf16 == nullptr || y == nullptr) {
    const char* which = a_bf16 == nullptr     ? "weight"
                        : x_bf16 == nullptr ? "activation"
                                            : "output";
    throw std::runtime_error(std::string("LaunchProjection: null ") + which +
                             " pointer at batch=" +
                             std::to_string(batch_size) +
                             " m=" + std::to_string(m) +
                             " k=" + std::to_string(k) + "; Y left unwritten");
  }
  const float alpha = 1.0F;
  const float beta = 0.0F;
  HIPBLAS_CHECK(hipblasGemmEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(m),
      static_cast<int>(batch_size), static_cast<int>(k), &alpha, a_bf16,
      HIP_R_16BF, static_cast<int>(lda), x_bf16, HIP_R_16BF,
      static_cast<int>(k), &beta, y, HIP_R_32F, static_cast<int>(m),
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

}  // namespace

void Qwen3RerankerRunner::LaunchProjection(const void* a_bf16,
                                           const void* x_bf16, float* y,
                                           std::size_t rows, std::size_t m,
                                           std::size_t k) {
  const std::size_t lda = WeightPitch(k);
  if (tuned_->Run(a_bf16, x_bf16, y, rows, m, k, lda)) {
    return;
  }
  LaunchHipblasGEMMBF16Pitched(blas_, a_bf16, x_bf16, y, rows, m, k, lda);
}

void Qwen3RerankerRunner::LaunchProjectionResidual(
    const void* a_bf16, const void* x_bf16, float* hidden, float* scratch,
    std::size_t rows, std::size_t m, std::size_t k) {
  const std::size_t lda = WeightPitch(k);
  if (tuned_->Run(a_bf16, x_bf16, hidden, rows, m, k, lda, nullptr,
                  hidden)) {
    return;
  }
  LaunchHipblasGEMMBF16Pitched(blas_, a_bf16, x_bf16, scratch, rows, m, k,
                               lda);
  LaunchBatchedResidualAdd(hidden, scratch, hidden, rows, m, nullptr);
}

void Qwen3RerankerRunner::ForwardPack(
    const RerankPack& pack,
    const std::vector<std::vector<std::uint32_t>>& sequences,
    std::vector<RerankLogits>* logits) {
  // One forward at a time: `scratch_`, `pack_row_keys_` and `head_logits_` are
  // shared by every forward and `EnsureCapacity` may reallocate them, so an
  // unguarded concurrent forward corrupts scores and can fault the device.
  const std::lock_guard<std::mutex> device(device_mutex_);
  // Dedup first: the executed row count, not the planned one, sizes the
  // shape-ladder run. Planning stays conservative; dedup only shrinks rows.
  // A pack with no shared span leaves `shared` at zero and every branch
  // below reduces to the single-window shipped form.
  DedupLayout dedup;
  std::vector<std::vector<std::uint32_t>> documents;
  if (pack.documents.size() >= 2) {
    documents.reserve(pack.documents.size());
    for (const std::size_t index : pack.documents) {
      documents.push_back(sequences[index]);
    }
    dedup = BuildDedupLayout(documents, kMinSharedPrefixRows);
  }
  const std::size_t shared = dedup.shared_prefix;
  const std::size_t real_rows =
      shared > 0 ? dedup.row_key_begin.size() : pack.rows();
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

  // One home for the forward's token image: the helper returns exactly `rows`
  // entries (shared head once plus suffixes under dedup, plain concatenation
  // otherwise), zero-padded, so the upload below cannot read past the host
  // buffer with garbage token ids into the embedding lookup.
  const std::vector<std::uint32_t> packed_tokens =
      shared > 0 ? BuildForwardTokenImage(documents, dedup.segments, rows)
                 : BuildForwardTokenImage(sequences, pack.documents, 0, rows);
  // A padding row keeps today's one-key window (empty interval, prefix end 0)
  // and is read by nothing; the real rows' arrays come from the dedup layout
  // or the plan.
  std::vector<std::uint32_t> padded_keys;
  std::vector<std::uint32_t> padded_prefixes;
  std::vector<std::uint32_t> padded_prefix_begins;
  const std::uint32_t* row_keys = pack.row_key_begin.data();
  const std::uint32_t* row_prefixes = nullptr;
  const std::uint32_t* row_prefix_begins = nullptr;
  if (shared > 0 || rows != real_rows) {
    padded_keys = shared > 0 ? dedup.row_key_begin : pack.row_key_begin;
    if (shared > 0) {
      padded_prefixes = dedup.row_prefix_end;
      padded_prefix_begins = dedup.row_prefix_begin;
    }
    for (std::size_t row = real_rows; row < rows; ++row) {
      padded_keys.push_back(static_cast<std::uint32_t>(row));
      padded_prefixes.push_back(0U);
      padded_prefix_begins.push_back(0U);
    }
    row_keys = padded_keys.data();
    row_prefixes = shared > 0 ? padded_prefixes.data() : nullptr;
    row_prefix_begins =
        shared > 0 ? padded_prefix_begins.data() : nullptr;
  }
  HIP_CHECK(hipMemcpy(scratch_.tokens, packed_tokens.data(),
                      rows * sizeof(std::uint32_t), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(pack_row_keys_, row_keys,
                      rows * sizeof(std::uint32_t), hipMemcpyHostToDevice));
  if (row_prefixes != nullptr) {
    HIP_CHECK(hipMemcpy(pack_row_prefixes_, row_prefixes,
                        rows * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(pack_row_prefix_begins_, row_prefix_begins,
                        rows * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice));
  }
  std::fprintf(stderr,
               "dedup pack rows=%zu shared=%zu groups=%zu segments=%zu\n",
               real_rows, shared, dedup.groups, dedup.segments.size());
  // The kernels take null prefix arrays for a pack that did not dedup, so
  // their window arithmetic degenerates to the shipped single-window form.
  const std::uint32_t* const launch_prefixes =
      row_prefixes != nullptr ? pack_row_prefixes_ : nullptr;
  const std::uint32_t* const launch_prefix_begins =
      row_prefixes != nullptr ? pack_row_prefix_begins_ : nullptr;
  ++forward_count_;
  ++forwards_total_;
  LaunchBatchedEmbeddingLookup(embedding_, core::GgmlType::kBF16,
                               scratch_.tokens, scratch_.hidden, rows, hidden,
                               nullptr);
  // Read before the layer loop and again after it: the difference is how many
  // layers this forward ran on the matrix cores, which is the only route
  // evidence that distinguishes the two kernels.
  const std::uint64_t wmma_launches_before = rr::WmmaAttentionLaunchCount();

  for (std::uint32_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const LayerGains& gains = gains_[layer];
    const LayerWeights& weights = layers_[layer];
    // The FP32 norm row is dead here: every projection below reads the BF16
    // staging copy, so the norm writes only that (rows * hidden * 4 bytes per
    // layer of store traffic that was read by nothing).
    LaunchBatchedRMSNorm(scratch_.hidden, gains.attn_norm, nullptr,
                         scratch_.staging, rows, hidden, eps, nullptr);
    LaunchProjection(weights.q_proj, scratch_.staging, scratch_.q, rows,
                     q_width, hidden);
    LaunchProjection(weights.k_proj, scratch_.staging, scratch_.k, rows,
                     kv_width, hidden);
    LaunchProjection(weights.v_proj, scratch_.staging, scratch_.v, rows,
                     kv_width, hidden);
    // `pack_row_keys_` subtracts each document's first packed row, so every
    // document's rope positions start at zero while the KV row stays absolute.
    rr::LaunchBatchedFusedQKNormRoPEKvWrite(
        scratch_.q, scratch_.k, scratch_.v, gains.q_norm, gains.k_norm,
        scratch_.q, scratch_.k, nullptr, nullptr, scratch_.key_cache,
        scratch_.value_cache, layer, 0, rows, context,
        config_.num_attention_heads, config_.num_key_value_heads,
        config_.head_dim, config_.head_dim,
        static_cast<float>(config_.rope_theta), eps, pack_row_keys_,
        launch_prefixes, launch_prefix_begins);
    // Matrix cores first. This checkpoint's geometry -- 32 query heads, 8 KV
    // heads, head_dim 128, pinned by `IsPinnedRerankerShape` in src/config.cpp --
    // is a row of the extension's `kAcceleratedAttentionShapes`, so the launcher
    // admits it and the WMMA kernel scores the pack. The batched kernel below is
    // the fallback for a geometry the WMMA tile has no instantiation for. Both
    // routes read the FP16 KV cache the fused kernel above already wrote, so
    // neither needs a pack step, and both take the per-document key window in the
    // same pack_row_keys_ array.
    if (!rr::LaunchQwenWmmaAttention(
            scratch_.q, scratch_.k, scratch_.v, scratch_.key_cache,
            scratch_.value_cache, scratch_.attn, layer, 0, rows, context,
            config_.num_attention_heads, config_.num_key_value_heads,
            config_.head_dim, pack_row_keys_, launch_prefixes,
            launch_prefix_begins)) {
      rr::LaunchBatchedAttention(
          scratch_.q, scratch_.k, scratch_.v, scratch_.key_cache,
          scratch_.value_cache, scratch_.attn, layer, 0, rows, context,
          config_.num_attention_heads, config_.num_key_value_heads,
          config_.head_dim, pack_row_keys_, pack.max_window,
          /*skip_kv_write=*/true, launch_prefixes, launch_prefix_begins);
    }
    LaunchFloatToBfloat16(scratch_.attn, scratch_.staging, rows * q_width,
                          nullptr);
    LaunchProjectionResidual(weights.o_proj, scratch_.staging,
                             scratch_.hidden, scratch_.proj, rows, hidden,
                             q_width);

    LaunchBatchedRMSNorm(scratch_.hidden, gains.ffn_norm, nullptr,
                         scratch_.staging, rows, hidden, eps, nullptr);
    LaunchProjection(weights.gate_proj, scratch_.staging, scratch_.gate, rows,
                     inter, hidden);
    LaunchProjection(weights.up_proj, scratch_.staging, scratch_.up, rows,
                     inter, hidden);
    LaunchBatchedSwiGLUActivation(scratch_.gate, scratch_.up, nullptr,
                                  scratch_.staging, rows * inter, nullptr);
    LaunchProjectionResidual(weights.down_proj, scratch_.staging,
                             scratch_.hidden, scratch_.proj, rows, hidden,
                             inter);
  }

  ReportAttentionRoute(wmma_launches_before, rows);

  // Each document answers from its own last row through the same final norm
  // and the same two tied head rows an unpacked forward uses, so the head math
  // is unchanged; one device-to-host copy carries the whole pack.
  EnsureHeadCapacity(pack.documents.size());
  std::vector<float> pairs(2 * pack.documents.size());
  for (std::size_t slot = 0; slot < pack.documents.size(); ++slot) {
    // Under dedup each document's rows shifted up by every head hoisted
    // ahead of it; the layout carries that offset per document slot, so the
    // answer row maps back exactly (no hoist = 0, the shipped addressing).
    const std::size_t answer_row =
        pack.answer_row[slot] -
        (shared > 0 ? dedup.hoist_offset_per_doc[slot] : 0);
    LaunchRMSNorm(scratch_.hidden + answer_row * hidden, final_norm_,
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

void Qwen3RerankerRunner::ReportAttentionRoute(std::uint64_t launches_before,
                                               std::size_t rows) {
  const std::uint64_t forward_launches =
      rr::WmmaAttentionLaunchCount() - launches_before;
  wmma_launches_ += forward_launches;
  const int route = forward_launches > 0 ? 1 : 0;
  // Every route change, in either direction, every change of pack size, plus a
  // restatement every `kAttentionTelemetryEveryForwards` forwards while nothing
  // changes, so a served gate sees the route under its own traffic rather than
  // only at startup.
  // The cadence reads the process-wide count: `forward_count_` is reset at the top
  // of every `ScoreRows` -- its contract is forwards-per-request, which is what
  // packing is measured by -- so it is always 1 here and a cadence built on it
  // could never fire.
  const bool route_changed = route != attention_route_state_;
  const bool rows_changed = rows != attention_rows_state_;
  const bool due = forwards_total_ % kAttentionTelemetryEveryForwards == 0;
  if (!route_changed && !rows_changed && !due) {
    return;
  }
  attention_route_state_ = route;
  attention_rows_state_ = rows;
  // `launches_fwd` is this forward's delta, so `launches_fwd=layers` is checkable
  // on the line itself. `forwards` is the per-request count `forward_count()`
  // reports and `forwards_total`/`launches_total` are process-wide, so the log and
  // the accessor mean the same thing by the same name. The scalar reason is the
  // launcher's own refusal -- the accelerated table has no row for the geometry,
  // the fp16 caches are not ready, or the layer index is past them -- which is
  // exactly the set `IsWmmaAttentionSupported` covers.
  std::fprintf(stderr,
               "gufo.dispatch event=attention route=%s launches_fwd=%llu layers=%u "
               "rows=%zu forwards=%zu forwards_total=%zu launches_total=%llu%s\n",
               route == 1 ? "wmma" : "scalar",
               static_cast<unsigned long long>(forward_launches),
               config_.num_hidden_layers, rows, forward_count_, forwards_total_,
               static_cast<unsigned long long>(wmma_launches_),
               route == 1 ? "" : " reason=launcher_refused");
}

std::uint64_t RerankWmmaLaunches(const RowScorer& scorer) {
  const auto* runner = dynamic_cast<const Qwen3RerankerRunner*>(&scorer);
  return runner == nullptr ? 0 : runner->wmma_launches();
}

TunedGemmCounters RerankTunedGemmCounters(const RowScorer& scorer) {
  const auto* runner = dynamic_cast<const Qwen3RerankerRunner*>(&scorer);
  return runner == nullptr ? TunedGemmCounters{}
                           : runner->tuned_gemm().counters();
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
