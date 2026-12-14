#ifndef GUFO_QWEN3_RERANKER_HIP_RUNNER_HPP_
#define GUFO_QWEN3_RERANKER_HIP_RUNNER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "src/adapter.hpp"
#include "src/hip/tuned_gemm.hpp"

namespace gufo::qwen3_reranker {

/// Builds the HIP scoring runner: loads the pinned dense config, the BPE
/// tokenizer and the mmap'd BF16 shards, uploads the norm vectors and the two
/// tied head rows, and scores one document pack per causal forward pass.
///
/// Fails loudly, naming the missing tensor or file, when the checkpoint does
/// not satisfy the pinned contract; there is no degraded or mocked path.
/// Returns nullptr with `error` filled when the load fails; a device or launch
/// failure after a successful load throws `gufo::hip::DeviceError`, which the
/// adapter maps to `RunnerStatus::kDeviceLost`.
///
/// `provider_options` is accepted for interface parity with the upstream
/// create-with-options factory. The runner reads nothing from it: the sequence
/// cap is per row (`RerankRow::max_length`), decided by the adapter, so a knob
/// here would be a second home for the same number.
[[nodiscard]] std::unique_ptr<RowScorer> MakeQwen3RerankerScorer(
    const std::filesystem::path& model_root,
    const gufo::ext::ParsedOptions& provider_options, std::string* error);

/// Device forwards the scorer's most recent `ScoreRows` issued: one per pack of
/// up to `kRerankPackMaxRows` assembled rows, so a request of short documents
/// costs one weight pass instead of one per document. Zero for a scorer that is
/// not the HIP scoring runner, and for a call that scored nothing.
[[nodiscard]] std::size_t RerankForwardCount(const RowScorer& scorer);

/// Transformer layers of the loaded checkpoint. One WMMA attention launch per
/// layer per forward, so a test can pin the launch delta instead of accepting
/// any non-zero count. Zero for a scorer that is not the HIP scoring runner.
[[nodiscard]] std::size_t RerankLayerCount(const RowScorer& scorer);

/// Cumulative WMMA attention launches of the scorer: one per transformer layer
/// per forward on the matrix-core route, and zero for a forward the scalar
/// fallback served. The two routes score within the same tolerance, so this is
/// the only number that says which one ran. Zero for a scorer that is not the HIP
/// scoring runner.
[[nodiscard]] std::uint64_t RerankWmmaLaunches(const RowScorer& scorer);

/// Cumulative tuned-route telemetry of the scorer's hipBLASLt instance: the
/// packed projections either dispatch through it or fall through to hipBLAS,
/// so a forward that scored documents with `dispatches == 0` means the tuned
/// route is not wired. All zeros for a scorer that is not the HIP runner.
[[nodiscard]] TunedGemmCounters RerankTunedGemmCounters(
    const RowScorer& scorer);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_HIP_RUNNER_HPP_
