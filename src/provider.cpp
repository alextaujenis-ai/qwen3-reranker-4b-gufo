// Provider registration for qwen3-reranker-4b. The probe and artifact resolver
// are the GPU-free checks from probe.cpp, and the factory builds the HIP
// scoring runner behind the adapter, so a checkpoint that fails the pinned
// contract reports the exact missing piece at serve startup instead of serving
// a score that was never computed.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <gufo/ext/generated/qwen3_reranker_4b_constants.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/rerank.hpp>

#include "adapter.hpp"
#include "probe.hpp"

namespace gufo::qwen3_reranker {
namespace {

constexpr std::string_view kProviderId = "qwen3-reranker-4b";

bool ProbeProvider(std::string_view model_root) {
  return ProbeQwen3Reranker(std::string(model_root));
}

bool ResolveArtifacts(std::string_view model_root, std::string* error) {
  return ProbeQwen3Reranker(std::string(model_root), error);
}

// The sequence cap is a cold setting: it sizes the device scratch set, so it is
// read once here from the provider's command-line options and never moved while
// a runner is serving. Absent means the checkpoint's own context window.
[[nodiscard]] std::size_t RequestedMaxLength(
    const gufo::ext::ParsedOptions& provider_options) {
  const std::int64_t* requested =
      gufo::ext::FindOption<std::int64_t>(provider_options, "--max-length");
  if (requested == nullptr || *requested <= 0) {
    return kMaxRerankSequenceTokens;
  }
  return static_cast<std::size_t>(*requested);
}

// The retrieval instruction is a cold setting like the cap: read once here from
// the provider's command-line options and never moved while a runner is serving.
// It is the fallback for the <Instruct> slot of a request that carries none; an
// absent option leaves it empty, which is what renders the checkpoint's own
// template default.
[[nodiscard]] std::string RequestedInstruction(
    const gufo::ext::ParsedOptions& provider_options) {
  const std::string* requested =
      gufo::ext::FindOption<std::string>(provider_options, "--instruction");
  return requested == nullptr ? std::string() : *requested;
}

std::unique_ptr<gufo::ext::RerankRunner> CreateRunner(
    const gufo::ext::RerankRunnerOptions& options, std::string* error) {
  std::unique_ptr<RowScorer> scorer = MakeQwen3RerankerScorer(
      std::filesystem::path(options.model_root), options.provider_options,
      error);
  if (scorer == nullptr) {
    return nullptr;
  }
  return std::make_unique<Qwen3RerankRunner>(
      std::move(scorer), std::string(kProviderId),
      RequestedMaxLength(options.provider_options),
      RequestedInstruction(options.provider_options));
}

}  // namespace
}  // namespace gufo::qwen3_reranker

void qwen3_reranker_4b_provider_register(gufo::ext::Registry& registry) {
#if defined(ENGINE_ENABLE_HIP)
  registry.AddRerankProvider({
      .id = std::string(gufo::qwen3_reranker::kProviderId),
      .probe = &gufo::qwen3_reranker::ProbeProvider,
      .resolve = &gufo::qwen3_reranker::ResolveArtifacts,
      .create_with_options = &gufo::qwen3_reranker::CreateRunner,
  });
#else
  (void)registry;
#endif
}
