// Extension registration for Qwen3-Reranker-4B.
//
// This is the extension's unconditional registration library, which the build
// requires to carry no device dependency, so it declares the provider id and
// nothing more. The rerank capability itself - probe, artifact resolver and
// scoring factory together - is registered once, by provider.cpp in the HIP
// target. Registering it here as well would be a hazard rather than a
// fallback: Registry::AddRerankProvider replaces the entry with the same id
// outright (src/ext/runtime.cpp:318-326), so a second registration without a
// factory would wipe the real one whenever it ran last. With HIP unavailable
// the id is known but no runner can be built, and `serve rerank` fails at
// startup naming the model directory - there is no degraded scoring path.
#include <gufo/ext/generated/qwen3_reranker_4b_constants.hpp>
#include <gufo/ext/registry.hpp>

void qwen3_reranker_4b_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_reranker_4b::
          kProvider_qwen3_reranker_4b);
}
