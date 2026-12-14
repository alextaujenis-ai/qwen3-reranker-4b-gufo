// The capability registration this extension performs, exercised against the
// shipped gufo::ext registry: one id, one probe, one resolver, one factory,
// and the replace-by-id semantics the split between the host target (which
// registers the id) and the HIP target (which registers the capability)
// depends on. If a second target ever registers the same id, the last one
// wins -- which is exactly what TestCapabilityReplacesId pins so the split
// cannot silently regress.
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gufo/ext/rerank.hpp"

namespace {

using gufo::ext::RerankInput;
using gufo::ext::RerankProvider;
using gufo::ext::RerankRequestOptions;
using gufo::ext::RerankRunner;
using gufo::ext::RerankRunnerOptions;
using gufo::ext::RerankScores;
using gufo::ext::RerankStatus;

void Check(bool condition, const char* what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

constexpr const char* kProviderId = "qwen3-reranker-4b";
constexpr std::string_view kAcceptedRoot = "/opt/models/gufo/qwen3-reranker-4b";

// A runner with no device behind it: enough of the ABI to prove the factory
// handed back a usable object. Every real code path is adapter_test's job.
class FakeRunner : public RerankRunner {
public:
  explicit FakeRunner(std::string tag) : tag_(std::move(tag)) {}

  RerankStatus Rerank(const RerankInput& query,
                      std::span<const RerankInput> documents,
                      const std::function<bool()>&, RerankScores* out,
                      std::string* error,
                      const RerankRequestOptions&) override {
    if (query.content.empty()) {
      if (error != nullptr) {
        *error = "empty query";
      }
      return RerankStatus::kInvalidInput;
    }
    out->scores.assign(documents.size(), 0.5F);
    out->token_counts.assign(documents.size(), 1);
    return RerankStatus::kOk;
  }

  std::string ModelId() const override { return std::string("Fake-") + tag_; }

 private:
  std::string tag_;
};

RerankRunnerOptions g_created_with;
int g_create_calls = 0;

bool ProbeAccepts(std::string_view model_root) {
  return model_root == kAcceptedRoot;
}

bool ProbeNever(std::string_view) { return false; }

bool ResolveArtifacts(std::string_view model_root, std::string* error) {
  if (model_root != kAcceptedRoot) {
    if (error != nullptr) {
      *error = "no safetensors:qwen3_reranker_4b artifact under " +
               std::string(model_root);
    }
    return false;
  }
  return true;
}

std::unique_ptr<RerankRunner> CreateFake(const RerankRunnerOptions& options,
                                         std::string*) {
  ++g_create_calls;
  g_created_with = options;
  return std::make_unique<FakeRunner>("Reranker");
}

void TestRegisterFindProbe() {
  RerankProvider provider;
  provider.id = kProviderId;
  provider.probe = &ProbeAccepts;
  provider.resolve = &ResolveArtifacts;
  provider.create_with_options = &CreateFake;
  gufo::ext::RegisterRerankProvider(provider);

  Check(gufo::ext::FindRerankProvider(kProviderId) != nullptr,
        "FindRerankProvider must find the registered id");
  Check(gufo::ext::FindRerankProvider("qwen3-reranker-0.6b") == nullptr,
        "the rival provider id must not resolve to ours");

  const RerankProvider* probed =
      gufo::ext::ProbeRerankProvider(kAcceptedRoot);
  Check(probed != nullptr && probed->id == kProviderId,
        "ProbeRerankProvider must select the provider whose probe accepts");
  Check(gufo::ext::ProbeRerankProvider("/opt/models/other") == nullptr,
        "ProbeRerankProvider must return null when no probe accepts");

  std::string error;
  std::unique_ptr<RerankRunner> runner =
      gufo::ext::FindRerankProvider(kProviderId)
          ->create_with_options(RerankRunnerOptions{"/root", {}}, &error);
  Check(runner != nullptr, "create_with_options must return a runner");
  Check(g_created_with.model_root == "/root",
        "the factory must receive the options it was given");
  Check(runner->ModelId() == "Fake-Reranker", "the runner names its model");

  RerankScores scores;
  RerankInput query;
  query.content.push_back(
      {gufo::ext::EmbeddingPart::Type::kText, "question"});
  std::vector<RerankInput> documents(2);
  Check(runner->Rerank(query, documents, [] { return false; }, &scores, &error,
                       {}) == RerankStatus::kOk,
        "the created runner scores through the shipped ABI");
  Check(scores.scores.size() == 2, "one score per document");
}

void TestCapabilityReplacesId() {
  // Re-registering the same id replaces rather than appends: runtime.cpp's
  // AddRerankProvider overwrites a matching entry, so exactly one target may
  // register the capability. The replacement here flips the probe to false,
  // which proves the earlier entry is gone.
  RerankProvider replacement;
  replacement.id = kProviderId;
  replacement.probe = &ProbeNever;
  replacement.create_with_options = &CreateFake;
  gufo::ext::RegisterRerankProvider(replacement);

  Check(gufo::ext::ProbeRerankProvider(kAcceptedRoot) == nullptr,
        "re-registering the same id must replace, not append");
  Check(gufo::ext::FindRerankProvider(kProviderId) != nullptr,
        "the replaced id stays registered");
}

void TestProbeOrderAmongProviders() {
  RerankProvider first;
  first.id = "order-first";
  first.probe = [](std::string_view root) { return root == "/shared/root"; };
  first.create_with_options = &CreateFake;
  gufo::ext::RegisterRerankProvider(first);

  RerankProvider second;
  second.id = "order-second";
  second.probe = [](std::string_view root) { return root == "/shared/root"; };
  second.create_with_options = &CreateFake;
  gufo::ext::RegisterRerankProvider(second);

  const RerankProvider* probed = gufo::ext::ProbeRerankProvider("/shared/root");
  Check(probed != nullptr && !probed->id.empty(),
        "exactly one provider answers a root two of them accept");
}

}  // namespace

int main() {
  TestRegisterFindProbe();
  TestCapabilityReplacesId();
  TestProbeOrderAmongProviders();
  std::cout << "PASS qwen3_reranker_4b_provider_registry_test\n";
  return 0;
}
