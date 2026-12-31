// The extension-owned hipBLASLt route for the packed rerank projections.
//
// Why this file exists: the host branch keeps its tuned plans inside a
// private class whose cache is keyed (batch, m, k) with no (m, k) replay, and
// its headers sit outside the external-extension include allowlist. A fused
// rerank forward packs a data-dependent token count, so the batch axis of
// every projection GEMM is new on nearly every request while (m, k) stays one
// of the seven projection pairs of the checkpoint — without a (m, k) memo each
// new pack length would pay a fresh Tensile heuristic search per projection.
// The maintainer's direction on the closed core PR was to keep this attempt
// in the extension, so the extension calls the hipBLASLt C API directly and
// owns the instance, the plans, and the memo.
//
// Numerics contract: the descriptor, the layouts, the 16-candidate heuristic
// request, and the two-step candidate choice replicate gufo v0.42.0
// (`4c07096a`), hipblaslt_gemm.hip: `CreateHipblasLtDescriptorPlan` (:151),
// `SelectHeuristicAlgorithm` (:284) and `SelectHipblasLtHeuristicRank` (:128),
// so the served
// accumulation order is the one the golden parity bands were certified on.
// The one deliberate addition is a validated memo replay. The host process
// never re-validates a plan because it never replays across the batch axis;
// this memo does, so it asks the library — against the layouts of the call
// actually being served — whether the remembered algorithm still fits. The
// check is the host branch's own (`hipblaslt_ext::getAlgosFromIndex` +
// `matmulIsAlgoSupported`, hipblaslt_gemm.hip RestorePersistedAlgorithm),
// because this ROCm's hipBLASLt (1.4.1) exports no `hipblasLtMatmulAlgoCheck`
// at all: neither the header nor the shared library carries it. A check
// failure falls through to a fresh heuristic, never to a guess.

#include "src/hip/tuned_gemm.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <sstream>
#include <span>
#include <utility>
#include <vector>

#include "src/hip/plan_database.hpp"

#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

namespace gufo::qwen3_reranker {

namespace {

// Heuristic-selection constants replicated verbatim from gufo v0.42.0
// (`4c07096a`), hipblaslt_gemm.hip:36-40 — see THIRD_PARTY.md.
constexpr std::size_t kMaxAlgorithms = 16;
constexpr std::size_t kWideFfnThreshold = 3;
constexpr std::size_t kLargeBatch = 256;
constexpr std::size_t kLargeWideRank = 4;
constexpr std::size_t kTallRank = 5;

// The certified run carried a plan database whose every record asks for zero
// workspace, so its instances ran with capacity 0; matching that capacity
// keeps the IsUsable filter — and therefore the chosen kernel — identical.
constexpr std::size_t kWorkspaceCapacity = 0;

// One telemetry line per forward: seven projections over the checkpoint's
// layer count is 252 dispatches, so the period matches one fused forward.
constexpr std::uint64_t kTelemetryEveryDispatches = 252;

// The core's global HipblasLtGemm instance emits the same plan_cache event
// name in this unit's journal (instance=global); this extension is a second,
// separate producer, so every line it writes carries its own instance tag.
constexpr const char* kLogInstance = "rerank_ext";

// Which heuristic result this shape prefers, replicated verbatim from the
// host branch (SelectHipblasLtHeuristicRank, hipblaslt_gemm.hip:128-143).
[[nodiscard]] std::size_t SelectHeuristicRank(std::size_t batch_size,
                                              std::size_t m, std::size_t k,
                                              std::size_t result_count) {
  if (batch_size >= kLargeBatch) {
    if (m <= 1024) {
      return kLargeWideRank;
    }
    return k >= kWideFfnThreshold * m ? kTallRank : kLargeWideRank;
  }
  const std::size_t tall_m_threshold = batch_size >= 128 ? k : 2 * k;
  if (m > tall_m_threshold || k >= kWideFfnThreshold * m) {
    return kTallRank;
  }
  return result_count - 1;
}

[[nodiscard]] bool IsUsable(const hipblasLtMatmulHeuristicResult_t& result) {
  return result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= kWorkspaceCapacity;
}

// One resolved (batch, m, k) dispatch: the descriptors live as long as the
// plan, so a replayed algorithm is re-checked against them, not against the
// shape the memo was filled at.
struct Plan {
  std::size_t batch_size{0};
  std::size_t m{0};
  std::size_t k{0};
  // Element stride of A's rows; the plan cache stays keyed (batch, m, k)
  // because every caller derives lda from k, so one key owns one stride.
  std::size_t lda{0};
  hipblasLtMatmulDesc_t operation{nullptr};
  hipblasLtMatrixLayout_t a_layout{nullptr};
  hipblasLtMatrixLayout_t x_layout{nullptr};
  hipblasLtMatrixLayout_t y_layout{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};

  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() {
    if (operation != nullptr) {
      (void)hipblasLtMatmulDescDestroy(operation);
    }
    if (a_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(a_layout);
    }
    if (x_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(x_layout);
    }
    if (y_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(y_layout);
    }
  }
};

// Creates the operation and the three layouts for
// Y[batch,m](f32) = A[m,k](bf16)^T * X[k,batch](bf16), matching the host
// branch's CreateHipblasLtDescriptorPlan. `lda` is the element stride of A's
// rows; only the A layout reads it — X and Y stay contiguous.
[[nodiscard]] std::unique_ptr<Plan> CreatePlan(std::size_t batch_size,
                                               std::size_t m, std::size_t k,
                                               std::size_t lda) {
  auto plan = std::make_unique<Plan>();
  plan->batch_size = batch_size;
  plan->m = m;
  plan->k = k;
  plan->lda = lda;
  if (hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  if (hipblasLtMatmulDescSetAttribute(plan->operation,
                                      HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                      sizeof(transpose)) !=
      HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  if (hipblasLtMatrixLayoutCreate(&plan->a_layout, HIP_R_16BF, k, m, lda) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->x_layout, HIP_R_16BF, k, batch_size,
                                  k) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->y_layout, HIP_R_32F, m, batch_size,
                                  m) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  return plan;
}

// The (m, k) shape memo: which solution this process settled on for a
// projection, independent of the batch axis. What is remembered is the stable
// solution index, never the opaque `hipblasLtMatmulAlgo_t` bytes: those carry
// solution-library state and are re-established from the index on every replay
// (the host branch's rule for its persisted records, applied here in-process).
struct ShapeMemo {
  std::size_t m{0};
  std::size_t k{0};
  int solution_index{-1};
  bool resolved{false};
  // True while the remembered index came from a plan-database record; a
  // heuristic resolution overwrites the memo and clears it, so the counters
  // and the plan_source line can tell a record hit from an in-process reuse.
  bool from_database{false};
  // The plan_source line is written once per shape, at the dispatch that
  // first settles it.
  bool announced{false};
};

}  // namespace

struct TunedProjectionGemm::Impl {
  hipblasLtHandle_t handle{nullptr};
  // One lock covers plan lookup, resolution, and the hipblasLtMatmul enqueue,
  // and is never held across a device synchronization. The enqueue leg is the
  // load-bearing one: the lazy Tensile path inside hipblasLtMatmul allocates
  // host scratch, and the host branch recorded that a second thread entering
  // through the same instance races it there ("free(): unaligned chunk",
  // aborts in 13 of 16 stress runs — hipblaslt_gemm.hip:437-452). This
  // extension holds exactly one instance, so the same lock also serializes
  // resolutions; there is no second lock, hence no lock order to invert.
  std::mutex mutex;
  std::vector<std::unique_ptr<Plan>> plans;
  std::vector<ShapeMemo> memos;
  // (m, k) pairs the library refused outright. Remembering a refusal keeps a
  // declined projection off the heuristic search on every subsequent forward;
  // the hipBLAS fall-through serves it.
  std::vector<std::pair<std::size_t, std::size_t>> refused;
  TunedGemmCounters counters;

  explicit Impl() {
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      std::fprintf(
          stderr,
          "gufo.dispatch event=hipblaslt route=disabled reason=handle_create\n");
      return;
    }
    LoadPlanCache();
  }

  // The environment this process runs in, in the host tuner's exact byte
  // order (gufo v0.42.0 (`4c07096a`), hipblaslt_gemm.hip
  // `CurrentPlanDatabaseKey` at :179): the
  // fingerprint is gcnArchName '|' name "|cu=" multiProcessorCount
  // "|wave=" warpSize "|asic=" asicRevision from hipGetDeviceProperties,
  // the versions from hipRuntimeGetVersion and hipblasLtGetVersion. Any
  // call failing yields the empty key, which the caller refuses to compare
  // — an empty fingerprint against a real database is a silent
  // incompatible, not a mismatch worth printing.
  [[nodiscard]] PlanDatabaseKey CurrentKey() const {
    hipDeviceProp_t properties{};
    int device = 0;
    int hip_runtime_version = 0;
    int hipblaslt_version = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&properties, device) != hipSuccess ||
        hipRuntimeGetVersion(&hip_runtime_version) != hipSuccess ||
        hipblasLtGetVersion(handle, &hipblaslt_version) !=
            HIPBLAS_STATUS_SUCCESS) {
      return {};
    }
    std::ostringstream fingerprint;
    fingerprint << properties.gcnArchName << '|' << properties.name << "|cu="
                << properties.multiProcessorCount << "|wave="
                << properties.warpSize << "|asic=" << properties.asicRevision;
    return {
        .hardware_fingerprint = fingerprint.str(),
        .hip_runtime_version = static_cast<std::uint32_t>(hip_runtime_version),
        .hipblaslt_version = static_cast<std::uint32_t>(hipblaslt_version),
    };
  }

  void LoadPlanCache() {
    const auto key = CurrentKey();
    if (key.hardware_fingerprint.empty()) {
      std::fprintf(stderr,
                   "gufo.dispatch event=hipblaslt plan_cache instance=%s "
                   "status=invalid reason=key_unavailable\n",
                   kLogInstance);
      return;
    }
    const auto loaded = LoadPlanDatabase(key);
    switch (loaded.status) {
      case PlanDatabaseStatus::kNotFound:
        std::fprintf(stderr,
                     "gufo.dispatch event=hipblaslt plan_cache instance=%s "
                     "status=not_found path=%s\n",
                     kLogInstance, loaded.path.c_str());
        return;
      case PlanDatabaseStatus::kInvalid:
      case PlanDatabaseStatus::kIncompatible:
        std::fprintf(stderr,
                     "gufo.dispatch event=hipblaslt plan_cache instance=%s "
                     "status=%s reason=%s path=%s\n",
                     kLogInstance,
                     loaded.status == PlanDatabaseStatus::kInvalid
                         ? "invalid"
                         : "incompatible",
                     loaded.reason.c_str(), loaded.path.c_str());
        return;
      case PlanDatabaseStatus::kLoaded:
        break;
    }
    const std::size_t shapes = SeedFromRecords(loaded.records);
    std::fprintf(stderr,
                 "gufo.dispatch event=hipblaslt plan_cache instance=%s "
                 "status=loaded records=%llu shapes=%llu path=%s\n",
                 kLogInstance,
                 static_cast<unsigned long long>(loaded.records.size()),
                 static_cast<unsigned long long>(shapes),
                 loaded.path.c_str());
  }

  // Seeds the (m, k) memo from the database's records, replaying the host
  // restore's validation (hipblaslt_gemm.hip RestorePersistedAlgorithm) at
  // load time rather than per call. The algorithm is re-established from
  // the stable solution index — the record's 24-byte blob is NOT the
  // 64-byte hipblasLtMatmulAlgo_t a second process needs, so it stays
  // informational here, and the index round-trip plus the solution and
  // kernel name comparison are what prove the index still names the tuned
  // kernel. A workspace demand other than this instance's capacity (zero)
  // is refused at load, which is the equality half of the host's
  // workspace check: the replay-side matmulIsAlgoSupported bound is the
  // other half. Every refusal is logged — a silent fall-through to
  // heuristic would read as a database hit to the operator's grep.
  [[nodiscard]] std::size_t SeedFromRecords(
      const std::vector<PlanRecord>& records) {
    struct Seed {
      std::size_t m{0};
      std::size_t k{0};
      int algorithm_id{-1};
      std::string solution_name;
      std::string kernel_name;
      bool bad_workspace{false};
      bool algo_mismatch{false};

      [[nodiscard]] bool conflict() const {
        return bad_workspace || algo_mismatch;
      }
    };
    std::vector<Seed> seeds;
    // Aggregate every record into its shape first, marking a conflict on
    // either axis of disagreement, before anything is seeded: a shape whose
    // records disagree on the algorithm must be refused even when the
    // disagreeing record also fails the workspace bound (checking bounds
    // first could seed the shape from the surviving record alone).
    for (const auto& record : records) {
      auto seed = std::find_if(seeds.begin(), seeds.end(),
                               [&](const Seed& s) {
                                 return s.m == record.m && s.k == record.k;
                               });
      if (seed == seeds.end()) {
        seeds.push_back(Seed{
            .m = static_cast<std::size_t>(record.m),
            .k = static_cast<std::size_t>(record.k),
            .algorithm_id = record.algorithm_id,
            .solution_name = record.solution_name,
            .kernel_name = record.kernel_name,
            .bad_workspace = record.workspace_bytes != kWorkspaceCapacity,
        });
        continue;
      }
      if (seed->algorithm_id != record.algorithm_id) {
        // Two batch records disagree on the algorithm for one shape: the
        // shape is refused outright, never resolved by picking one.
        seed->algo_mismatch = true;
      }
      if (record.workspace_bytes != kWorkspaceCapacity) {
        seed->bad_workspace = true;
      }
    }
    std::size_t seeded = 0;
    for (const auto& seed : seeds) {
      if (seed.bad_workspace) {
        RefuseSeed(seed.m, seed.k, "workspace");
        continue;
      }
      if (seed.algo_mismatch) {
        RefuseSeed(seed.m, seed.k, "disagreeing_algorithm_id");
        continue;
      }
      std::vector<int> indices{seed.algorithm_id};
      std::vector<hipblasLtMatmulHeuristicResult_t> results;
      if (hipblaslt_ext::getAlgosFromIndex(handle, indices, results) !=
              HIPBLAS_STATUS_SUCCESS ||
          results.empty()) {
        RefuseSeed(seed.m, seed.k, "algorithm_unavailable");
        continue;
      }
      hipblasLtMatmulAlgo_t algorithm = results.front().algo;
      if (hipblaslt_ext::getIndexFromAlgo(algorithm) != seed.algorithm_id) {
        RefuseSeed(seed.m, seed.k, "algorithm_changed");
        continue;
      }
      if ((!seed.solution_name.empty() &&
           hipblaslt_ext::getSolutionNameFromAlgo(handle, algorithm) !=
               seed.solution_name) ||
          (!seed.kernel_name.empty() &&
           hipblaslt_ext::getKernelNameFromAlgo(handle, algorithm) !=
               seed.kernel_name)) {
        RefuseSeed(seed.m, seed.k, "name_mismatch");
        continue;
      }
      auto& memo = MemoFor(seed.m, seed.k);
      memo.solution_index = seed.algorithm_id;
      memo.resolved = true;
      memo.from_database = true;
      seeded += 1;
    }
    return seeded;
  }

  void RefuseSeed(std::size_t m, std::size_t k, const char* reason) {
    std::fprintf(stderr,
                 "gufo.dispatch event=hipblaslt plan_seed instance=%s "
                 "status=refused m=%llu k=%llu reason=%s\n",
                 kLogInstance, static_cast<unsigned long long>(m),
                 static_cast<unsigned long long>(k), reason);
  }

  ~Impl() {
    plans.clear();
    if (handle != nullptr) {
      (void)hipblasLtDestroy(handle);
    }
  }

  [[nodiscard]] ShapeMemo& MemoFor(std::size_t m, std::size_t k) {
    for (auto& memo : memos) {
      if (memo.m == m && memo.k == k) {
        return memo;
      }
    }
    return memos.emplace_back(ShapeMemo{.m = m, .k = k});
  }

  [[nodiscard]] bool Refused(std::size_t m, std::size_t k) const {
    for (const auto& shape : refused) {
      if (shape.first == m && shape.second == k) {
        return true;
      }
    }
    return false;
  }

  // Takes the heuristic for a shape nobody has resolved yet, then seeds the
  // (m, k) memo so the next batch length skips the search entirely.
  [[nodiscard]] bool ResolveByHeuristic(Plan& plan, ShapeMemo& memo) {
    hipblasLtMatmulPreference_t preference = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&preference) !=
        HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
    const auto preference_status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &kWorkspaceCapacity, sizeof(kWorkspaceCapacity));
    std::vector<hipblasLtMatmulHeuristicResult_t> results(kMaxAlgorithms);
    int result_count = 0;
    const auto heuristic_status =
        preference_status == HIPBLAS_STATUS_SUCCESS
            ? hipblasLtMatmulAlgoGetHeuristic(
                  handle, plan.operation, plan.a_layout, plan.x_layout,
                  plan.y_layout, plan.y_layout, preference,
                  static_cast<int>(results.size()), results.data(),
                  &result_count)
            : preference_status;
    (void)hipblasLtMatmulPreferenceDestroy(preference);
    if (heuristic_status != HIPBLAS_STATUS_SUCCESS || result_count <= 0) {
      return false;
    }
    const auto result_span = std::span(results.data(),
                                       static_cast<std::size_t>(result_count));
    const auto preferred = SelectHeuristicRank(plan.batch_size, plan.m, plan.k,
                                               result_span.size());
    // The host branch's two-step choice: the preferred rank only if it is
    // usable, otherwise the first usable candidate; no usable candidate is a
    // refusal, not a truncated guess.
    auto chosen = result_span.end();
    if (preferred < result_span.size() && IsUsable(result_span[preferred])) {
      chosen = result_span.begin() + static_cast<std::ptrdiff_t>(preferred);
    } else {
      for (auto it = result_span.begin(); it != result_span.end(); ++it) {
        if (IsUsable(*it)) {
          chosen = it;
          break;
        }
      }
    }
    if (chosen == result_span.end()) {
      return false;
    }
    plan.algorithm = chosen->algo;
    counters.heuristic_resolutions += 1;
    // Memo only what the library names a stable index for; a shape whose
    // solution carries none is re-searched at the next batch length rather
    // than replayed from bytes this process cannot re-derive.
    const int index = hipblaslt_ext::getIndexFromAlgo(chosen->algo);
    if (index >= 0) {
      memo.solution_index = index;
      memo.resolved = true;
      memo.from_database = false;
    }
    return true;
  }

  // Replays the remembered algorithm at a new batch length: the library
  // answers whether the algo fits the descriptors of the call being served.
  // `beta` is the caller's — 1.0 on a residual-fold leg — so the support
  // check runs against the epilogue the enqueue will actually use.
  [[nodiscard]] bool ReplayMemo(Plan& plan, const ShapeMemo& memo,
                                 float beta) {
    std::vector<int> indices{memo.solution_index};
    std::vector<hipblasLtMatmulHeuristicResult_t> results;
    if (hipblaslt_ext::getAlgosFromIndex(handle, indices, results) !=
            HIPBLAS_STATUS_SUCCESS ||
        results.empty()) {
      return false;
    }
    hipblasLtMatmulAlgo_t algorithm = results.front().algo;
    if (hipblaslt_ext::getIndexFromAlgo(algorithm) != memo.solution_index) {
      return false;
    }
    constexpr float alpha = 1.0F;
    std::size_t workspace_bytes = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(
            handle, plan.operation, &alpha, plan.a_layout, plan.x_layout,
            &beta, plan.y_layout, plan.y_layout, algorithm,
            workspace_bytes) != HIPBLAS_STATUS_SUCCESS ||
        workspace_bytes > kWorkspaceCapacity) {
      return false;
    }
    plan.algorithm = algorithm;
    if (memo.from_database) {
      counters.database_replays += 1;
    } else {
      counters.shape_reuses += 1;
    }
    return true;
  }
};

TunedProjectionGemm::TunedProjectionGemm()
    : impl_(std::make_unique<Impl>()) {}

TunedProjectionGemm::~TunedProjectionGemm() = default;

bool TunedProjectionGemm::Run(const void* a_bf16, const void* x_bf16, float* y,
                              std::size_t batch_size, std::size_t m,
                              std::size_t k, std::size_t lda,
                              hipStream_t stream, const float* residual) {
  if (a_bf16 == nullptr || x_bf16 == nullptr || y == nullptr ||
      batch_size == 0 || m == 0 || k == 0 ||
      !TunesProjectionShape(batch_size, m, k)) {
    return false;
  }
  // A non-null residual folds the add into the epilogue: C = residual,
  // beta = 1, D = y (the caller may alias them — the o_proj/down_proj legs
  // add into the live hidden rows). beta is a runtime scalar, so a plan
  // resolved for one beta serves the other on the same layouts; the
  // fp32 epilogue add is bit-identical to the separate fp32 add (probed
  // on gfx1151 at the ladder batch lengths, odd tail included).
  const float beta = residual != nullptr ? 1.0F : 0.0F;
  const float* const c = residual != nullptr ? residual : y;
  std::lock_guard<std::mutex> guard(impl_->mutex);
  if (impl_->handle == nullptr || impl_->Refused(m, k)) {
    return false;
  }
  Plan* plan = nullptr;
  for (auto& held : impl_->plans) {
    if (held->batch_size == batch_size && held->m == m && held->k == k) {
      plan = held.get();
      break;
    }
  }
  const bool plan_cache_hit = plan != nullptr;
  std::unique_ptr<Plan> resolved;
  if (plan == nullptr) {
    resolved = CreatePlan(batch_size, m, k, lda);
    if (resolved == nullptr) {
      impl_->refused.emplace_back(m, k);
      return false;
    }
    auto& memo = impl_->MemoFor(m, k);
    // A seeded or remembered shape replays first; only a failed or absent
    // replay pays for a heuristic search.
    bool settled_by_replay = false;
    if (memo.resolved) {
      settled_by_replay = impl_->ReplayMemo(*resolved, memo, beta);
    }
    const bool settled =
        settled_by_replay || impl_->ResolveByHeuristic(*resolved, memo);
    if (!settled) {
      impl_->refused.emplace_back(m, k);
      return false;
    }
    if (!memo.announced) {
      memo.announced = true;
      // The operator's per-shape provenance line, written once: `database`
      // means the algorithm came from the loaded plan database, `memo` from
      // this process's earlier heuristic, `heuristic` from a search run now
      // (which also names a shape the database did not cover, or one whose
      // record failed replay validation).
      std::fprintf(stderr,
                   "gufo.dispatch event=hipblaslt plan_source instance=%s "
                   "m=%llu k=%llu source=%s\n",
                   kLogInstance, static_cast<unsigned long long>(m),
                   static_cast<unsigned long long>(k),
                   settled_by_replay ? (memo.from_database ? "database"
                                                           : "memo")
                                     : "heuristic");
    }
    plan = resolved.get();
  }

  constexpr float alpha = 1.0F;
  const auto status = hipblasLtMatmul(
      impl_->handle, plan->operation, &alpha, a_bf16, plan->a_layout, x_bf16,
      plan->x_layout, &beta, c, plan->y_layout, y, plan->y_layout,
      &plan->algorithm, /*workspace=*/nullptr, /*workspace_bytes=*/0, stream);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    // Drop the plan and refuse the shape so a wedged kernel costs one failed
    // attempt per (m, k), not one per forward; the caller's hipBLAS
    // fall-through (beta = 0) owns Y either way.
    impl_->plans.erase(
        std::remove_if(impl_->plans.begin(), impl_->plans.end(),
                       [plan](const auto& held) { return held.get() == plan; }),
        impl_->plans.end());
    impl_->refused.emplace_back(m, k);
    return false;
  }
  if (resolved != nullptr) {
    impl_->plans.push_back(std::move(resolved));
  }
  if (plan_cache_hit) {
    impl_->counters.cache_hits += 1;
  }
  impl_->counters.dispatches += 1;
  if (impl_->counters.dispatches % kTelemetryEveryDispatches == 0) {
    const auto& c = impl_->counters;
    std::fprintf(stderr,
                 "gufo.dispatch event=hipblaslt plan telemetry dispatches=%llu "
                 "rows=%llu m=%llu k=%llu heuristic_resolutions=%llu "
                 "database_replays=%llu shape_reuses=%llu cache_hits=%llu\n",
                 static_cast<unsigned long long>(c.dispatches),
                 static_cast<unsigned long long>(batch_size),
                 static_cast<unsigned long long>(m),
                 static_cast<unsigned long long>(k),
                 static_cast<unsigned long long>(c.heuristic_resolutions),
                 static_cast<unsigned long long>(c.database_replays),
                 static_cast<unsigned long long>(c.shape_reuses),
                 static_cast<unsigned long long>(c.cache_hits));
  }
  return true;
}

TunedGemmCounters TunedProjectionGemm::counters() const {
  std::lock_guard<std::mutex> guard(impl_->mutex);
  return impl_->counters;
}

}  // namespace gufo::qwen3_reranker
