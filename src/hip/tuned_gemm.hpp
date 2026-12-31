#ifndef GUFO_QWEN3_RERANKER_HIP_TUNED_GEMM_HPP_
#define GUFO_QWEN3_RERANKER_HIP_TUNED_GEMM_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>

#include <hip/hip_runtime.h>

namespace gufo::qwen3_reranker {

/// Shapes the tuned route admits — the extension's own admission, mirroring
/// the host arena regime at gufo `v0.42.0` (`4c07096a`), where the packed forward routes a
/// projection to hipBLASLt exactly when `batch_size > 1 && m >= 1024 &&
/// k >= 1024` (src/models/qwen/hip/prefill_chunk.cpp:173,176). A
/// single-document pack (batch 1) and any projection below 1024 on either
/// axis stay on hipBLAS, where they are already at speed.
[[nodiscard]] constexpr bool TunesProjectionShape(std::size_t batch_size,
                                                  std::size_t m,
                                                  std::size_t k) noexcept {
  return batch_size > 1 && m >= 1024 && k >= 1024;
}

/// Cumulative route counters, read by the tests and printed by the periodic
/// telemetry line. `dispatches` are successful hipBLASLt enqueues,
/// `heuristic_resolutions` heuristic algorithm searches (printed under the
/// same name so a nonzero value is coverage of shapes the plan database does
/// not carry, never read as a load failure), `database_replays` dispatches
/// whose algorithm came from a record of the loaded plan database,
/// `shape_reuses` plans replayed from the in-process (m, k) memo at a new
/// batch length, and `cache_hits` dispatches served from an
/// already-installed (batch, m, k) plan.
struct TunedGemmCounters {
  std::uint64_t dispatches{0};
  std::uint64_t heuristic_resolutions{0};
  std::uint64_t database_replays{0};
  std::uint64_t shape_reuses{0};
  std::uint64_t cache_hits{0};
};

/// The reranker's tuned BF16 projection GEMM route: a hipBLASLt instance this
/// extension owns outright, with a plan cache keyed by (batch, m, k) and a
/// shape memo keyed by (m, k) so a new pack length replays the algorithm the
/// process already selected instead of re-running the Tensile heuristic
/// search. At construction the route loads the tuned plan database named by
/// GUFO_HIPBLASLT_PLAN_CACHE (plans/README.md) and seeds the (m, k) memo from
/// its records, so a cold process starts on the measured algorithms; an
/// absent, corrupt, or foreign-database file leaves the memo empty and every
/// shape settles by heuristic, exactly as a database-less process did.
///
/// The host branch exposes its own plans only inside its `HipblasLtGemm`
/// class, whose cache is keyed (batch, m, k) with no (m, k) replay, and whose
/// headers are outside the external-extension include allowlist — so this
/// route calls the hipBLASLt C API directly. The descriptor, layout, and
/// heuristic-rank selection replicate gufo `v0.42.0` (`4c07096a`,
/// src/families/qwen/kernels/hipblaslt_gemm.hip: `CreateHipblasLtDescriptorPlan`
/// :151, `SelectHeuristicAlgorithm` :284), which keeps the served scores on the
/// certified accumulation order; attribution in THIRD_PARTY.md (`gufo` section).
///
/// Every refusal is survivable: `Run` returns false and the caller runs its
/// own hipBLAS leg (hipBLAS, beta = 0, same lda), so a declined shape, a
/// library that stopped cooperating, or a null operand all produce correct
/// numbers on the slow path.
class TunedProjectionGemm {
public:
  /// Creates the hipBLASLt handle at construction. A failed create disables
  /// the route permanently (every `Run` returns false); it does not throw.
  TunedProjectionGemm();
  /// Destroys the plans and the handle. The owner must destroy this while the
  /// HIP context is alive — the same lifetime the host branch gives its own
  /// arena instance (unique_ptr reset at arena.cpp:1345). No function-local
  /// static here: a static destructor would run after the context is gone.
  ~TunedProjectionGemm();

  TunedProjectionGemm(const TunedProjectionGemm&) = delete;
  TunedProjectionGemm& operator=(const TunedProjectionGemm&) = delete;

  /// Computes Y[batch, m] = X_bf16[batch, k] * A_bf16[m, k]^T with FP32
  /// accumulation and FP32 output. `lda` is the element stride between the
  /// rows of A in device memory (row length of the uploaded buffer); the
  /// caller passes the pitch it uploaded the weights at, `k` when the
  /// buffer is contiguous. When `residual` is non-null the residual is
  /// folded into the epilogue: D = A^T*X + 1.0*C with C = `residual`, and
  /// the caller may alias it with Y (the o_proj/down_proj legs add into
  /// the live hidden rows in place); the fp32 epilogue add is bit-identical
  /// to the separate fp32 add it replaces (probed on gfx1151, including
  /// non-tile-multiple batch lengths). When null the call is the plain
  /// overwrite (beta = 0) the other five projections use. Returns false —
  /// having computed nothing — when the shape is not admitted, an operand
  /// is null, or hipBLASLt declines the plan or fails the enqueue; the
  /// caller's hipBLAS fall-through then owns Y (and its own add).
  bool Run(const void* a_bf16, const void* x_bf16, float* y,
           std::size_t batch_size, std::size_t m, std::size_t k,
           std::size_t lda, hipStream_t stream = nullptr,
           const float* residual = nullptr);

  [[nodiscard]] TunedGemmCounters counters() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_HIP_TUNED_GEMM_HPP_
