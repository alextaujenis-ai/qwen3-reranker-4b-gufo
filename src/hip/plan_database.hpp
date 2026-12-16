#ifndef GUFO_QWEN3_RERANKER_HIP_PLAN_DATABASE_HPP_
#define GUFO_QWEN3_RERANKER_HIP_PLAN_DATABASE_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace gufo::qwen3_reranker {

/// One tuned algorithm record from the STRIXLT plan database written by the
/// host's tuner (`hipblaslt_plan_database.cpp` at the core tree). v0.42.0 does
/// expose core's reader on the extension surface, as
/// `<gufo/ext/experimental/hipblaslt_plan_database.hpp>`
/// (`include/gufo/ext/SURFACE`:30, with `LoadHipblasLtPlanDatabase` and
/// `ResolveHipblasLtPlanDatabasePath`), but this extension carries its own
/// reader for the same byte format: the replay path here validates the records
/// against what its own library resolves and refuses an opaque blob it did not
/// write. Adopting core's loader is an open follow-up, not a constraint. Only
/// the fields the replay path consumes are kept: the algorithm is re-established
/// from `algorithm_id` (the stable solution index), never from the opaque
/// `algorithm_blob`, whose 24 bytes were written by the tuning process and
/// are not the 64-byte `hipblasLtMatmulAlgo_t` a second process would need.
/// The names are kept because the seed-time validation compares them against
/// what this process's library resolves for that index.
struct PlanRecord {
  std::uint64_t batch_size{0};
  std::uint64_t m{0};
  std::uint64_t k{0};
  std::int32_t algorithm_id{-1};
  std::uint64_t workspace_bytes{0};
  std::string solution_name;
  std::string kernel_name;
};

/// The environment a database was recorded for. A record replayed into a
/// different device, ROCm runtime, or hipBLASLt build is a different kernel
/// book, so the whole key must match before any record is trusted.
struct PlanDatabaseKey {
  std::string hardware_fingerprint;
  std::uint32_t hip_runtime_version{0};
  std::uint32_t hipblaslt_version{0};

  [[nodiscard]] bool operator==(const PlanDatabaseKey&) const = default;
};

/// `not_found` is the core's own word for "no readable database"
/// (`DatabaseLoadStatusName` at the core tree); the extension keeps the same
/// vocabulary so one journal carries one name per state.
enum class PlanDatabaseStatus : std::uint8_t {
  kLoaded,
  kNotFound,
  kInvalid,
  kIncompatible,
};

struct PlanDatabaseResult {
  PlanDatabaseStatus status{PlanDatabaseStatus::kInvalid};
  /// The file consulted; empty when no candidate path existed to try.
  std::string path;
  std::vector<PlanRecord> records;
  /// Why the database was refused, naming the field or the both-sides key
  /// mismatch; empty when loaded.
  std::string reason;
};

/// Parses one STRIXLT buffer. Mirrors the host validator exactly: magic and
/// schema first (an unknown schema is incompatible, not invalid), then every
/// record's bounds (batch > 0, m > 0, k > 0, bf16 dtype, algorithm_id >= 0,
/// 1..64-byte blob, workspace <= 1 GiB, no duplicate (batch, m, k, dtype),
/// no trailing bytes); one bad record invalidates the whole file, as on the
/// host. The key is compared last, so a corrupt file reports `invalid` even
/// under the wrong key.
[[nodiscard]] PlanDatabaseResult ParsePlanDatabase(
    const std::string& bytes, const PlanDatabaseKey& expected_key);

/// Resolves the path and parses: `GUFO_HIPBLASLT_PLAN_CACHE` names the file
/// when set, else the default tuning home `/opt/gufo/tuning/plans.bin`; an
/// unreadable candidate is `not_found` naming the path tried. This is the
/// contract plans/README.md advertises.
[[nodiscard]] PlanDatabaseResult LoadPlanDatabase(
    const PlanDatabaseKey& expected_key);

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_HIP_PLAN_DATABASE_HPP_
