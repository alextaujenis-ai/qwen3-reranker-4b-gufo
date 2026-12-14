// Reads the STRIXLT tuned plan database (see plan_database.hpp for what is
// kept and why). The byte format is the host tuner's: magic "STRIXLT\0",
// u32 schema, string hardware fingerprint, u32 hip runtime version, u32
// hipBLASLt version, u32 record count, then per record u64 batch, u64 m,
// u64 k, u32 dtype, i32 algorithm id, u32-len blob (1..64 bytes), u64
// workspace, u64 median nanoseconds, and two u32-len strings — all
// little-endian, terminated exactly at the last record. Every bound and
// refusal mirrors the host validator (`hipblaslt_plan_database.cpp` at the
// core tree) so a file the host accepts and a file this reader accept are
// the same set of files.

#include "src/hip/plan_database.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace gufo::qwen3_reranker {
namespace {

constexpr char kMagic[] = {'S', 'T', 'R', 'I',
                           'X', 'L', 'T', '\0'};
constexpr std::uint32_t kSchemaVersion = 1;
constexpr std::uint32_t kBf16DataType = 1;
constexpr std::uint32_t kMaxRecords = 4096;
constexpr std::uint32_t kMaxStringBytes = 16 * 1024;
constexpr std::uint32_t kMaxAlgorithmBlobBytes = 64;
constexpr std::uint64_t kMaxWorkspaceBytes = 1ULL << 30;
// A conforming database cannot exceed its header plus kMaxRecords worst-case
// records: 4096 * (40 + 64-blob + 2 * (4 + 16 KiB) strings) + ~16 KiB header
// is ~129 MiB, so 133 MiB refuses every impossible file with headroom. The
// bound exists so a mistyped GUFO_HIPBLASLT_PLAN_CACHE pointing at some huge
// file fails at once instead of buffering it into memory at start-up.
constexpr std::uint64_t kMaxFileBytes = 133ULL * 1024 * 1024;

// Little-endian cursor over the whole file; every read is bounds-checked and
// nothing past the end is ever produced, so a truncated file refuses rather
// than reading uninitialized memory.
class Cursor {
public:
  explicit Cursor(const std::string& bytes) : bytes_(bytes) {}

  [[nodiscard]] bool TakeRaw(std::size_t count, std::string* out) {
    if (count > bytes_.size() - offset_) {
      return false;
    }
    out->assign(bytes_, offset_, count);
    offset_ += count;
    return true;
  }

  [[nodiscard]] bool TakeU32(std::uint32_t* out) {
    std::uint64_t value = 0;
    if (!TakeInteger(4, &value)) {
      return false;
    }
    *out = static_cast<std::uint32_t>(value);
    return true;
  }

  [[nodiscard]] bool TakeU64(std::uint64_t* out) {
    return TakeInteger(8, out);
  }

  [[nodiscard]] bool TakeString(std::string* out, std::uint32_t max_bytes) {
    std::uint32_t size = 0;
    return TakeU32(&size) && size <= max_bytes && TakeRaw(size, out);
  }

  [[nodiscard]] bool at_end() const { return offset_ == bytes_.size(); }

private:
  [[nodiscard]] bool TakeInteger(std::size_t width, std::uint64_t* out) {
    std::uint64_t value = 0;
    for (std::size_t byte = 0; byte < width; ++byte) {
      if (offset_ + byte >= bytes_.size()) {
        return false;
      }
      value |= static_cast<std::uint64_t>(
                   static_cast<unsigned char>(bytes_[offset_ + byte]))
               << (byte * 8);
    }
    offset_ += width;
    *out = value;
    return true;
  }

  const std::string& bytes_;
  std::size_t offset_{0};
};

std::string KeyText(const PlanDatabaseKey& key) {
  std::ostringstream out;
  out << key.hardware_fingerprint << "|hip=" << key.hip_runtime_version
      << "|lt=" << key.hipblaslt_version;
  return out.str();
}

}  // namespace

PlanDatabaseResult ParsePlanDatabase(const std::string& bytes,
                                     const PlanDatabaseKey& expected_key) {
  PlanDatabaseResult result;
  Cursor cursor(bytes);
  std::string magic;
  std::uint32_t schema = 0;
  PlanDatabaseKey found_key;
  std::uint32_t record_count = 0;
  if (!cursor.TakeRaw(sizeof(kMagic), &magic) ||
      magic.compare(0, sizeof(kMagic), kMagic, sizeof(kMagic)) != 0 ||
      !cursor.TakeU32(&schema) ||
      !cursor.TakeString(&found_key.hardware_fingerprint, kMaxStringBytes) ||
      !cursor.TakeU32(&found_key.hip_runtime_version) ||
      !cursor.TakeU32(&found_key.hipblaslt_version) ||
      !cursor.TakeU32(&record_count) || record_count > kMaxRecords) {
    result.status = PlanDatabaseStatus::kInvalid;
    result.reason = "header";
    return result;
  }
  if (schema != kSchemaVersion) {
    result.status = PlanDatabaseStatus::kIncompatible;
    result.reason = "schema " + std::to_string(schema);
    return result;
  }
  for (std::uint32_t index = 0; index < record_count; ++index) {
    PlanRecord record;
    std::uint32_t data_type = 0;
    std::uint32_t blob_size = 0;
    std::string blob;
    std::uint64_t median_nanoseconds = 0;
    std::string solution_name;
    std::string kernel_name;
    if (!cursor.TakeU64(&record.batch_size) || !cursor.TakeU64(&record.m) ||
        !cursor.TakeU64(&record.k) || !cursor.TakeU32(&data_type)) {
      result.status = PlanDatabaseStatus::kInvalid;
      result.reason = "truncated record";
      return result;
    }
    std::uint32_t algorithm_id = 0;
    if (!cursor.TakeU32(&algorithm_id) || !cursor.TakeU32(&blob_size) ||
        blob_size == 0 || blob_size > kMaxAlgorithmBlobBytes ||
        !cursor.TakeRaw(blob_size, &blob) ||
        !cursor.TakeU64(&record.workspace_bytes) ||
        !cursor.TakeU64(&median_nanoseconds) ||
        !cursor.TakeString(&solution_name, kMaxStringBytes) ||
        !cursor.TakeString(&kernel_name, kMaxStringBytes)) {
      result.status = PlanDatabaseStatus::kInvalid;
      result.reason = "truncated record";
      return result;
    }
    record.algorithm_id = static_cast<std::int32_t>(algorithm_id);
    record.solution_name = std::move(solution_name);
    record.kernel_name = std::move(kernel_name);
    // The host rejects a duplicate (batch, m, k, dtype) anywhere in the
    // file, not just an adjacent one; the dtype is fixed to bf16 by the
    // check below, so comparing the three integer keys is equivalent.
    const auto duplicate = std::any_of(
        result.records.begin(), result.records.end(),
        [&record](const PlanRecord& seen) {
          return seen.batch_size == record.batch_size && seen.m == record.m &&
                 seen.k == record.k;
        });
    if (record.batch_size == 0 || record.m == 0 || record.k == 0 ||
        data_type != kBf16DataType || record.algorithm_id < 0 ||
        record.workspace_bytes > kMaxWorkspaceBytes || duplicate) {
      result.status = PlanDatabaseStatus::kInvalid;
      result.reason = duplicate ? "duplicate record" : "record bounds";
      return result;
    }
    result.records.push_back(std::move(record));
  }
  if (!cursor.at_end()) {
    result.status = PlanDatabaseStatus::kInvalid;
    result.reason = "trailing bytes";
    result.records.clear();
    return result;
  }
  if (!(found_key == expected_key)) {
    result.status = PlanDatabaseStatus::kIncompatible;
    result.reason = "expected=" + KeyText(expected_key) +
                    " found=" + KeyText(found_key);
    result.records.clear();
    return result;
  }
  result.status = PlanDatabaseStatus::kLoaded;
  return result;
}

PlanDatabaseResult LoadPlanDatabase(const PlanDatabaseKey& expected_key) {
  const char* const configured = std::getenv("GUFO_HIPBLASLT_PLAN_CACHE");
  const std::string path = (configured != nullptr && *configured != '\0')
                               ? configured
                               : "/opt/gufo/tuning/plans.bin";
  std::error_code filesystem_error;
  const auto file_status = std::filesystem::status(path, filesystem_error);
  const bool regular =
      !filesystem_error && std::filesystem::is_regular_file(file_status);
  const auto file_size =
      regular ? std::filesystem::file_size(path, filesystem_error) : 0ULL;
  if (file_size > kMaxFileBytes) {
    return {
        .status = PlanDatabaseStatus::kInvalid,
        .path = path,
        .records = {},
        .reason = "size",
    };
  }
  if (!regular || filesystem_error) {
    return {
        .status = PlanDatabaseStatus::kNotFound,
        .path = path,
        .records = {},
        .reason = "unreadable",
    };
  }
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    return {
        .status = PlanDatabaseStatus::kNotFound,
        .path = path,
        .records = {},
        .reason = "unreadable",
    };
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  auto result = ParsePlanDatabase(buffer.str(), expected_key);
  result.path = path;
  return result;
}

}  // namespace gufo::qwen3_reranker
