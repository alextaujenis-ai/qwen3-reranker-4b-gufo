// The STRIXLT plan-database reader, tested on the host: the extension parses
// the tuned plan cache itself (the host's parser lives behind the extension
// include boundary), so this file pins every decision the reader makes. The
// happy path is the real shipped artifact — a hand-written blob would only
// encode this test's own misunderstanding of the format. Knock-downs each
// invalidate exactly one header or record field and assert the refusal, with
// the status the operator greps (missing | invalid | incompatible) and a
// reason that names the field.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "src/hip/plan_database.hpp"

namespace db = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_4b_plan_database_test: " << message
              << '\n';
    std::exit(1);
  }
}

// The shipped database's own key, byte-for-byte (plans/README.md).
const db::PlanDatabaseKey kShippedKey{
    .hardware_fingerprint =
        "gfx1151|AMD Radeon 8060S Graphics|cu=20|wave=32|asic=0",
    .hip_runtime_version = 71626385,
    .hipblaslt_version = 100401,
};

void PutU32(std::string& out, std::uint32_t value) {
  for (int byte = 0; byte < 4; ++byte) {
    out.push_back(static_cast<char>((value >> (byte * 8)) & 0xffU));
  }
}

void PutU64(std::string& out, std::uint64_t value) {
  for (int byte = 0; byte < 8; ++byte) {
    out.push_back(static_cast<char>((value >> (byte * 8)) & 0xffU));
  }
}

void PutStr(std::string& out, const std::string& value) {
  PutU32(out, static_cast<std::uint32_t>(value.size()));
  out += value;
}

struct RecordSpec {
  std::uint64_t batch_size{1664};
  std::uint64_t m{1024};
  std::uint64_t k{2560};
  std::uint32_t data_type{1};
  std::int32_t algorithm_id{1254};
  std::string blob{24, '\x01'};  // the shipped records carry 24-byte blobs
  std::uint64_t workspace_bytes{0};
  std::uint64_t median_nanoseconds{1000};
  std::string solution_name{"Cijk_test"};
  std::string kernel_name{"kernel_test"};
};

void PutRecord(std::string& out, const RecordSpec& record) {
  PutU64(out, record.batch_size);
  PutU64(out, record.m);
  PutU64(out, record.k);
  PutU32(out, record.data_type);
  PutU32(out, static_cast<std::uint32_t>(record.algorithm_id));
  PutU32(out, static_cast<std::uint32_t>(record.blob.size()));
  out += record.blob;
  PutU64(out, record.workspace_bytes);
  PutU64(out, record.median_nanoseconds);
  PutStr(out, record.solution_name);
  PutStr(out, record.kernel_name);
}

std::string BuildDb(const db::PlanDatabaseKey& key, std::uint32_t schema,
                    const std::vector<RecordSpec>& records) {
  std::string out("STRIXLT\0", 8);  // the magic includes its NUL byte
  PutU32(out, schema);
  PutStr(out, key.hardware_fingerprint);
  PutU32(out, key.hip_runtime_version);
  PutU32(out, key.hipblaslt_version);
  PutU32(out, static_cast<std::uint32_t>(records.size()));
  for (const auto& record : records) {
    PutRecord(out, record);
  }
  return out;
}

db::PlanDatabaseStatus ParseStatus(const std::string& bytes,
                                   const db::PlanDatabaseKey& key) {
  return db::ParsePlanDatabase(bytes, key).status;
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
  // Success first: the real shipped artifact parses to the shape set the
  // tuned route expects — 25 records over 5 (m, k) pairs, all algorithm 1254,
  // every workspace zero.
  const std::string shipped_path =
      std::string(GUFO_RERANK_PLAN_DB_DIR) + "/gfx1151-quantized-ladder.bin";
  const auto shipped = db::ParsePlanDatabase(ReadFile(shipped_path),
                                             kShippedKey);
  Check(shipped.status == db::PlanDatabaseStatus::kLoaded,
        "the shipped database must load under its own key");
  Check(shipped.records.size() == 25, "the shipped database has 25 records");
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> shapes;
    for (const auto& record : shipped.records) {
      Check(record.algorithm_id == 1254, "every shipped record names 1254");
      Check(record.workspace_bytes == 0,
            "every shipped record asks for zero workspace");
      const std::pair shape{record.m, record.k};
      bool seen = false;
      for (const auto& known : shapes) {
        seen = seen || known == shape;
      }
      if (!seen) {
        shapes.push_back(shape);
      }
    }
    Check(shapes.size() == 5, "the shipped database covers 5 (m, k) shapes");
  }

  // A synthetic happy path round-trips every field.
  const auto good = BuildDb(kShippedKey, 1, {RecordSpec{},
                                             RecordSpec{.batch_size = 3328,
                                                        .m = 2560,
                                                        .k = 4096}});
  const auto parsed = db::ParsePlanDatabase(good, kShippedKey);
  Check(parsed.status == db::PlanDatabaseStatus::kLoaded,
        "a well-formed database loads");
  Check(parsed.records.size() == 2, "both records parse");
  Check(parsed.records[1].m == 2560 && parsed.records[1].k == 4096 &&
            parsed.records[1].algorithm_id == 1254 &&
            parsed.records[1].solution_name == "Cijk_test",
        "record fields round-trip");

  // Header knock-downs.
  auto bad_magic = good;
  bad_magic[0] = 'X';
  Check(ParseStatus(bad_magic, kShippedKey) ==
            db::PlanDatabaseStatus::kInvalid,
        "a wrong magic is invalid");
  Check(ParseStatus("SHORT", kShippedKey) == db::PlanDatabaseStatus::kInvalid,
        "a file shorter than the magic is invalid");
  Check(ParseStatus(BuildDb(kShippedKey, 2, {}), kShippedKey) ==
            db::PlanDatabaseStatus::kIncompatible,
        "an unknown schema is incompatible");
  const auto no_key = db::ParsePlanDatabase(
      good, db::PlanDatabaseKey{.hardware_fingerprint = "gfx99999",
                                .hip_runtime_version = 71626385,
                                .hipblaslt_version = 100401});
  Check(no_key.status == db::PlanDatabaseStatus::kIncompatible &&
            no_key.reason.find("expected=") != std::string::npos &&
            no_key.reason.find("found=") != std::string::npos,
        "a fingerprint mismatch is incompatible and prints both sides");
  const auto wrong_hip = db::ParsePlanDatabase(
      good, db::PlanDatabaseKey{kShippedKey.hardware_fingerprint, 1, 100401});
  Check(wrong_hip.status == db::PlanDatabaseStatus::kIncompatible,
        "a runtime version mismatch is incompatible");

  // Record knock-downs: each invalidates one field of one valid record.
  const auto truncates = good.substr(0, good.size() - 3);
  Check(ParseStatus(truncates, kShippedKey) ==
            db::PlanDatabaseStatus::kInvalid,
        "a record truncated mid-field is invalid");
  Check(ParseStatus(good + "junk", kShippedKey) ==
            db::PlanDatabaseStatus::kInvalid,
        "trailing bytes after the last record are invalid");
  auto too_many = BuildDb(kShippedKey, 1, {});
  const std::size_t count_offset = 8 + 4 + 4 +
                                   kShippedKey.hardware_fingerprint.size() +
                                   4 + 4;  // magic, schema, len, fp, hip, lt
  for (int byte = 0; byte < 4; ++byte) {
    too_many[count_offset + byte] =
        static_cast<char>((4097U >> (byte * 8)) & 0xffU);
  }
  Check(ParseStatus(too_many, kShippedKey) == db::PlanDatabaseStatus::kInvalid,
        "a count above the record ceiling is invalid");
  struct FieldCase {
    const char* what;
    void (*mutate)(RecordSpec&);
  };
  const FieldCase cases[] = {
      {"batch zero", [](RecordSpec& r) { r.batch_size = 0; }},
      {"m zero", [](RecordSpec& r) { r.m = 0; }},
      {"k zero", [](RecordSpec& r) { r.k = 0; }},
      {"non-bf16 dtype", [](RecordSpec& r) { r.data_type = 2; }},
      {"negative algorithm id", [](RecordSpec& r) { r.algorithm_id = -1; }},
      {"empty blob", [](RecordSpec& r) { r.blob.clear(); }},
      {"oversize blob", [](RecordSpec& r) { r.blob.assign(65, '\x02'); }},
      // 1<<30 is the host's bound: <= passes, one byte more refuses.
      {"oversize workspace",
       [](RecordSpec& r) { r.workspace_bytes = (1ULL << 30) + 1; }},
  };
  for (const auto& field : cases) {
    RecordSpec mutated{};
    field.mutate(mutated);
    Check(ParseStatus(BuildDb(kShippedKey, 1,
                              {RecordSpec{.batch_size = 7}, mutated}),
                      kShippedKey) == db::PlanDatabaseStatus::kInvalid,
          field.what);
  }
  Check(ParseStatus(BuildDb(kShippedKey, 1, {RecordSpec{}, RecordSpec{}}),
                    kShippedKey) == db::PlanDatabaseStatus::kInvalid,
        "a duplicate (batch, m, k) record is invalid");

  // Path resolution: the env var wins, the default home is the fallback,
  // and an unreadable candidate is not_found naming the path tried.
  const char* const kEnv = "GUFO_HIPBLASLT_PLAN_CACHE";
  const std::filesystem::path temp =
      std::filesystem::temp_directory_path() / "gufo-plan-db-test";
  std::filesystem::create_directories(temp);
  const auto temp_db = temp / "plans.bin";
  {
    std::ofstream out(temp_db, std::ios::binary);
    out << good;
  }
  setenv(kEnv, temp_db.c_str(), 1);
  const auto from_env = db::LoadPlanDatabase(kShippedKey);
  Check(from_env.status == db::PlanDatabaseStatus::kLoaded &&
            from_env.path == temp_db.string() &&
            from_env.records.size() == 2,
        "GUFO_HIPBLASLT_PLAN_CACHE names the file that loads");
  setenv(kEnv, (temp / "absent.bin").c_str(), 1);
  const auto missing = db::LoadPlanDatabase(kShippedKey);
  Check(missing.status == db::PlanDatabaseStatus::kNotFound &&
            missing.path.find("absent.bin") != std::string::npos,
        "an unreadable env path is not_found naming the path");
  unsetenv(kEnv);
  // With the env var unset the loader resolves to the default tuning home,
  // so the status depends on whether this box is provisioned: a bare box
  // reports not_found, a tuned box loads the shipped cache. What this pins is
  // the resolution itself, so it reads the same on either box.
  const std::string kDefaultHome = "/opt/gufo/tuning/plans.bin";
  const auto no_env = db::LoadPlanDatabase(kShippedKey);
  Check(no_env.path == kDefaultHome,
        "env unset resolves to the default tuning home");
  const bool provisioned = std::filesystem::exists(kDefaultHome);
  Check(no_env.status == (provisioned ? db::PlanDatabaseStatus::kLoaded
                                       : db::PlanDatabaseStatus::kNotFound),
        provisioned ? "a provisioned box loads the default home"
                    : "an unprovisioned box reports not_found");
  // A mistyped env pointing at an impossible file must fail at once, not
  // buffer it: a sparse file past the size ceiling refuses with reason=size.
  const auto huge_db = temp / "huge.bin";
  std::filesystem::create_directory(temp);  // idempotent
  {
    std::ofstream huge(huge_db, std::ios::binary);
    huge << "x";
    huge.flush();
  }
  std::filesystem::resize_file(huge_db, 134ULL * 1024 * 1024);
  setenv(kEnv, huge_db.c_str(), 1);
  const auto too_big = db::LoadPlanDatabase(kShippedKey);
  Check(too_big.status == db::PlanDatabaseStatus::kInvalid &&
            too_big.reason == "size",
        "a file past the size ceiling is invalid with reason=size");
  std::filesystem::remove(huge_db);
  unsetenv(kEnv);
  std::cout << "qwen3_reranker_4b_plan_database_test passed.\n";
  return 0;
}
