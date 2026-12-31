// The extension-owned hipBLASLt route, tested on the device. Enters through
// TunedProjectionGemm::Run — the same call the packed forward makes — and
// pins the four decisions the route makes: an admitted shape is served by
// hipBLASLt with correct numbers, a new batch length replays the (m, k) memo
// instead of searching again, a shape below the arena boundary or refused by
// the library falls through with a false return (the caller keeps hipBLAS),
// the residual fold (beta = 1, C == D) serves the o_proj/down_proj legs
// bit-exactly, and the counters the operator's bench greps track those
// decisions exactly.
// Skips with 77 where there is no device.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <iostream>
#include <string>
#include <vector>

#include "src/hip/tuned_gemm.hpp"
#include "src/hip/weight_pitch.hpp"

namespace reranker = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_4b_tuned_gemm_test: " << message << '\n';
    std::exit(1);
  }
}

int Skip(const std::string& reason) {
  std::cout << "SKIP qwen3_reranker_4b_tuned_gemm_test: " << reason << '\n';
  return 77;
}

// Deterministic LCG so a failure reproduces on any box.
float NextValue(std::uint32_t& state) {
  state = state * 1664525U + 1013904223U;
  return (static_cast<float>(state >> 8) / 8388608.0F) - 1.0F;
}

std::vector<hip_bfloat16> MakeBf16(std::size_t count, std::uint32_t seed) {
  std::vector<hip_bfloat16> values(count);
  std::uint32_t state = seed;
  for (auto& value : values) {
    value = static_cast<hip_bfloat16>(NextValue(state));
  }
  return values;
}

// BF16 is the high half of an FP32, so the read converts by bit shift — the
// same host-side widening `UploadGains` uses in the runner. The HIP intrinsic
// `__bfloat162float` is device-only in this toolchain, and this oracle runs on
// the host on purpose: it must not share a code path with the kernel.
[[nodiscard]] float Bf16ToFloat(hip_bfloat16 value) {
  const auto widened =
      static_cast<std::uint32_t>(
          *reinterpret_cast<const std::uint16_t*>(&value)) <<
      16;
  float converted = 0.0F;
  std::memcpy(&converted, &widened, sizeof(converted));
  return converted;
}

// fp32 accumulation over the bf16-rounded operands: the same arithmetic the
// route declares (COMPUTE_32F), so a matching kernel lands within a few fp32
// rounding steps and any different accumulation order shows up.
std::vector<float> Oracle(const std::vector<hip_bfloat16>& a,
                          const std::vector<hip_bfloat16>& x,
                          std::size_t batch_size, std::size_t m,
                          std::size_t k) {
  std::vector<float> y(batch_size * m, 0.0F);
  for (std::size_t b = 0; b < batch_size; ++b) {
    for (std::size_t row = 0; row < m; ++row) {
      float sum = 0.0F;
      for (std::size_t col = 0; col < k; ++col) {
        sum += Bf16ToFloat(a[row * k + col]) * Bf16ToFloat(x[b * k + col]);
      }
      y[b * m + row] = sum;
    }
  }
  return y;
}

struct Device {
  void* a{nullptr};
  void* x{nullptr};
  float* y{nullptr};

  [[nodiscard]] bool Allocate(std::size_t a_bytes, std::size_t x_bytes,
                              std::size_t y_bytes) {
    return hipMalloc(&a, a_bytes) == hipSuccess &&
           hipMalloc(&x, x_bytes) == hipSuccess &&
           hipMalloc(&y, y_bytes) == hipSuccess;
  }
  void Free() {
    hipFree(a);
    hipFree(x);
    hipFree(y);
  }
};

}  // namespace

int main() {
  reranker::TunedProjectionGemm gemm;

  // The admitted-shape decision and its numerics: m = k = 1024, batch 2 —
  // the arena boundary exactly, the smallest shape the route must take.
  const std::size_t m = 1024;
  const std::size_t k = 1024;
  const std::size_t batch = 2;
  const auto host_a = MakeBf16(m * k, 20261213U);
  const auto host_x = MakeBf16(batch * k, 999331U);

  Device device;
  if (!device.Allocate(host_a.size() * sizeof(hip_bfloat16),
                       host_x.size() * sizeof(hip_bfloat16),
                       batch * m * sizeof(float))) {
    device.Free();
    return Skip("no usable HIP device");
  }
  if (hipMemcpy(device.a, host_a.data(),
                host_a.size() * sizeof(hip_bfloat16),
                hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(device.x, host_x.data(),
                host_x.size() * sizeof(hip_bfloat16),
                hipMemcpyHostToDevice) != hipSuccess) {
    device.Free();
    return Skip("device memcpy failed");
  }

  Check(gemm.Run(device.a, device.x, device.y, batch, m, k, k),
        "an admitted shape (batch 2, m 1024, k 1024) must take the route");
  Check(hipDeviceSynchronize() == hipSuccess, "sync after the route dispatch");
  std::vector<float> host_y(batch * m, 0.0F);
  Check(hipMemcpy(host_y.data(), device.y, host_y.size() * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess,
        "readback after the route dispatch");
  const auto expected = Oracle(host_a, host_x, batch, m, k);
  for (std::size_t i = 0; i < host_y.size(); ++i) {
    Check(std::fabs(host_y[i] - expected[i]) < 5e-2F,
          "route output drifted from the fp32 accumulation oracle");
  }
  auto counters = gemm.counters();
  Check(counters.dispatches == 1, "first admitted dispatch counts once");
  Check(counters.heuristic_resolutions == 1,
        "the first admitted shape resolves by heuristic exactly once");
  Check(counters.shape_reuses == 0, "nothing to replay on the first shape");
  Check(counters.cache_hits == 0,
        "the first dispatch installs the plan, it does not hit it");

  // A new pack length on the same (m, k): the memo replays, the heuristic
  // search does not run again. This is the decision the fused forward pays
  // for on nearly every request.
  const std::size_t batch2 = 3;
  const auto host_x2 = MakeBf16(batch2 * k, 55501U);
  Device wide;
  Check(wide.Allocate(1, host_x2.size() * sizeof(hip_bfloat16),
                      batch2 * m * sizeof(float)),
        "device alloc for the replay batch");
  Check(hipMemcpy(wide.x, host_x2.data(),
                  host_x2.size() * sizeof(hip_bfloat16),
                  hipMemcpyHostToDevice) == hipSuccess,
        "upload the replay batch");
  Check(gemm.Run(device.a, wide.x, wide.y, batch2, m, k, k),
        "a new batch length on a known (m, k) must take the route");
  Check(hipDeviceSynchronize() == hipSuccess, "sync after the replay dispatch");
  counters = gemm.counters();
  Check(counters.dispatches == 2, "the replay dispatches");
  Check(counters.heuristic_resolutions == 1,
        "the replay must not run a second heuristic search for (m, k)");
  Check(counters.shape_reuses == 1, "the replay counts once in the memo");
  Check(counters.cache_hits == 0, "a memo replay is not a plan cache hit");

  // Back to the first batch length: the installed plan serves it.
  Check(gemm.Run(device.a, device.x, device.y, batch, m, k, k),
        "the installed plan must serve the first batch length");
  counters = gemm.counters();
  Check(counters.cache_hits == 1, "the second same-shape dispatch hits the plan");
  Check(counters.heuristic_resolutions == 1 && counters.shape_reuses == 1,
        "serving a cached plan searches and replays nothing");

  // A different (m, k) gets its own single search — one heuristic per shape,
  // not one per call and not one per process.
  const std::size_t m2 = 2048;
  const auto host_a2 = MakeBf16(m2 * k, 7U);
  Device second;
  Check(second.Allocate(host_a2.size() * sizeof(hip_bfloat16), 1,
                        batch * m2 * sizeof(float)),
        "device alloc for the second shape");
  Check(hipMemcpy(second.a, host_a2.data(),
                  host_a2.size() * sizeof(hip_bfloat16),
                  hipMemcpyHostToDevice) == hipSuccess,
        "upload the second shape weights");
  Check(gemm.Run(second.a, device.x, second.y, batch, m2, k, k),
        "the second admitted shape must take the route");
  counters = gemm.counters();
  Check(counters.heuristic_resolutions == 2,
        "a second (m, k) earns exactly one more heuristic search");
  Check(gemm.Run(second.a, wide.x, wide.y, batch2, m2, k, k),
        "the second shape must replay its memo at a new batch length");
  counters = gemm.counters();
  Check(counters.heuristic_resolutions == 2, "the second shape replays, never re-searches");
  Check(counters.shape_reuses == 2, "both memos have replayed once");

  // Below the arena boundary the route refuses and touches no counter: batch
  // 1 (a single-document pack), then a narrow m, then a narrow k.
  const auto before_refusals = gemm.counters();
  Check(!gemm.Run(device.a, device.x, device.y, 1, m, k, k),
        "batch 1 must stay on hipBLAS");
  Check(!gemm.Run(device.a, device.x, device.y, batch, 512, k, k),
        "m below 1024 must stay on hipBLAS");
  Check(!gemm.Run(device.a, device.x, device.y, batch, m, 512, 512),
        "k below 1024 must stay on hipBLAS");
  const auto after_refusals = gemm.counters();
  Check(before_refusals.dispatches == after_refusals.dispatches &&
            before_refusals.heuristic_resolutions ==
            after_refusals.heuristic_resolutions &&
            before_refusals.shape_reuses == after_refusals.shape_reuses &&
            before_refusals.cache_hits == after_refusals.cache_hits,
        "a refused shape must not move any route counter");

  // Null operands are refused, not launched: the stock fall-through keeps
  // its existing null-operand behavior untouched.
  Check(!gemm.Run(nullptr, device.x, device.y, batch, m, k, k),
        "a null weight operand must be refused");
  Check(!gemm.Run(device.a, nullptr, device.y, batch, m, k, k),
        "a null activation operand must be refused");
  Check(!gemm.Run(device.a, device.x, nullptr, batch, m, k, k),
        "a null output operand must be refused");
  Check(gemm.counters().dispatches == after_refusals.dispatches,
        "null operands must not dispatch");

  // ---- Plan database ladder. GUFO_HIPBLASLT_PLAN_CACHE is the production
  // knob and is read at TunedProjectionGemm construction, so this section
  // builds a second route with the variable pointed at the real shipped
  // database. (1024, 2560) is the kv projection recorded there at algorithm
  // 1254; batches 1664 and 3328 are the recorded ladder's first rungs, so
  // the replay validation runs against exactly the shapes the tuner
  // measured. The variable is unset again on the way out.
  {
    const std::string db_path = std::string(GUFO_RERANK_PLAN_DB_DIR) +
                                "/gfx1151-quantized-ladder.bin";
    setenv("GUFO_HIPBLASLT_PLAN_CACHE", db_path.c_str(), 1);
    const std::size_t db_m = 1024;
    const std::size_t db_k = 2560;
    const std::size_t db_batch = 1664;
    const std::size_t wide_batch = 3328;
    const auto db_a = MakeBf16(2048 * db_k, 808U);  // holds m=db_m and m=2048
    const auto db_x = MakeBf16(wide_batch * db_k, 1234U);
    Device recorded;
    Check(recorded.Allocate(db_a.size() * sizeof(hip_bfloat16),
                            db_x.size() * sizeof(hip_bfloat16),
                            wide_batch * 2048 * sizeof(float)),
          "device alloc for the recorded shapes");
    Check(hipMemcpy(recorded.a, db_a.data(),
                    db_a.size() * sizeof(hip_bfloat16),
                    hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(recorded.x, db_x.data(),
                        db_x.size() * sizeof(hip_bfloat16),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload the recorded-shape operands");
    reranker::TunedProjectionGemm db_gemm;
    Check(db_gemm.Run(recorded.a, recorded.x, recorded.y, db_batch, db_m, db_k, db_k),
          "a shape the database covers must take the route");
    auto dc = db_gemm.counters();
    Check(dc.heuristic_resolutions == 0,
          "a covered shape must not run a heuristic search");
    Check(dc.database_replays == 1,
          "the first dispatch replays the stored record");
    Check(dc.shape_reuses == 0,
          "a record replay is not an in-process memo reuse");
    Check(
        db_gemm.Run(recorded.a, recorded.x, recorded.y, wide_batch, db_m, db_k, db_k),
        "the next rung of the recorded batch ladder must take the route");
    dc = db_gemm.counters();
    Check(dc.database_replays == 2 && dc.heuristic_resolutions == 0,
          "the second batch replays the same record, still no search");
    // A shape the five-record shape set does not carry: heuristic, and the
    // record count stays where it was.
    Check(db_gemm.Run(recorded.a, recorded.x, recorded.y, db_batch, 2048, db_k, db_k),
          "an uncovered shape must still take the route");
    dc = db_gemm.counters();
    Check(dc.heuristic_resolutions == 1 && dc.database_replays == 2,
          "an uncovered shape resolves by heuristic without touching records");

    // A record naming an algorithm this box's library cannot resolve (the
    // shipped bytes with the first record's algorithm id overwritten): the
    // seed refuses it visibly and the heuristic serves the shape instead.
    std::ifstream db_file(db_path, std::ios::binary);
    std::ostringstream db_bytes;
    db_bytes << db_file.rdbuf();
    auto corrupt = db_bytes.str();
    const std::size_t fingerprint_size =
        static_cast<unsigned char>(corrupt[12]) |
        (static_cast<unsigned char>(corrupt[13]) << 8);
    // First record's algorithm id: header (magic 8, schema 4, fp len 4, fp,
    // hip 4, lt 4, count 4) plus batch 8, m 8, k 8, dtype 4.
    const std::size_t algo_offset = 28 + fingerprint_size + 28;
    corrupt.replace(algo_offset, 4, "\xe6\x14\x0f\x00", 4);  // 987654
    const auto corrupt_path =
        std::filesystem::temp_directory_path() / "gufo-bogus-plans.bin";
    std::ofstream corrupt_out(corrupt_path, std::ios::binary);
    corrupt_out << corrupt;
    corrupt_out.close();
    setenv("GUFO_HIPBLASLT_PLAN_CACHE", corrupt_path.c_str(), 1);
    reranker::TunedProjectionGemm bogus_gemm;
    Check(bogus_gemm.Run(recorded.a, recorded.x, recorded.y, db_batch, db_m,
                         db_k, db_k),
          "a refused record must not break the route");
    const auto bc = bogus_gemm.counters();
    Check(bc.database_replays == 0 && bc.heuristic_resolutions == 1,
          "an unresolvable record falls through to the heuristic");
    unsetenv("GUFO_HIPBLASLT_PLAN_CACHE");
    recorded.Free();
  }

  // ---- Pitched A (this arm): the layout-only claim. The same operand bytes
  // laid out at row pitch WeightPitch(k) with zeroed padding must return
  // bit-identical numbers to the contiguous run. Each layout gets its own
  // route instance: the plan cache keys (batch, m, k) and one process runs
  // one upload policy, exactly as production does. lda changes addressing
  // only; if the library selects a different kernel for the pitched
  // alignment class, this is where the drift first shows.
  {
    const std::size_t ld = reranker::WeightPitch(k);
    Check(ld == k + 64, "the weight pitch adds 64 elements");
    Check((ld * 2U) % 16U == 0U,
          "a pitched row keeps the 16-byte vectorized-load class");
    std::vector<hip_bfloat16> pitched_a(ld * m, static_cast<hip_bfloat16>(0.0F));
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t col = 0; col < k; ++col) {
        pitched_a[row * ld + col] = host_a[row * k + col];
      }
    }
    Device pitched;
    if (!pitched.Allocate(pitched_a.size() * sizeof(hip_bfloat16),
                          host_x.size() * sizeof(hip_bfloat16),
                          batch * m * sizeof(float))) {
      pitched.Free();
      return Skip("no usable HIP device for the pitched run");
    }
    if (hipMemcpy(pitched.a, pitched_a.data(),
                  pitched_a.size() * sizeof(hip_bfloat16),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(pitched.x, host_x.data(),
                  host_x.size() * sizeof(hip_bfloat16),
                  hipMemcpyHostToDevice) != hipSuccess) {
      pitched.Free();
      return Skip("device memcpy failed for the pitched run");
    }
    std::vector<float> contiguous_y(batch * m, 0.0F);
    std::vector<float> pitched_y(batch * m, -1.0F);
    reranker::TunedProjectionGemm pitched_gemm;
    Check(gemm.Run(device.a, device.x, device.y, batch, m, k, k),
          "the contiguous layout must take the route");
    Check(pitched_gemm.Run(pitched.a, pitched.x, pitched.y, batch, m, k, ld),
          "the pitched layout must take the route");
    Check(hipDeviceSynchronize() == hipSuccess,
          "sync after the pitched dispatches");
    if (hipMemcpy(contiguous_y.data(), device.y,
                  contiguous_y.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(pitched_y.data(), pitched.y,
                  pitched_y.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      pitched.Free();
      return Skip("device readback failed for the pitched run");
    }
    Check(std::memcmp(contiguous_y.data(), pitched_y.data(),
                      contiguous_y.size() * sizeof(float)) == 0,
          "pitched A must be layout-only: bit-identical output at lda = k + 64");
    pitched.Free();
  }

  // ---- Residual fold (beta = 1, C == D): the o_proj/down_proj leg. A Run
  // with a non-null residual adds A^T X into the live output buffer in the
  // epilogue, and the result must be BIT-identical to the beta = 0 output
  // plus a host fp32 add of the same residual — same operands, same library,
  // same algorithm, so only the site of the add differs and any drift is the
  // epilogue's own. This is the contract the certified golden parity rides on.
  {
    std::vector<float> host_c(batch * m, 0.0F);
    std::uint32_t c_state = 424242U;
    for (auto& value : host_c) value = NextValue(c_state) * 4.0F;
    Check(hipMemcpy(device.y, host_c.data(), host_c.size() * sizeof(float),
                   hipMemcpyHostToDevice) == hipSuccess,
          "upload the fold residual");
    const auto dispatches_before_fold = gemm.counters().dispatches;
    Check(gemm.Run(device.a, device.x, device.y, batch, m, k, k, nullptr,
                   device.y),
          "the folded residual call must take the route");
    float* unfused_out = nullptr;
    Check(hipMalloc(reinterpret_cast<void**>(&unfused_out),
                   batch * m * sizeof(float)) == hipSuccess,
          "device alloc for the unfused leg");
    Check(gemm.Run(device.a, device.x, unfused_out, batch, m, k, k),
          "the beta = 0 leg on the same plan must take the route");
    Check(hipDeviceSynchronize() == hipSuccess, "sync after both fold legs");
    std::vector<float> folded(batch * m, 0.0F);
    std::vector<float> unfused(batch * m, 0.0F);
    Check(hipMemcpy(folded.data(), device.y, folded.size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(unfused.data(), unfused_out,
                       unfused.size() * sizeof(float),
                       hipMemcpyDeviceToHost) == hipSuccess,
          "readback of both fold legs");
    std::size_t fold_mismatches = 0;
    for (std::size_t i = 0; i < folded.size(); ++i) {
      if (folded[i] != unfused[i] + host_c[i]) ++fold_mismatches;
    }
    Check(fold_mismatches == 0,
          "the beta = 1 epilogue must be bit-identical to the fp32 add it replaces");
    Check(gemm.counters().dispatches == dispatches_before_fold + 2,
          "both fold legs count as route dispatches");
    hipFree(unfused_out);
  }

  device.Free();
  wide.Free();
  second.Free();
  std::cout << "qwen3_reranker_4b_tuned_gemm_test passed on gfx1151.\n";
  return 0;
}
