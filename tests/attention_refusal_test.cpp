// Device test for the two refusals that are PR #3's whole safety property.
//
// A packed forward scores several documents in one launch. Every guard here
// exists so that a pack can never fall back to a route that reads the whole
// causal prefix: that route returns plausible scores over the previous
// document's keys, which is wrong-scores-with-no-error and nothing downstream
// can see it.
//
//   1. a pack with a null `max_score_window` is `std::invalid_argument`
//      naming `max_score_window` - the same value sizes the route choice and
//      the LDS score row, so 0 under-allocates shared memory;
//   2. a pack whose longest document exceeds `kMaxScoreKeys`
//      (64*1024/sizeof(float) - 256 = 16128 keys) throws instead of running.
//
// Registered in the HIP flavor list (extension.cmake) with requires
// ["hip","testing"]: the launcher is compiled into the device tier, so the
// CPU-only flavors cannot link it. On a non-HIP configure these two throws are
// not compiled at all and the python mirror
// (tests/harness/attention_reference.py) is the only gate over them.
//
//   ctest --test-dir build -L qwen3-reranker-4b -R attention --output-on-failure

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/hip/kernels/ops.hpp"  // gufo::qwen3_reranker::hip (P1)

namespace {

constexpr std::uint32_t kHeads = 2;
constexpr std::uint32_t kKvHeads = 1;
constexpr std::uint32_t kHeadDim = 256;   // the shape the ext table accepts
constexpr std::uint32_t kMaxScoreKeys = 64 * 1024 / sizeof(float) - 256;

int failures = 0;

void Check(bool condition, const char* message) {
  if (!condition) {
    std::printf("FAIL %s\n", message);
    ++failures;
  }
}

void expect_throws(const char* what, const std::string& must_name, auto&& call) {
  try {
    call();
    std::printf("FAIL %s: no exception - the pack ran\n", what);
    ++failures;
  } catch (const std::invalid_argument& e) {
    const std::string text = e.what();
    if (text.find(must_name) == std::string::npos) {
      std::printf("FAIL %s: invalid_argument does not name %s: %s\n", what,
                  must_name.c_str(), text.c_str());
      ++failures;
    } else {
      std::printf("ok   %s: invalid_argument names %s\n", what, must_name.c_str());
    }
  } catch (const std::exception& e) {
    std::printf("FAIL %s: wrong exception type: %s\n", what, e.what());
    ++failures;
  }
}

// Every operand lives in device memory, the row-key array included: the kernel
// indexes row_key_begin[t] on-device (attention_batched.hip:74) exactly as the
// runner hipMemcpy's pack.row_key_begin into device scratch before every
// forward (runner.cpp:547). A host array there is an async GPU fault the test
// would print ok over. The kernel reads the FP16 cache whenever the FP32 cache
// is null, so a null cache pair is the same class of bug.
struct Device {
  float* q{nullptr};
  float* out{nullptr};
  __half* k_cache{nullptr};
  __half* v_cache{nullptr};
  float* k{nullptr};
  float* v{nullptr};
  std::uint32_t* row_keys{nullptr};
  std::size_t q_bytes{0};
  std::size_t kv_bytes{0};
  std::size_t kv_f32_bytes{0};

  [[nodiscard]] bool Allocate(std::size_t rows) {
    q_bytes = rows * kHeads * kHeadDim * sizeof(float);
    kv_bytes = rows * kKvHeads * kHeadDim * sizeof(__half);
    kv_f32_bytes = rows * kKvHeads * kHeadDim * sizeof(float);
    return hipMalloc(&q, q_bytes) == hipSuccess &&
           hipMalloc(&out, q_bytes) == hipSuccess &&
           hipMalloc(&k_cache, kv_bytes) == hipSuccess &&
           hipMalloc(&v_cache, kv_bytes) == hipSuccess &&
           hipMalloc(&k, kv_f32_bytes) == hipSuccess &&
           hipMalloc(&v, kv_f32_bytes) == hipSuccess &&
           hipMalloc(&row_keys, rows * sizeof(std::uint32_t)) == hipSuccess;
  }
  [[nodiscard]] bool Zero() {
    return hipMemset(q, 0, q_bytes) == hipSuccess &&
           hipMemset(out, 0, q_bytes) == hipSuccess &&
           hipMemset(k_cache, 0, kv_bytes) == hipSuccess &&
           hipMemset(v_cache, 0, kv_bytes) == hipSuccess;
  }
  [[nodiscard]] bool Upload(const std::vector<std::uint32_t>& host_row_keys,
                            const std::vector<float>& host_k,
                            const std::vector<float>& host_v) {
    return hipMemcpy(row_keys, host_row_keys.data(),
                     host_row_keys.size() * sizeof(std::uint32_t),
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(k, host_k.data(), kv_f32_bytes,
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(v, host_v.data(), kv_f32_bytes,
                     hipMemcpyHostToDevice) == hipSuccess;
  }
  void Free() {
    (void)hipFree(q);
    (void)hipFree(out);
    (void)hipFree(k_cache);
    (void)hipFree(v_cache);
    (void)hipFree(k);
    (void)hipFree(v);
    (void)hipFree(row_keys);
  }
};

// One packed batch of two documents: rows 0..2 see keys 0..2, rows 3..5 see
// only keys 3..5. `window` is what the runner passes as max_score_window, and
// the tail order is the narrowed launcher's (transplant-map §11).
void launch_pack(const Device& device, float* k, float* v,
                 const std::uint32_t* row_keys, std::size_t rows,
                 std::size_t window) {
  gufo::qwen3_reranker::hip::LaunchBatchedAttention(
      device.q, k, v, device.k_cache, device.v_cache, device.out,
      /*layer_idx=*/0, /*start_pos=*/0, rows, rows, kHeads, kKvHeads,
      kHeadDim, row_keys, window, /*skip_kv_write=*/true, nullptr);
}

}  // namespace

int main() {
  const std::uint32_t row_keys[6] = {0, 0, 0, 3, 3, 3};
  const std::size_t rows = 6;
  std::vector<float> k(rows * kKvHeads * kHeadDim, 0.02f);
  std::vector<float> v(rows * kKvHeads * kHeadDim, 0.03f);

  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::printf("SKIP attention_refusal: no usable HIP device\n");
    return 77;
  }
  // A device is present from here on, so any failed allocation or upload is a
  // real failure - launching over a null operand would fault, and the whole
  // point of this gate is that it never prints ok over a faulting GPU.
  Device device;
  if (!device.Allocate(rows) || !device.Zero() ||
      !device.Upload(std::vector<std::uint32_t>(row_keys, row_keys + rows),
                     k, v)) {
    device.Free();
    std::printf("FAIL attention_refusal: device allocation or upload failed\n");
    return EXIT_FAILURE;
  }

  // Guard 1: window 0 under a pack is a refusal, and it says which parameter.
  expect_throws("pack_with_zero_window", "max_score_window",
                [&] { launch_pack(device, device.k, device.v, device.row_keys,
                                  rows, 0); });

  // Guard 2: a pack whose longest document does not fit the LDS score-row
  // budget must throw. The launcher sizes the route by the window alone, so
  // 16128 keys still fits (64512 B in 64 KiB less the 1024 B reserve) and
  // only 16129 flips it to the online route the pack cannot use; head_dim
  // stays 256 or the GQA guard answers first.
  expect_throws("pack_window_past_lds_budget", "16128",
                [&] { launch_pack(device, device.k, device.v, device.row_keys,
                                  rows, kMaxScoreKeys + 1); });

  // The honest control: a pack inside the budget with a real window runs, and
  // the sync is what makes "ran" mean the kernel completed without faulting.
  try {
    launch_pack(device, device.k, device.v, device.row_keys, rows, 3);
    Check(hipStreamSynchronize(nullptr) == hipSuccess,
          "pack_within_budget: device faulted after the launch");
    std::printf("ok   pack_within_budget: launched and synced\n");
  } catch (const std::exception& e) {
    std::printf("FAIL pack_within_budget: refused a legal pack: %s\n", e.what());
    ++failures;
  }

  device.Free();

  std::printf("%s attention refusals: %d failure(s)\n", failures ? "FAIL" : "ok",
              failures);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
