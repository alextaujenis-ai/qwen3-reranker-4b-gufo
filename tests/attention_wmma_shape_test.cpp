// Device test for the WMMA route's geometry contract: which head triples the
// matrix-core kernel is instantiated for, and what it answers when it runs.
//
// The reranker checkpoint is pinned to 32 query heads / 8 KV heads / head_dim 128
// (`src/config.cpp`, `IsPinnedRerankerShape`), and `src/hip/kernels/
// attention_policy.hpp` declares that geometry in `kAcceleratedAttentionShapes`,
// so on every production layer of every forward `LaunchQwenWmmaAttention` must
// return true and the scalar kernel must be the fallback only. Before the shape
// port the table held no row this checkpoint could match, the launcher returned
// false on every layer, and nothing in the suite could see the difference --
// a fallback that answers correctly is invisible from the scores alone.
//
// Both directions are therefore asserted:
//   * ADMIT  - every row of `kAcceleratedAttentionShapes` launches, syncs clean,
//              and agrees with the scalar route on identical operands (a kernel
//              that admits a shape it reads wrongly is worse than one that
//              refuses it). The served checkpoint is 32/8/128; 24/4/256 is core's
//              other row, kept so this table stays core's and so the dispatch is
//              provably table-driven rather than one hardcoded triple. It can
//              never be served here -- `IsPinnedRerankerShape` refuses that
//              checkpoint at create -- but the instantiation exists, so the
//              launcher admits it, and its numbers are checked too because that
//              instantiation is the one the tile was written for.
//   * REFUSE - every geometry with no instantiation returns false and emits no
//              work. The refusals are shapes the support predicate itself
//              reaches, so a false there proves the table, not a config check.
//
// Runs on a device with no checkpoint; 77 (skip) only when there is no device.
// With a device present every allocation is checked, because launching over a
// null operand is a GPU fault this gate must never print ok over.
//
//   ctest --test-dir build -L qwen3-reranker-4b -R attention --output-on-failure

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <vector>

#include "src/hip/kernels/ops.hpp"

namespace rr = gufo::qwen3_reranker::hip;

namespace {

// The served checkpoint, matching `IsPinnedRerankerShape`.
constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
// Rows deliberately not a multiple of the 32-row WMMA tile, so the tail guards
// (`local_query >= batch_size`) run on the device and not only in the source.
constexpr std::size_t kRows = 40;
constexpr std::uint32_t kMaxContext = 64;
// Buffers are sized for the widest admitted geometry (24 heads x 256 dims = 6144
// floats a row, against 32 x 128 = 4096) so both admitted shapes run against one
// allocation and neither reads outside it. The KV width is 1024 halves a row for
// both.
constexpr std::size_t kMaxRowFloats = 24 * 256;
constexpr std::size_t kMaxKvRowHalves = 1024;

// WMMA accumulates fp16 products in fp32; the scalar route converts the same
// fp16 cache to fp32 and accumulates. Both read the identical cache, so the
// spread is rounding in the fragment path only. Measured value is printed; this
// bound is the ceiling, an order of magnitude above it.
constexpr float kRouteAgreementTolerance = 1.0e-2F;

int failures = 0;

void Check(bool condition, const char* message) {
  if (!condition) {
    std::printf("FAIL %s\n", message);
    ++failures;
  }
}

struct Device {
  float* q{nullptr};
  __half* k_cache{nullptr};
  __half* v_cache{nullptr};
  float* out{nullptr};
  std::uint32_t* row_keys{nullptr};

  // Two layers of cache (`kMaxContext` positions each, the layout both kernels
  // use: `layer_idx * max_context + position`), so a launch at layer 1 reads a
  // different region than a launch at layer 0.
  [[nodiscard]] bool Allocate() {
    const std::size_t q_bytes = kRows * kMaxRowFloats * sizeof(float);
    const std::size_t kv_bytes =
        2 * kMaxContext * kMaxKvRowHalves * sizeof(__half);
    return hipMalloc(&q, q_bytes) == hipSuccess &&
           hipMalloc(&k_cache, kv_bytes) == hipSuccess &&
           hipMalloc(&v_cache, kv_bytes) == hipSuccess &&
           hipMalloc(&out, q_bytes) == hipSuccess &&
           hipMalloc(&row_keys, kRows * sizeof(std::uint32_t)) == hipSuccess;
  }

  void Free() {
    (void)hipFree(q);
    (void)hipFree(k_cache);
    (void)hipFree(v_cache);
    (void)hipFree(out);
    (void)hipFree(row_keys);
  }
};

// One document from row 0, so every row's window is the plain causal prefix:
// `row_key_begin[t]` is the absolute packed row its document starts at
// (attention_batched.hip:74, fused_rope_kv.hip:52), which is 0 for all rows.
bool UploadRowKeys(const Device& device) {
  const std::vector<std::uint32_t> zeros(kRows, 0U);
  return hipMemcpy(device.row_keys, zeros.data(), zeros.size() * sizeof(uint32_t),
                   hipMemcpyHostToDevice) == hipSuccess;
}

// Deterministic operands: a plain LCG, no RNG dependency, identical on every
// run and every box.
void FillOperands(const Device& device) {
  std::vector<float> q(kRows * kMaxRowFloats);
  std::vector<__half> k(2 * kMaxContext * kMaxKvRowHalves);
  std::vector<__half> v(2 * kMaxContext * kMaxKvRowHalves);
  std::uint32_t state = 0x9e3779b9U;
  const auto next = [&state]() {
    state = state * 1664525U + 1013904223U;
    return (static_cast<float>(state >> 8) / 8388608.0F) - 1.0F;
  };
  for (float& value : q) value = 0.25F * next();
  for (__half& value : k) value = __float2half(0.25F * next());
  for (__half& value : v) value = __float2half(0.25F * next());
  if (hipMemcpy(device.q, q.data(), q.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(device.k_cache, k.data(), k.size() * sizeof(__half),
                hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(device.v_cache, v.data(), v.size() * sizeof(__half),
                hipMemcpyHostToDevice) != hipSuccess) {
    std::printf("FAIL could not upload operands\n");
    ++failures;
  }
}

bool LaunchWmma(const Device& device, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t head_dim, std::uint32_t layer_idx,
                void* k_cache, void* v_cache) {
  return rr::LaunchQwenWmmaAttention(device.q, /*k=*/nullptr, /*v=*/nullptr,
                                     k_cache, v_cache, device.out, layer_idx,
                                     /*start_pos=*/0, kRows, kMaxContext, heads,
                                     kv_heads, head_dim, device.row_keys);
}

// The scalar route over the same operands. It takes the FP32 cache pair as
// nulls, which is what selects the FP16 cache the WMMA route reads
// (attention_batched.hip:63), so the two routes consume identical bytes.
void LaunchScalar(const Device& device, std::uint32_t heads,
                  std::uint32_t kv_heads, std::uint32_t head_dim,
                  std::uint32_t layer_idx) {
  rr::LaunchBatchedAttention(device.q, /*k=*/nullptr, /*v=*/nullptr,
                             device.k_cache, device.v_cache, device.out,
                             layer_idx, /*start_pos=*/0, kRows,
                             kMaxContext, heads, kv_heads, head_dim,
                             device.row_keys, /*max_score_window=*/kRows,
                             /*skip_kv_write=*/true);
}

std::vector<float> DownloadOut(const Device& device, std::size_t row_floats) {
  std::vector<float> out(kRows * row_floats, -12345.0F);
  Check(hipMemcpy(out.data(), device.out, out.size() * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess,
        "could not download the WMMA route's output");
  return out;
}

float MaxAbsDelta(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::fmax(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

// Admit, run, and grade the result against the scalar route on identical bytes.
// A geometry the tile admits but reads wrongly -- the failure mode of a tile
// constant left literal for a 256-wide head -- shows up here and nowhere else.
void CheckAdmittedRoute(const Device& device, const char* what,
                        std::uint32_t heads, std::uint32_t kv_heads,
                        std::uint32_t head_dim, std::uint32_t layer_idx) {
  const std::size_t row_floats =
      static_cast<std::size_t>(heads) * head_dim;
  Check(LaunchWmma(device, heads, kv_heads, head_dim, layer_idx, device.k_cache,
                   device.v_cache),
        what);
  Check(hipDeviceSynchronize() == hipSuccess, "WMMA kernel faulted");
  const std::vector<float> matrix_core = DownloadOut(device, row_floats);
  Check(hipMemset(device.out, 0, kRows * row_floats * sizeof(float)) ==
            hipSuccess,
        "could not clear the output before the scalar route");
  LaunchScalar(device, heads, kv_heads, head_dim, layer_idx);
  Check(hipDeviceSynchronize() == hipSuccess, "scalar kernel faulted");
  const std::vector<float> scalar_route = DownloadOut(device, row_floats);
  const float delta = MaxAbsDelta(matrix_core, scalar_route);
  bool any_written = false;
  for (float value : matrix_core) {
    if (std::fabs(value) > 1.0e-6F) any_written = true;
  }
  Check(any_written, "WMMA returned zeros everywhere - it launched but wrote nothing");
  std::printf("     %-12s route agreement: max |wmma - scalar| = %.3e (tolerance "
              "%.1e)\n",
              what, delta, kRouteAgreementTolerance);
  if (delta >= kRouteAgreementTolerance) {
    std::printf("FAIL %s: WMMA and the scalar route disagree on the same operands\n",
                what);
    ++failures;
    return;
  }
  std::printf("ok   %s: launched, synced, and agrees with the scalar route\n",
              what);
}

// Every operand is live and the geometry is the admitted one; each case here
// invalidates exactly one thing and expects a false return instead.
struct Case {
  const char* what;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  void* k_cache;
  void* v_cache;
};

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::printf("SKIP attention_wmma_shape: no usable HIP device\n");
    return 77;
  }

  Device device;
  if (!device.Allocate()) {
    device.Free();
    std::printf("FAIL attention_wmma_shape: device allocation failed\n");
    return EXIT_FAILURE;
  }
  if (!UploadRowKeys(device)) {
    device.Free();
    std::printf("FAIL attention_wmma_shape: row-key upload failed\n");
    return EXIT_FAILURE;
  }
  FillOperands(device);

  // --- admitted rows: launch, and grade against the scalar route ---
  CheckAdmittedRoute(device, "admit 32/8/128 served", kHeads, kKvHeads,
                     kHeadDim, /*layer_idx=*/0);
  CheckAdmittedRoute(device, "admit 24/4/256 core row", 24, 4, 256,
                     /*layer_idx=*/0);
  // The layer stride (`layer_idx * max_context * kv_width`) has never been
  // exercised by this route: nothing on this checkpoint reached it before the
  // shape port, and both table rows share a KV width, so a wrong stride would
  // agree with the scalar route at layer 0 and still read the wrong layer in a
  // served 36-layer forward.
  CheckAdmittedRoute(device, "admit 32/8/128 layer 1", kHeads, kKvHeads,
                     kHeadDim, /*layer_idx=*/1);

  // --- refusals: one invalidated fixture value per case ---
  // Each of these returns false because the geometry has no row in
  // `kAcceleratedAttentionShape`s, which is the runtime guard; the per-row
  // `WmmaShapeIsInstantiable` check is a compile-time static_assert and no
  // runtime case can reach it.
  const Case refusals[] = {
      {"no table row, 16/4/96", 16, 4, 96, device.k_cache, device.v_cache},
      {"no table row, 32/8/64", 32, 8, 64, device.k_cache, device.v_cache},
      {"GQA not a multiple of the block's 2 heads, 32/6/128", 32, 6, 128,
       device.k_cache, device.v_cache},
      {"head_dim 130 is not a whole head", 32, 8, 130, device.k_cache,
       device.v_cache},
      {"null K cache", kHeads, kKvHeads, kHeadDim, nullptr, device.v_cache},
      {"null V cache", kHeads, kKvHeads, kHeadDim, device.k_cache, nullptr},
  };
  for (const Case& case_item : refusals) {
    const bool admitted =
        LaunchWmma(device, case_item.heads, case_item.kv_heads,
                   case_item.head_dim, /*layer_idx=*/0, case_item.k_cache,
                   case_item.v_cache);
    if (admitted) {
      std::printf("FAIL %s: WMMA admitted a shape it has no instantiation for\n",
                  case_item.what);
      ++failures;
    } else {
      std::printf("ok   refuse %s\n", case_item.what);
    }
  }
  Check(hipDeviceSynchronize() == hipSuccess,
        "a refused geometry emitted work that faulted");

  device.Free();
  std::printf("%s attention WMMA shape contract: %d failure(s)\n",
              failures ? "FAIL" : "ok", failures);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
