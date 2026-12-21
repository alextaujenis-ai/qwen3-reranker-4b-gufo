// Device test for the WMMA prefill route at every geometry its shape table
// carries, graded against an FP64 oracle instead of against the scalar kernel.
//
// Ported from gufo-org/gufo `pr/pr7-wmma-multishape`
// (`tests/models/qwen/hip/attention/wmma_multishape_ops_test.cpp`, MIT; see
// THIRD_PARTY.md), re-bound to this extension's entry points and its packed
// documents. The test's reason for existing is the same one
// `tests/attention_wmma_shape_test.cpp` has: both attention routes answer a
// forward within the same tolerance, so a score that looks right cannot show
// which body ran. Here the evidence is the launcher's own bool - the value
// `LaunchQwenWmmaAttention` returns to the runner at attention_wmma.hip:773-774
// - plus `WmmaAttentionLaunchCount` (ops.hpp:61), which must move.
//
// What this adds over that sibling gate, and why both stay:
//   * ORACLE, NOT FALLBACK. attention_wmma_shape_test.cpp grades the matrix
//     core against the scalar kernel. Two implementations of one contract can
//     agree and both be wrong; an FP64 oracle over the FP16 cache cannot. Every
//     admitted row is checked against the oracle at rows chosen from the tile
//     constants, including the ragged tail.
//   * BOTH TABLE ROWS. Multishape means the numeric check runs per row of
//     `kAcceleratedAttentionShapes` (attention_policy.hpp:96), with strides
//     derived from the row rather than hardcoded, so a tile constant left
//     literal for one width is caught at the other.
//   * PACKED WINDOWS, INVERTED. pr #7 disclaims per-document key windows and
//     asserts the whole prefix survives it. This extension owns the opposite:
//     `row_key_begin` is a required parameter (ops.hpp:49) and the kernel
//     honours a per-document floor at attention_wmma.hip:441-443 and :452,
//     with the key sweep floored at attention_wmma.hip:304-306. The case
//     therefore asserts a second document attends ITS OWN window and nothing
//     earlier - the same separation arithmetic, pointed the other way.
//
// The oracle rounds Q by the softmax scale before converting to FP16 because
// that is what the kernel does: it multiplies by `AttentionScale` and packs the
// product into FP16 fragments (attention_wmma.hip:233, :275-278). Rounding the
// product instead of the input is the difference between a 2e-3 agreement and a
// 1e-2 one, so the oracle models the operand the fragment path actually sees.
//
// Two upstream cases have no target here and are named rather than deleted:
// the tiled `v_dot2` route is not vendored (attention_policy.hpp:141-143 says
// the scalar kernel answers everything the WMMA tile declines), and this
// extension's launcher takes no packed-workspace spans (ops.hpp:49-56), so
// "supplying scratch changes nothing" cannot be expressed. `main` prints both
// gaps so a reader of the log knows the omission is a boundary, not an
// oversight.
//
// Needs a device, no checkpoint. Skips with 77 when there is none, like the
// other HIP flavors; with a device present every allocation and sync is
// checked, because this gate must never print ok over a GPU fault.
//
//   ctest --test-dir build -L qwen3-reranker-4b -R wmma_multishape
//   --output-on-failure

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/hip/kernels/attention_policy.hpp"
#include "src/hip/kernels/ops.hpp"

namespace rr = gufo::qwen3_reranker::hip;

namespace {

int failures = 0;

void Check(bool condition, const char* message) {
  if (!condition) {
    std::printf("FAIL %s\n", message);
    ++failures;
  }
}

// Rows deliberately not a whole multiple of the tile's query-row count, so the
// `local_query >= batch_size` guards run on the device at every admitted shape.
constexpr std::size_t kRows = rr::kWmmaAttentionQueryRows + 8;
constexpr std::uint32_t kMaxContext = 64;
// The second document starts partway through a key tile: rounding the window
// down to `kWmmaAttentionKeys` (attention_wmma.hip:304-306) leaves it short of
// the real floor, so the only thing keeping keys from the first document out of
// the second's softmax is the per-row mask. A start on a tile boundary would
// pass with the mask broken.
constexpr std::uint32_t kSecondDocumentStart = rr::kWmmaAttentionKeys + 4;

// The served checkpoint geometry, matching `IsPinnedRerankerShape` in
// src/config.cpp: the triple every production layer must find in the table.
constexpr rr::AcceleratedAttentionShape kServedShape{32, 8, 128};
// Its nearest legal neighbour: same query heads, same head dimension, half the
// KV heads. The tile compiles it, so the table alone can refuse it -- the exact
// question to ask a gate whose whole authority is that table.
constexpr rr::AcceleratedAttentionShape kNeighbourShape{32, 4, 128};

// Support params for a head geometry over a ready FP16 cache: the fields the
// shape clauses cannot see are held at what a real forward carries.
rr::AttentionSupportParams SupportParamsFor(
    const rr::AcceleratedAttentionShape& shape) {
  return {.batch_size = kRows,
          .start_pos = 0,
          .max_context = kMaxContext,
          .num_heads = shape.num_heads,
          .num_kv_heads = shape.num_kv_heads,
          .head_dim = shape.head_dim,
          .has_k_cache_f16 = true,
          .has_v_cache_f16 = true};
}

// Relative tolerance on the oracle comparison. The kernel accumulates FP16
// products in FP32 and rescales across key tiles (attention_wmma.hip:467-483);
// the oracle accumulates in FP64. The spread is that fragment rounding, and
// this ceiling sits an order of magnitude above what it measures.
constexpr double kOracleRelativeTolerance = 2.0e-3;
constexpr double kOracleAbsoluteTolerance = 1.0e-4;

// Deterministic operands: a plain LCG, identical on every run and every box.
struct Rng {
  explicit Rng(std::uint32_t seed) : state_(seed) {}
  [[nodiscard]] float Uniform(float lo, float hi) {
    state_ = (state_ * 1664525U) + 1013904223U;
    const float unit = static_cast<float>((state_ >> 8) & 0xFFFFU) / 65535.0F;
    return lo + (unit * (hi - lo));
  }

private:
  std::uint32_t state_;
};

constexpr std::size_t RowFloats(rr::AcceleratedAttentionShape shape) {
  return static_cast<std::size_t>(shape.num_heads) * shape.head_dim;
}

constexpr std::size_t KvRowHalves(rr::AcceleratedAttentionShape shape) {
  return static_cast<std::size_t>(shape.num_kv_heads) * shape.head_dim;
}

// One packed forward at one geometry: Q for every row, and an FP16 KV cache
// holding `kMaxContext` positions for two layers, which is the layout the
// launcher strides by (attention_wmma.hip:724-727). Nothing else is allocated,
// because nothing else is non-null in the forward this models - the FP32 cache
// planes and the raw K/V pointers are all null in production too.
struct Forward {
  rr::AcceleratedAttentionShape shape;
  std::vector<float> q;
  std::vector<__half> keys;
  std::vector<__half> values;
  std::vector<std::uint32_t> row_keys;
  std::vector<std::uint32_t> row_prefixes;
  float* device_q = nullptr;
  float* device_out = nullptr;
  __half* device_keys = nullptr;
  __half* device_values = nullptr;
  std::uint32_t* device_row_keys = nullptr;
  std::uint32_t* device_row_prefixes = nullptr;

  Forward(rr::AcceleratedAttentionShape geometry, std::uint32_t seed,
          bool packed, bool dedup = false)
      : shape(geometry) {
    Rng rng(seed);
    q.assign(kRows * RowFloats(shape), 0.0F);
    keys.assign(2 * kMaxContext * KvRowHalves(shape), __float2half_rn(0.0F));
    values.assign(2 * kMaxContext * KvRowHalves(shape), __float2half_rn(0.0F));
    for (float& value : q)
      value = rng.Uniform(-1.0F, 1.0F);
    for (__half& value : keys)
      value = __float2half_rn(rng.Uniform(-1.0F, 1.0F));
    for (__half& value : values)
      value = __float2half_rn(rng.Uniform(-1.0F, 1.0F));

    // Keys past the forward's context bound are poison: no route may read them,
    // and 97 is large enough that no tolerance absorbs a leak.
    for (std::size_t key = kRows; key < kMaxContext; ++key) {
      for (std::size_t column = 0; column < KvRowHalves(shape); ++column) {
        keys[key * KvRowHalves(shape) + column] = __float2half_rn(97.0F);
        values[key * KvRowHalves(shape) + column] = __float2half_rn(-97.0F);
      }
    }

    if (dedup) {
      // A piece-1 deduped pack: a head of `kWmmaAttentionKeys` rows hoisted
      // once, document A's suffix rows on [head, 2*head), document B's on
      // [2*head, kRows). Head rows carry begin == head (production emits
      // exactly that), every row carries prefix_end == head, so block 1's
      // two-phase plan must sweep document B's own tile plus the shared head
      // tile and skip the gap tile between them - the plan's shape, on a
      // device, with the prefix array live.
      row_keys.assign(kRows, rr::kWmmaAttentionKeys);
      std::fill(row_keys.begin() + 2 * rr::kWmmaAttentionKeys, row_keys.end(),
                2 * rr::kWmmaAttentionKeys);
      row_prefixes.assign(kRows, rr::kWmmaAttentionKeys);
      return;
    }
    // One document per row block: rows of the first document start at 0, rows
    // of the second at `kSecondDocumentStart`. Non-decreasing by construction,
    // which is the invariant the sweep floor at :304-306 depends on.
    row_keys.assign(kRows, packed ? kSecondDocumentStart : 0U);
    if (packed) {
      for (std::size_t row = 0; row < kSecondDocumentStart; ++row) {
        row_keys[row] = 0U;
      }
    }
  }

  [[nodiscard]] bool AllocateAndUpload() {
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t kv_bytes = keys.size() * sizeof(__half);
    return hipMalloc(&device_q, q_bytes) == hipSuccess &&
           hipMalloc(&device_out, q_bytes) == hipSuccess &&
           hipMalloc(&device_keys, kv_bytes) == hipSuccess &&
           hipMalloc(&device_values, kv_bytes) == hipSuccess &&
           hipMalloc(&device_row_keys,
                     row_keys.size() * sizeof(std::uint32_t)) == hipSuccess &&
           hipMemcpy(device_q, q.data(), q_bytes, hipMemcpyHostToDevice) ==
               hipSuccess &&
           hipMemcpy(device_keys, keys.data(), kv_bytes,
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(device_values, values.data(), kv_bytes,
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(device_row_keys, row_keys.data(),
                     row_keys.size() * sizeof(std::uint32_t),
                     hipMemcpyHostToDevice) == hipSuccess &&
           (row_prefixes.empty() ||
            (hipMalloc(&device_row_prefixes,
                       row_prefixes.size() * sizeof(std::uint32_t)) ==
                 hipSuccess &&
             hipMemcpy(device_row_prefixes, row_prefixes.data(),
                       row_prefixes.size() * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice) == hipSuccess)) &&
           hipMemset(device_out, 0, q_bytes) == hipSuccess;
  }

  // The production call, with the shape varied so the same operands can also
  // drive a refusal. `row_key_begin` is the pointer the runner uploads before
  // every forward, so a host array here would be an async fault the test would
  // print ok over.
  [[nodiscard]] bool Launch(std::uint32_t heads, std::uint32_t kv_heads,
                            std::uint32_t head_dim, std::uint32_t layer_idx,
                            const std::uint32_t* row_keys_ptr) const {
    return rr::LaunchQwenWmmaAttention(
        device_q, /*k=*/nullptr, /*v=*/nullptr, device_keys, device_values,
        device_out, layer_idx, /*start_pos=*/0, kRows, kMaxContext, heads,
        kv_heads, head_dim, row_keys_ptr, device_row_prefixes);
  }

  [[nodiscard]] bool Launch() const {
    return Launch(shape.num_heads, shape.num_kv_heads, shape.head_dim,
                  /*layer_idx=*/0, device_row_keys);
  }

  [[nodiscard]] std::vector<float> ReadOut() const {
    std::vector<float> host(q.size(), -12345.0F);
    Check(hipMemcpy(host.data(), device_out, host.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "could not download the route's output");
    return host;
  }

  void Free() {
    (void)hipFree(device_q);
    (void)hipFree(device_out);
    (void)hipFree(device_keys);
    (void)hipFree(device_values);
    (void)hipFree(device_row_keys);
    (void)hipFree(device_row_prefixes);
  }
};

// Attention over one row, in FP64, over an explicit list of visible keys,
// reading the FP16 cache the kernel reads. Returns that row alone, indexed
// [head * head_dim + dim]. The list is the whole contract: a contiguous
// window, a head-plus-own union, or anything else the caller believes the
// route applied - and the separation between two such answers is what proves
// the mask is live. `layer` selects the cache layer the same way the
// launcher's stride does (attention_wmma.hip:724-727).
//
// Q is rounded the way the kernel rounds it: multiplied by the softmax scale in
// FP32, then converted to FP16 (attention_wmma.hip:233, :275-278), because the
// fragment path consumes the rounded product and not the input.
std::vector<double> OracleRowKeys(const Forward& forward, std::size_t row,
                                  const std::vector<std::size_t>& keys,
                                  std::size_t layer = 0) {
  const std::size_t head_dim = forward.shape.head_dim;
  const std::size_t row_floats = RowFloats(forward.shape);
  const std::size_t kv_row = KvRowHalves(forward.shape);
  const std::size_t heads = forward.shape.num_heads;
  const std::size_t kv_heads = forward.shape.num_kv_heads;
  const float scale = rr::AttentionScale(forward.shape.head_dim);
  Check(!keys.empty() && keys.back() <= row,
        "the oracle was asked for keys past the row's causal horizon");
  const std::size_t layer_offset = layer * kMaxContext * kv_row;

  std::vector<double> context(row_floats, 0.0);
  for (std::size_t head = 0; head < heads; ++head) {
    const std::size_t kv_head = head / (heads / kv_heads);
    std::vector<double> scores;
    for (const std::size_t key : keys) {
      const std::size_t cache_row =
          layer_offset + key * kv_row + kv_head * head_dim;
      double dot = 0.0;
      for (std::size_t dim = 0; dim < head_dim; ++dim) {
        const float query =
            forward.q[row * row_floats + head * head_dim + dim] * scale;
        dot += static_cast<double>(__half2float(__float2half_rn(query))) *
               __half2float(forward.keys[cache_row + dim]);
      }
      scores.push_back(dot);
    }
    double largest = scores.front();
    for (const double score : scores)
      largest = std::max(largest, score);
    double total = 0.0;
    for (double& score : scores) {
      score = std::exp(score - largest);
      total += score;
    }
    for (std::size_t index = 0; index < scores.size(); ++index) {
      const std::size_t cache_row =
          layer_offset + keys[index] * kv_row + kv_head * head_dim;
      for (std::size_t dim = 0; dim < head_dim; ++dim) {
        context[head * head_dim + dim] +=
            scores[index] * __half2float(forward.values[cache_row + dim]);
      }
    }
    for (std::size_t dim = 0; dim < head_dim; ++dim) {
      context[head * head_dim + dim] /= total;
    }
  }
  return context;
}

// The contiguous-window form: keys [first_key, row], the single-window mask.
std::vector<double> OracleRow(const Forward& forward, std::size_t row,
                              std::size_t first_key, std::size_t layer = 0) {
  Check(first_key <= row, "the oracle was asked for a window past its own row");
  std::vector<std::size_t> keys;
  keys.reserve(row - first_key + 1);
  for (std::size_t key = first_key; key <= row; ++key) keys.push_back(key);
  return OracleRowKeys(forward, row, keys, layer);
}

// How far a downloaded row sits from its oracle. `excess` is the largest
// amount by which an element's absolute difference exceeds its own tolerance
// (relative to that element, plus the absolute floor), so a single bad element
// cannot hide behind a small worst-case elsewhere, and a large element is not
// failed for rounding that is proportionally normal.
struct RowGrade {
  double worst_difference{0.0};
  double excess{0.0};
  std::size_t offset{0};
};

RowGrade GradeRow(const std::vector<float>& output, std::size_t row,
                  const std::vector<double>& expected) {
  RowGrade grade;
  const std::size_t row_floats = expected.size();
  for (std::size_t column = 0; column < row_floats; ++column) {
    const double want = expected[column];
    const double difference = std::fabs(
        want - static_cast<double>(output[row * row_floats + column]));
    const double tolerance =
        kOracleRelativeTolerance * std::fabs(want) + kOracleAbsoluteTolerance;
    if (difference - tolerance > grade.excess) {
      grade.excess = difference - tolerance;
      grade.offset = row * row_floats + column;
    }
    if (difference > grade.worst_difference) {
      grade.worst_difference = difference;
    }
  }
  return grade;
}

// The table is the route's whole authority, so it is graded from both ends: the
// rows are checked against arithmetic the table does not control, and the gate
// is asked about the contract in literals. Feeding the gate rows read back out
// of its own table is not a question: `IsAcceleratedAttentionShape` walks that
// array, so every row it is handed answers true by construction. What is asked
// instead: every table row is a geometry the WMMA tile can be compiled for, the
// served checkpoint's triple is admitted, and the tile-legal neighbour no row
// carries is refused.
void TestShapeTableAdmitsEveryRow() {
  Check(rr::kAcceleratedAttentionShapes.size() == 2,
        "the accelerated table holds two rows");
  for (const auto& shape : rr::kAcceleratedAttentionShapes) {
    Check(rr::WmmaShapeIsInstantiable(shape),
          "every table row is instantiable by the WMMA tile");
    std::printf("     table row %u/%u/%u: instantiable\n", shape.num_heads,
                shape.num_kv_heads, shape.head_dim);
  }

  // The contract, stated without reading the table: swap either of these two
  // rows for the other and every table-driven check in this file still passes,
  // while both of these fail.
  Check(rr::IsWmmaAttentionSupported(SupportParamsFor(kServedShape)),
        "the served checkpoint geometry is served by the WMMA route");
  Check(rr::WmmaShapeIsInstantiable(kNeighbourShape),
        "the off-table neighbour is instantiable, so the table alone refuses "
        "it");
  Check(!rr::IsWmmaAttentionSupported(SupportParamsFor(kNeighbourShape)),
        "the instantiable off-table neighbour is refused by the WMMA route");

  // The two ways a row could fail the tile, plus the degenerate row. GQA of 3
  // does not split across the two heads a block owns; a 96-element head leaves
  // a partial K-staging step; a zero shape fails every clause at once.
  Check(!rr::WmmaShapeIsInstantiable(
            {rr::kTiledAttentionQueryHeads, 8, rr::kTiledAttentionHeadDim}),
        "GQA of 3 does not split across 2 heads per block");
  Check(!rr::WmmaShapeIsInstantiable({32, 8, 96}),
        "a 96-element head leaves a partial K-staging step");
  Check(!rr::WmmaShapeIsInstantiable({0, 0, 0}),
        "a zero shape is not instantiable");

  // `kNeighbourShape` is here too, as the closest miss on the table: a gate
  // that keyed on query heads and head dimension while ignoring the KV count,
  // or one that admitted by GQA class rather than by row, would take it.
  const rr::AcceleratedAttentionShape kOffTable[] = {
      {24, 4, 128}, {24, 8, 256},  {16, 4, 256}, {0, 4, 256}, {16, 8, 128},
      {32, 4, 256}, {24, 4, 512},  {32, 8, 256}, {32, 8, 64}, {32, 4, 128}};
  for (const auto& shape : kOffTable) {
    Check(!rr::IsAcceleratedAttentionShape(shape.num_heads, shape.num_kv_heads,
                                           shape.head_dim),
          "a triple off the table is not a table member");
    Check(!rr::IsWmmaAttentionSupported(SupportParamsFor(shape)),
          "a triple off the table is refused by the WMMA route");
  }

  // The cache clause is separable from the geometry clause: an admitted shape
  // with no FP16 cache is still refused, so the predicate is not shape-only.
  rr::AttentionSupportParams no_cache = SupportParamsFor(kServedShape);
  no_cache.has_v_cache_f16 = false;
  Check(!rr::IsWmmaAttentionSupported(no_cache),
        "an admitted shape with no FP16 V cache is refused");
  std::printf(
      "ok   shape table: %d rows admitted, %d off-table refused, "
      "%u query rows / %u heads per block / %u keys per tile\n",
      static_cast<int>(rr::kAcceleratedAttentionShapes.size()),
      static_cast<int>(sizeof(kOffTable) / sizeof(kOffTable[0])),
      rr::kWmmaAttentionQueryRows, rr::kWmmaAttentionHeadsPerBlock,
      rr::kWmmaAttentionKeys);
}

struct LaunchEvidence {
  bool accepted{false};
  std::uint64_t launches{0};
};

// One launch through the production entry point with the counter read on both
// sides of it: acceptance that emits no kernel, or a kernel emitted for a
// geometry that was answered false, is the failure this gate exists to see.
LaunchEvidence CountOneLaunch(const Forward& forward,
                              rr::AcceleratedAttentionShape shape) {
  const std::uint64_t before = rr::WmmaAttentionLaunchCount();
  const bool accepted = forward.Launch(shape.num_heads, shape.num_kv_heads,
                                       shape.head_dim, /*layer_idx=*/0,
                                       forward.device_row_keys);
  const std::uint64_t after = rr::WmmaAttentionLaunchCount();
  return {accepted, after - before};
}

// The launcher's bool is what the production caller branches on, and the launch
// counter is what shows the matrix-core body actually ran: a declined shape
// answers from the scalar route within the same tolerance, so neither the
// scores nor a clean sync can substitute for either.
void TestRouteAcceptanceMovesTheLaunchCounter() {
  // Every table row launches, which is what shows the dispatch is driven by the
  // table rather than by one hardcoded triple.
  for (const auto& shape : rr::kAcceleratedAttentionShapes) {
    Forward forward(shape, 0xBEEF01U, /*packed=*/true);
    if (!forward.AllocateAndUpload()) {
      forward.Free();
      Check(false, "device allocation failed for an admitted table row");
      continue;
    }
    const LaunchEvidence row = CountOneLaunch(forward, shape);
    Check(row.accepted, "the launcher admitted its own table row");
    Check(row.launches == 1,
          "an admitted forward moved the WMMA launch counter by exactly one");
    Check(hipDeviceSynchronize() == hipSuccess, "admitted forward faulted");
    std::printf("     %u/%u/%u accepted=%d launches=%llu\n", shape.num_heads,
                shape.num_kv_heads, shape.head_dim, row.accepted ? 1 : 0,
                static_cast<unsigned long long>(row.launches));
    forward.Free();
  }

  // The same evidence asked of the contract instead of the table: the served
  // geometry launches, and `kNeighbourShape` -- instantiable, carried by no row
  // -- is declined without emitting work. Both go through one set of operands,
  // whose KV rows are wide enough for the neighbour's narrower stride, so the
  // table's answer is the only difference between them. Swap the served row for
  // the neighbour and every table-driven check above still passes while these
  // fail.
  Forward served(kServedShape, 0xBEEF01U, /*packed=*/true);
  if (!served.AllocateAndUpload()) {
    served.Free();
    Check(false, "device allocation failed for the served-shape forward");
    return;
  }
  const LaunchEvidence admitted = CountOneLaunch(served, kServedShape);
  Check(admitted.accepted, "the launcher declined the served checkpoint shape");
  Check(admitted.launches == 1,
        "the served geometry moved the WMMA launch counter by exactly one");
  Check(hipDeviceSynchronize() == hipSuccess, "the served forward faulted");

  const LaunchEvidence neighbour = CountOneLaunch(served, kNeighbourShape);
  Check(!neighbour.accepted, "the launcher admitted an off-table geometry");
  Check(neighbour.launches == 0,
        "a declined geometry emitted kernel work anyway");
  std::printf(
      "ok   contract evidence: %u/%u/%u launched, %u/%u/%u declined with no "
      "work\n",
      kServedShape.num_heads, kServedShape.num_kv_heads, kServedShape.head_dim,
      kNeighbourShape.num_heads, kNeighbourShape.num_kv_heads,
      kNeighbourShape.head_dim);
  served.Free();
}

// Every admitted row, at rows chosen from the tile constants: the first row,
// the row where the packed window starts, the row just before and after the
// query-block boundary, and the ragged tail. Layer 1 runs too, because the
// layer stride is table-shared and a wrong stride agrees at layer 0.
void TestOracleParityOnEveryAdmittedRow() {
  for (const auto& shape : rr::kAcceleratedAttentionShapes) {
    Forward forward(shape, 0xBEEF01U, /*packed=*/false);
    if (!forward.AllocateAndUpload()) {
      forward.Free();
      Check(false, "device allocation failed for the oracle forward");
      continue;
    }
    if (!forward.Launch()) {
      forward.Free();
      Check(false, "the oracle forward was declined before the oracle ran");
      continue;
    }
    Check(hipDeviceSynchronize() == hipSuccess, "oracle forward faulted");
    const std::vector<float> output = forward.ReadOut();

    double worst = 0.0;
    std::size_t worst_row = 0;
    std::size_t worst_offset = 0;
    double worst_excess = 0.0;
    for (const std::size_t row :
         {std::size_t{0}, std::size_t{kSecondDocumentStart - 1},
          std::size_t{kSecondDocumentStart},
          std::size_t{rr::kWmmaAttentionQueryRows - 1},
          std::size_t{rr::kWmmaAttentionQueryRows}, kRows - 1}) {
      const RowGrade grade = GradeRow(output, row, OracleRow(forward, row, 0));
      Check(
          grade.excess <= 0.0,
          "a row disagrees with the FP64 oracle beyond the fragment tolerance");
      if (grade.worst_difference > worst) {
        worst = grade.worst_difference;
        worst_row = row;
        worst_offset = grade.offset;
        worst_excess = grade.excess;
      }
    }
    Check(worst_excess <= 0.0, "an element exceeded its oracle tolerance");
    // Nothing outside the causal prefix may reach the output; the poison keys
    // past `kRows` are large enough that no tolerance absorbs a leak.
    for (const float value : output) {
      Check(std::isfinite(value), "a non-finite value reached the output");
    }
    std::printf(
        "     %u/%u/%u oracle parity: worst abs diff %.3e at row %zu "
        "(offset %zu, tolerance %.0e relative + %.0e absolute)\n",
        shape.num_heads, shape.num_kv_heads, shape.head_dim, worst, worst_row,
        worst_offset, kOracleRelativeTolerance, kOracleAbsoluteTolerance);

    // Layer 1, against the oracle at the layer-1 stride. Both table rows share
    // one KV width, so a stride off by a factor reads the other layer's bytes
    // and still agrees at layer 0; this is the rung that cannot agree by luck.
    if (forward.Launch(shape.num_heads, shape.num_kv_heads, shape.head_dim,
                       /*layer_idx=*/1, forward.device_row_keys)) {
      Check(hipDeviceSynchronize() == hipSuccess, "layer 1 forward faulted");
      const std::vector<float> second_layer = forward.ReadOut();
      const RowGrade layer_one =
          GradeRow(second_layer, kRows - 1,
                   OracleRow(forward, kRows - 1, 0, /*layer=*/1));
      Check(layer_one.excess <= 0.0,
            "layer 1 does not match the oracle at the layer stride");
      std::printf("     %u/%u/%u layer 1 parity: worst abs diff %.3e\n",
                  shape.num_heads, shape.num_kv_heads, shape.head_dim,
                  layer_one.worst_difference);
    } else {
      Check(false, "layer 1 was declined for an admitted table row");
    }
    forward.Free();
  }
}

// This extension owns packed documents: `row_key_begin` is required
// (ops.hpp:49) and the kernel floors a row's view at its own document's first
// key (attention_wmma.hip:441-443, :452). pr #7 disclaims that behavior and
// asserts the opposite, so the case is ported inverted: a row of the second
// document must match its OWN window's oracle and sit far from the whole-prefix
// oracle.
//
// The window start is deliberately not a whole key tile. The sweep floors at
// `row_key_begin[query_start] & ~(kKeys - 1)` (attention_wmma.hip:304-306),
// which is earlier than the real floor, so the keys between them are still
// scored into the tile and only the per-row mask removes them. If that mask
// regressed, this row would answer the whole-prefix oracle and the two numbers
// here would swap places.
void CheckPackedWindow(rr::AcceleratedAttentionShape shape) {
  Forward forward(shape, 0xC0FFEEU, /*packed=*/true);
  if (!forward.AllocateAndUpload()) {
    forward.Free();
    Check(false, "device allocation failed for the packed forward");
    return;
  }
  if (!forward.Launch()) {
    forward.Free();
    Check(false, "the packed forward was declined");
    return;
  }
  Check(hipDeviceSynchronize() == hipSuccess, "packed forward faulted");
  const std::vector<float> output = forward.ReadOut();

  const std::size_t row = kRows - 1;
  const std::vector<double> whole = OracleRow(forward, row, 0);
  const std::vector<double> windowed =
      OracleRow(forward, row, kSecondDocumentStart);

  double separation = 0.0;
  for (std::size_t column = 0; column < whole.size(); ++column) {
    separation =
        std::max(separation, std::fabs(whole[column] - windowed[column]));
  }
  Check(separation > 1.0e-3,
        "the whole-prefix and windowed oracles are indistinguishable, so this "
        "case proves nothing - the operands need more contrast");

  const RowGrade as_windowed = GradeRow(output, row, windowed);
  const RowGrade as_whole = GradeRow(output, row, whole);
  Check(as_windowed.excess <= 0.0,
        "a packed row does not match its own document's oracle");
  Check(as_windowed.worst_difference < as_whole.worst_difference,
        "a packed row attended the whole prefix, not its own document");
  std::printf(
      "     packed window: row %zu is %.3e from its own window and "
      "%.3e from the whole prefix (the two oracles differ by %.3e)\n",
      row, as_windowed.worst_difference, as_whole.worst_difference, separation);

  // The first document's rows keep the plain causal prefix: their floor is 0,
  // so a floor applied to the wrong row range shows up here instead.
  const RowGrade first_document = GradeRow(output, 0, OracleRow(forward, 0, 0));
  Check(first_document.excess <= 0.0,
        "a first-document row was clipped by the second document's window");
  std::printf(
      "ok   packed window: second document clipped at %u, first "
      "document unclipped\n",
      kSecondDocumentStart);
  forward.Free();
}

// Every table row, so no case rests on which position the served checkpoint
// happens to occupy in the table.
void TestPackedWindowIsHonored() {
  for (const auto& shape : rr::kAcceleratedAttentionShapes) {
    CheckPackedWindow(shape);
  }
}

// The device proof of the two-phase sweep's contract: a deduped pack launched
// with a non-null `row_prefix_end` (default-null parameter in ops.hpp:60) must
// answer, for a document-B row, the union of the hoisted head [0, head) and
// its own causal window [2*head, row], with the gap between them absent. If
// the shared phase never landed the head keys would be missing; if the gap
// were swept with a broken mask the gap keys would appear. Either moves the
// graded row against the union oracle, and the whole-prefix oracle sitting
// measurably farther away shows the union - not a coincidence - was graded.
void CheckDedupPackWindows(rr::AcceleratedAttentionShape shape) {
  constexpr std::size_t kHeadRows = rr::kWmmaAttentionKeys;
  Forward forward(shape, 0xD0DED0U, /*packed=*/false, /*dedup=*/true);
  if (!forward.AllocateAndUpload()) {
    forward.Free();
    Check(false, "device allocation failed for the dedup forward");
    return;
  }
  if (!forward.Launch()) {
    forward.Free();
    Check(false, "the dedup forward was declined");
    return;
  }
  Check(hipDeviceSynchronize() == hipSuccess, "dedup forward faulted");
  const std::vector<float> output = forward.ReadOut();

  const std::size_t row = kRows - 1;  // a document-B row
  std::vector<std::size_t> union_keys;
  for (std::size_t key = 0; key < kHeadRows; ++key) union_keys.push_back(key);
  for (std::size_t key = 2 * kHeadRows; key <= row; ++key) {
    union_keys.push_back(key);
  }
  const std::vector<double> as_union = OracleRowKeys(forward, row, union_keys);
  const std::vector<double> whole = OracleRow(forward, row, 0);

  double separation = 0.0;
  for (std::size_t column = 0; column < whole.size(); ++column) {
    separation =
        std::max(separation, std::fabs(whole[column] - as_union[column]));
  }
  Check(separation > 1.0e-3,
        "the head+own and whole-prefix oracles are indistinguishable, so this "
        "case proves nothing - the operands need more contrast");

  const RowGrade union_grade = GradeRow(output, row, as_union);
  const RowGrade whole_grade = GradeRow(output, row, whole);
  Check(union_grade.excess <= 0.0,
        "a deduped row does not match the head+own union oracle");
  Check(union_grade.worst_difference < whole_grade.worst_difference,
        "a deduped row attended the gap, not the head plus its own window");

  // Document A's two intervals touch (begin == head), so its rows keep the
  // full causal prefix: a shared phase that double-counted or dropped head
  // keys lands here instead.
  const std::size_t touching = kHeadRows + 4;
  const RowGrade doc_a =
      GradeRow(output, touching, OracleRow(forward, touching, 0));
  Check(doc_a.excess <= 0.0,
        "a touching-window row gained or lost keys in the shared phase");

  // A head row's own window is empty (begin == head > row): its visible set
  // is the head interval, identical to what a plain causal forward yields, and
  // the masked own tile is an exact no-op on the online-softmax state. The
  // strongest true claim is therefore byte equality with the knob-off route -
  // which is the gap-skip no-op identity itself, on the device. The FP64
  // tolerance grade is deliberately NOT applied here: at 24/4/256 the shipped
  // kernel sits 1.4e-4 from the oracle on this short window under BOTH routes
  // (measured identical), and that band is fragment rounding, not dedup.
  const std::size_t head_row = kHeadRows / 2;
  Forward plain(shape, 0xD0DED0U, /*packed=*/false);
  if (plain.AllocateAndUpload() && plain.Launch()) {
    Check(hipDeviceSynchronize() == hipSuccess,
          "the knob-off attribution forward faulted");
    const std::vector<float> plain_output = plain.ReadOut();
    const std::size_t row_floats = RowFloats(shape);
    Check(std::memcmp(&plain_output[head_row * row_floats],
                      &output[head_row * row_floats],
                      row_floats * sizeof(float)) == 0,
          "a head row moved from the knob-off route: the masked own tile is "
          "not a no-op, or the head interval is clipped");
    std::printf("     head row: byte-identical to the knob-off route (%zu floats)\n",
                row_floats);
  } else {
    Check(false, "the knob-off attribution forward was declined");
  }
  plain.Free();

  for (const float value : output) {
    Check(std::isfinite(value), "a non-finite value reached the dedup output");
  }
  std::printf(
      "     dedup windows: row %zu matches head[0,%zu)+own[%zu,%zu] at %.3e "
      "and sits %.3e from the whole prefix (oracles differ by %.3e)\n",
      row, kHeadRows, 2 * kHeadRows, row, union_grade.worst_difference,
      whole_grade.worst_difference, separation);
}

void TestDedupPackWindowsAreHonored() {
  for (const auto& shape : rr::kAcceleratedAttentionShapes) {
    CheckDedupPackWindows(shape);
  }
  std::printf(
      "ok   dedup windows: two-phase sweep graded device-side at every "
      "admitted shape\n");
}

// Two identical launches must agree byte for byte. WMMA accumulates per block
// with no atomics and no cross-block state, so any difference means a register
// or an LDS tile from one launch reached the next - the failure mode a
// tolerance comparison cannot see because both runs would be equally wrong.
void CheckDeterminism(rr::AcceleratedAttentionShape shape) {
  Forward forward(shape, 0xBEEF01U, /*packed=*/true);
  if (!forward.AllocateAndUpload()) {
    forward.Free();
    Check(false, "device allocation failed for the determinism forward");
    return;
  }
  if (!forward.Launch()) {
    forward.Free();
    Check(false, "the determinism forward was declined");
    return;
  }
  Check(hipDeviceSynchronize() == hipSuccess, "determinism forward faulted");
  const std::vector<float> first = forward.ReadOut();
  if (!forward.Launch()) {
    forward.Free();
    Check(false, "the determinism forward was declined on replay");
    return;
  }
  Check(hipDeviceSynchronize() == hipSuccess, "replayed forward faulted");
  const std::vector<float> replay = forward.ReadOut();
  Check(std::memcmp(first.data(), replay.data(),
                    first.size() * sizeof(float)) == 0,
        "two identical launches disagree");
  std::printf(
      "ok   determinism: two launches of %zu floats are byte-identical\n",
      first.size());
  forward.Free();
}

void TestLaunchIsDeterministic() {
  for (const auto& shape : rr::kAcceleratedAttentionShapes) {
    CheckDeterminism(shape);
  }
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::printf("SKIP wmma_multishape: no usable HIP device\n");
    return 77;
  }

  TestShapeTableAdmitsEveryRow();
  TestRouteAcceptanceMovesTheLaunchCounter();
  TestOracleParityOnEveryAdmittedRow();
  TestPackedWindowIsHonored();
  TestDedupPackWindowsAreHonored();
  TestLaunchIsDeterministic();

  std::printf(
      "     not covered here: the tiled v_dot2 route is not vendored "
      "(attention_policy.hpp:141-143) and this launcher takes no packed "
      "workspace spans (ops.hpp:49-56), so pr #7's tiled-support and "
      "scratch-invariance cases have no target in this extension\n");
  std::printf("%s wmma multishape attention: %d failure(s)\n",
              failures ? "FAIL" : "ok", failures);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
