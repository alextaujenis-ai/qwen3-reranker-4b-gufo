// Ported verbatim from gufo-org/gufo (MIT License) at tag `v0.42.0`
// (`4c07096a`), path src/families/qwen/kernels/attention_wmma.hip: the design
// note below, the tile constants, and the WmmaCausalAttention kernel body are
// that file's, line for line, so a future re-sync against a newer gufo is a
// three-way diff. Four things are extension-owned here: the namespace
// (gufo::qwen3_reranker::hip, so these mangled names can never meet core's - see
// src/hip/kernels/ops.hpp), the launcher signature (narrowed to the reranker's
// real contract), the tile parameterization described below, and the dropped
// regions: the attention_tile.hip pack/sync forward declarations with the
// `skip_kv_write == false` branch that reached them, and PackAttentionHeads with
// the head-major instantiation its workspace guard drove. The reranker always
// submits a packed batch and the fused QK-norm kernel is the only KV writer, so
// neither route is reachable here; the kernel template keeps its kHeadMajor
// branches untouched so the retained body stays byte-comparable.
//
// The tile parameterization is this extension's own, and why it needs one: at
// v0.42.0 the tile is fixed in file-scope constants (`kWmmaQueryRows = 32`,
// `kWmmaKeys = 16` at attention_wmma.hip:124-125) and the accelerated shape
// table carries one row, 24/4/256 (attention_policy.hpp:21-23, :114-117), so no
// kernel is instantiated for this checkpoint's 32/8/128 head. Here the geometry
// moves into the `WmmaShape` parameter - the tile stays 32 rows over 16 keys, and
// every count that was written as a literal for a 256-wide head derives from the
// shape instead, above all `kDimTilesPerWave`, the 16-wide dimension tiles one
// wave owns, which is two at head_dim 256 and one at 128. That is what makes the
// 32/8/128 row in `attention_policy.hpp` a compilable instantiation. Core's table
// carries
// Qwen3-Next and the reranker; this extension's table carries the reranker only
// (`attention_policy.hpp`), because `IsPinnedRerankerShape` refuses any other
// checkpoint at create, and a row here is a compiled kernel.
//
// Masked prefill attention on the WMMA matrix cores. One pass covers the
// visible prefix and causal diagonal, using the canonical FP16 KV cache.
// Validated against the CPU double-precision reference below.
//
// Design. Wave32 fragment layout, verified against a CPU double-precision
// reference: A holds row L%16 and 16 contiguous k, B holds column L%16 and 16
// contiguous k (so B is fed a transposed tile), and C element i is row
// 2i + L/16, column L%16.
//
// Three things set the shape of this kernel, each found by ablation:
//
//   * Global request count dominates, not bytes. Every block re-reads K and V
//     for its key range, so the cost per query row falls as the block covers
//     more rows. 32 rows per block spends 2.43 ms of a 5.03 ms call on global
//     memory; 64 rows halves that to 0.94 ms of 3.24 ms. 64 is the most the
//     eight-wave split supports without spilling.
//   * V has to reach LDS transposed, because both WMMA operands want 16
//     contiguous values of the contracted dimension and V is stored
//     [position][head][dim]. Writing it with each lane owning 8 contiguous dims
//     of one key -- what the coalesced global read wants -- puts all 32 lanes
//     of a wave on LDS rows kVtStride halves apart, which is a single bank and
//     a 32-way conflict. Giving each lane one key instead costs a strided
//     global read but makes the LDS writes conflict-free, and was worth 1.8x.
//   * V's global load must not sit at its point of use, behind the barriers it
//     needs, where its latency is fully exposed. Hoisting it to the top of the
//     same key-tile iteration was worth 1.14x; `opt-c178-attn-prefetch` below
//     goes further and moves it a whole tile ahead.
//
// Barriers are not a cost here in the sense of bank or issue cost: removing all
// four per key tile changes nothing measurable at depth 0. They do serialize
// the phases, which is a different and real cost -- see the latency note below.
//
// opt-c178-attn-prefetch. What the ablations above actually price is *exposed
// latency*, not work. Per SIMD the kernel issued one WMMA every 223 cycles
// against a ~64-cycle issue cost, so the SIMD sat idle 71% of the time: 23 KB
// of LDS fits only two blocks per CU, giving four waves per SIMD to cover a
// dependency chain that all eight waves of a block walk in lockstep, and whose
// head is a global load. Loading tile i+1's K and V into a second set of
// registers immediately after tile i's staging barrier puts that load behind
// tile i's S, softmax and PV phases instead of in front of them, for 16 VGPRs
// and 16 v_mov per tile. One layer call at batch 2048, interleaved with the
// unpipelined kernel to cancel APU throttling:
//
//   depth      before    after   speedup
//       0       3.250    2.500     1.30x
//    4096      15.082   13.022     1.16x
//    8192      27.026   23.955     1.13x
//   16384      51.595   46.107     1.12x
//
// 15.9 -> 20.6 TFLOPS at depth 0 and 17.2 -> 19.4 at depth 8192. The staged
// bytes, their order and the WMMA sequence are all unchanged, so the result is
// bit-identical, which the oracle test asserts directly.
//
// Two things measured alongside it and rejected, both recorded in the model
// card: remapping V's global read so four lanes cover 32 contiguous dims of one
// key (fewer, fully-used line requests, and it lets the transpose write 8
// packed dwords instead of 16 halves) is 4% faster at depth 0 but 30% *slower*
// at depth 16384; and dropping the V^T row padding to fit three blocks per CU
// costs more in fragment-read bank conflicts than the occupancy returns.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "src/hip/kernels/attention_policy.hpp"
#include "src/hip/kernels/ops.hpp"

namespace gufo::qwen3_reranker::hip {

namespace {

// The value of lane ^ O (O a power of two below 32), with every lane of the
// wave active: one VALU permute instruction, where __shfl_xor is a
// multi-instruction sequence through the LDS unit. The same bits move.
template <std::uint32_t O>
__device__ __forceinline__ float LanePeer(float v) {
  const std::uint32_t u = __float_as_uint(v);
  if constexpr (O == 16) {
    return __uint_as_float(__builtin_amdgcn_permlanex16(
        0U, u, 0x76543210u, 0xfedcba98u, true, false));
  } else {
    constexpr auto kSelect = [](std::uint32_t first) {
      std::uint32_t sel = 0;
      for (std::uint32_t i = 0; i < 8; ++i)
        sel |= ((first + i) ^ O) << (4 * i);
      return sel;
    };
    constexpr std::uint32_t kLow = kSelect(0), kHigh = kSelect(8);
    return __uint_as_float(
        __builtin_amdgcn_permlane16(0U, u, kLow, kHigh, true, false));
  }
}
// Butterfly reduce over kSoftmaxLanes lanes in ascending offset order - the
// same order, and so the same bits, as the __shfl_xor loops they replace.
template <std::uint32_t OFF, std::uint32_t LIMIT>
__device__ __forceinline__ float XorMax(float v) {
  if constexpr (OFF < LIMIT)
    return XorMax<(OFF << 1), LIMIT>(fmaxf(v, LanePeer<OFF>(v)));
  else
    return v;
}
template <std::uint32_t OFF, std::uint32_t LIMIT>
__device__ __forceinline__ float XorSum(float v) {
  if constexpr (OFF < LIMIT)
    return XorSum<(OFF << 1), LIMIT>(v + LanePeer<OFF>(v));
  else
    return v;
}

// One row of kAcceleratedAttentionShapes as compile-time constants.
// Everything below sizes itself from the head geometry, so a second shape costs
// an instantiation rather than an edit.
template <std::uint32_t ShapeQueryHeads, std::uint32_t ShapeKvHeads,
          std::uint32_t ShapeHeadDim>
struct WmmaShape {
  static constexpr std::uint32_t kQueryHeads = ShapeQueryHeads;
  static constexpr std::uint32_t kKvHeads = ShapeKvHeads;
  static constexpr std::uint32_t kHeadDim = ShapeHeadDim;
  static constexpr std::uint32_t kGqa = kQueryHeads / kKvHeads;
  static constexpr std::uint32_t kAttnWidth = kQueryHeads * kHeadDim;
  static constexpr std::uint32_t kKvWidth = kKvHeads * kHeadDim;
  static constexpr std::uint32_t kKSteps = kHeadDim / 16;
  // Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
  static constexpr std::uint32_t kKStride = kHeadDim + 8;
};

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// A fragment is 16 contiguous halves = 32 bytes. Reading it element by element
// costs 16 ds_read_u16 plus 16 __half -> _Float16 conversions; the two formats
// are bit-identical, so two 16-byte loads and a bitcast do the same work in two
// instructions. Every fragment base here is 16-byte aligned by construction.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// The tile's own shape, declared once in the shared policy so a host test and
// this kernel cannot disagree about it. Measured tile: 32 queries x 2 heads = 64
// rows per block against 16 keys; see the header note on why more rows per block
// is the lever that matters.
constexpr std::uint32_t kWmmaHeads = kWmmaAttentionHeadsPerBlock;
constexpr std::uint32_t kWmmaQueryRows = kWmmaAttentionQueryRows;
constexpr std::uint32_t kWmmaKeys = kWmmaAttentionKeys;
constexpr std::uint32_t kWmmaThreads = kWmmaAttentionThreads;
constexpr std::uint32_t kWmmaStagingHalves =
    kWmmaAttentionStagingHalves;

// Kernel launches only, so one scoring forward adds one per layer. A caller that
// has to prove a forward reached the matrix-core route -- rather than the scalar
// fallback, which answers within the same tolerance -- reads the delta around
// the forward.
inline std::atomic<std::uint64_t> g_wmma_attention_launches{0};

}  // namespace

// External linkage on purpose: an anonymous-namespace kernel is dispatched with
// an empty name, and rocprofv3 then merges it into an unattributed "other"
// bucket -- 7.3% of a depth-8192 profile in this kernel's case.
//
// kQueryRows queries x kWmmaHeads heads form (kQueryRows / 16) * kWmmaHeads
// 16-row blocks, and kKeys keys form kKeys / 16 key blocks. Their product is
// pinned to 4 so the eight waves split as four S tiles x two halves of the head
// dimension, which is what keeps Q in registers at 64 VGPRs. Growing kQueryRows
// and shrinking kKeys in step therefore trades nothing in the tiling but halves
// the K/V bytes each block pulls per query row -- the dominant cost.
template <class Shape, std::uint32_t kQueryRows, std::uint32_t kKeys,
          bool kHeadMajor = false>
// LLVM 24 otherwise uses 241 VGPRs for packed V, crossing the six-wave
// allocation boundary. Keep six waves resident without changing the tiling.
__launch_bounds__(kWmmaThreads,
                  (__clang_major__ >= 24 && kHeadMajor) ? 6 : 2) __global__
    void WmmaCausalAttention(const float* __restrict__ q,
                             const float* __restrict__ gate,
                             const __half* __restrict__ k_cache_f16,
                             const __half* __restrict__ v_cache_f16,
                             float* __restrict__ out_context,
                             std::uint32_t start_pos, std::size_t batch_size,
                             float* __restrict__ lse_out,
                             std::uint32_t key_begin,
                             std::uint32_t first_query,
                             const std::uint32_t* __restrict__ row_key_begin,
                             const std::uint32_t* __restrict__ row_prefix_end,
                             const std::uint32_t* __restrict__ row_prefix_begin) {
  constexpr std::uint32_t kHeadDim = Shape::kHeadDim;
  constexpr std::uint32_t kGqa = Shape::kGqa;
  constexpr std::uint32_t kAttnWidth = Shape::kAttnWidth;
  constexpr std::uint32_t kKvWidth = Shape::kKvWidth;
  constexpr std::uint32_t kWmmaKSteps = Shape::kKSteps;
  constexpr std::uint32_t kWmmaKStride = Shape::kKStride;
  static_assert(kGqa % kWmmaHeads == 0, "a block's heads share one KV head");
  constexpr std::uint32_t kRowBlocks = (kQueryRows / 16) * kWmmaHeads;
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / (8 / kSTiles);
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  // Eight waves split the head dimension, so a wave owns this many 16-wide
  // dimension tiles: two for 256-element heads, one for 128-element heads.
  constexpr std::uint32_t kDimTilesPerWave = kWmmaKSteps / 8;
  constexpr std::uint32_t kOTilesPerWave = kRowBlocks * kDimTilesPerWave;
  constexpr std::uint32_t kSoftmaxLanes = kWmmaThreads / kRows;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == 4, "eight waves cover four S tiles in two halves");
  static_assert(kWmmaKSteps % 8 == 0, "the waves split the head dimension");
  static_assert(kOTilesPerWave == (kRowBlocks * kWmmaKSteps) / 8,
                "O tiles per wave");
  static_assert(kKeys % 16 == 0 && kQueryRows % 16 == 0, "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 8 / kSTiles == kWmmaKSteps, "k split");
  static_assert(!kHeadMajor || (kKeys == 16 && kWmmaKSteps == 16),
                "the packed value layout is built for sixteen dimension tiles");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  const std::uint32_t query_start = first_query + blockIdx.x * kQueryRows;
  const std::uint32_t head_pair = blockIdx.y;
  const std::uint32_t kv_head = head_pair / (kGqa / kWmmaHeads);
  const std::uint32_t pair_in_group = head_pair % (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      (kv_head * kGqa) + (pair_in_group * kWmmaHeads);
  const float attention_scale = AttentionScale(kHeadDim);

  // Row block -> (query head, 16-query sub-block of this block's rows).
  const auto row_block_head = [&](std::uint32_t rb) {
    return first_query_head + (rb % kWmmaHeads);
  };
  const auto row_block_offset = [&](std::uint32_t rb) {
    return (rb / kWmmaHeads) * 16;
  };

  constexpr std::uint32_t kKvLdsHalves =
      kHeadMajor || kKeys * kWmmaKStride > kHeadDim * kVtStride
          ? kKeys * kWmmaKStride
          : kHeadDim * kVtStride;
  __shared__ __half kv_lds[kKvLdsHalves];
  // Padding avoids repeated banks in softmax reads and probability fragments.
  __shared__ float s_lds[2][kSTiles][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_max[kRows];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  {
    const std::uint32_t local_query =
        query_start + row_block_offset(s_rb) + sub;
    const bool live = local_query < batch_size;
    const float* q_row =
        q + (static_cast<std::size_t>(local_query) * kAttnWidth) +
        (static_cast<std::size_t>(row_block_head(s_rb)) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block, so both
  // halves of the head dimension stay evenly loaded.
  v8f o_acc[kRowBlocks][kDimTilesPerWave] = {};
  // Each softmax row keeps the same four owner lanes across the key sweep.
  // Only the final statistics and each tile's rescale factor cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end =
      start_pos + static_cast<std::uint32_t>(batch_size);
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Two-phase sweep under dedup: the block's own tiles [F, max_visible) first,
  // then the shared head tiles of the block's interval union. F is the block's
  // window floor (`row_key_begin` is non-decreasing, so no row starts earlier
  // than its first row's window, rounded down to keep the straddling tile).
  // A pack hoists one head per query group, so the block's shared span is the
  // union over its rows: tiles from floor16(min prefix_begin) up to
  // min(ceil16(max prefix_end), F), clipped at F so the phases cannot overlap
  // and double-count a visible key. Keys outside every row's interval inside a
  // swept tile are killed by the per-row mask, and a fully-masked tile is an
  // exact no-op on the online-softmax state (part_max = -inf leaves running_max
  // and the rescale at exp(0) = 1, part_sum adds exact 0.0), so sweeping the
  // union and skipping the gaps changes nothing but the order the live tiles
  // are visited in. Without the prefix arrays shared_tiles is 0 and tile_start
  // reproduces the baseline ascending sweep term for term.
  std::uint32_t own_floor = key_begin;
  if (row_key_begin != nullptr && query_start < batch_size) {
    own_floor = row_key_begin[query_start] & ~(kKeys - 1u);
  }
  std::uint32_t shared_floor = 0u;
  std::uint32_t shared_tiles = 0u;
  if (row_prefix_end != nullptr && query_start < batch_size) {
    std::uint32_t union_lo = 0xFFFFFFFFu;
    std::uint32_t union_hi = 0u;
    const std::uint32_t block_stop =
        min(query_start + kQueryRows, static_cast<std::uint32_t>(batch_size));
    for (std::uint32_t q = query_start; q < block_stop; ++q) {
      const std::uint32_t end = row_prefix_end[q];
      if (end == 0u) {
        continue;  // a row with no interval contributes nothing
      }
      const std::uint32_t begin =
          row_prefix_begin != nullptr ? row_prefix_begin[q] : 0u;
      union_lo = min(union_lo, begin);
      union_hi = max(union_hi, end);
    }
    if (union_hi > 0u) {
      shared_floor = union_lo & ~(kKeys - 1u);
      const std::uint32_t union_hi_clip =
          min((union_hi + (kKeys - 1u)) & ~(kKeys - 1u), own_floor);
      shared_tiles = union_hi_clip > shared_floor
                         ? (union_hi_clip - shared_floor) / kKeys
                         : 0u;
    }
  }
  own_floor = min(own_floor, max_visible);
  const std::uint32_t own_tiles =
      (max_visible > own_floor)
          ? (max_visible - own_floor + kKeys - 1u) / kKeys
          : 0u;
  const std::uint32_t sweep_tiles = own_tiles + shared_tiles;
  const auto tile_start = [&](std::uint32_t t) {
    return t < own_tiles ? own_floor + t * kKeys
                         : shared_floor + (t - own_tiles) * kKeys;
  };

  // One key per lane for V, a 16-dim slice per thread. This costs a strided
  // global read but makes the transpose's LDS writes conflict-free, which is
  // worth 1.8x; a coalesced remapping was measured and is slower at depth.
  constexpr std::uint32_t kVRegs =
      (kKeys * kHeadDim) / (kWmmaThreads * kWmmaStagingHalves);
  constexpr std::uint32_t kKRegs =
      (kKeys * (kHeadDim / kWmmaStagingHalves)) / kWmmaThreads;
  static_assert(kKRegs * kWmmaThreads == kKeys * (kHeadDim / kWmmaStagingHalves),
                "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  constexpr std::size_t kv_stride = kHeadMajor ? kHeadDim : kKvWidth;
  const std::size_t head_offset = static_cast<std::size_t>(kv_head) * kHeadDim *
                                  (kHeadMajor ? context_end : 1);
  const auto* v_base = v_cache_f16 + head_offset + v_slice;
  const auto* k_base = k_cache_f16 + head_offset;

  using ValueFragment = std::conditional_t<kHeadMajor, v16h, uint4>;
  constexpr std::uint32_t kValueFragments =
      kHeadMajor ? kDimTilesPerWave : kVRegs;
  const auto load_v = [&](std::uint32_t key_start, ValueFragment* dst) {
    if constexpr (kHeadMajor) {
      // Each wave consumes two dimension tiles. The temporary value layout
      // supplies their WMMA fragments directly, avoiding a repeated LDS
      // transpose and barrier for every 16-key tile.
      const std::size_t padded = (context_end + 15u) & ~std::size_t{15};
#pragma unroll
      for (std::uint32_t t = 0; t < kDimTilesPerWave; ++t) {
        const std::uint32_t dim = (wave + t * 8u) * 16u + sub;
        dst[t] = LoadFrag(
            v_cache_f16 +
            static_cast<std::size_t>(kv_head) * padded * kHeadDim +
            static_cast<std::size_t>(key_start / 16u) * kHeadDim * 16u +
            dim * 16u);
      }
    } else {
      const std::uint32_t key_position = key_start + v_key;
      const auto* src =
          v_base + (static_cast<std::size_t>(key_position) * kv_stride);
      const bool live = key_position < context_end;
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](std::uint32_t key_start, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * kWmmaThreads);
      const std::uint32_t key_position = key_start + (idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      dst[n] =
          (key_position < context_end)
              ? *reinterpret_cast<const uint4*>(
                    k_base +
                    (static_cast<std::size_t>(key_position) * kv_stride) + d8)
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 k_cur[kKRegs];
  ValueFragment v_cur[kValueFragments];
  uint4 k_pre[kKRegs] = {};
  ValueFragment v_pre[kValueFragments] = {};
  if (sweep_tiles > 0u) {
    load_k(tile_start(0u), k_cur);
    load_v(tile_start(0u), v_cur);
  }

  for (std::uint32_t t = 0; t < sweep_tiles; ++t) {
    const std::uint32_t key_start = tile_start(t);
    // --- stage K from the registers the previous iteration prefetched
    __syncthreads();
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * kWmmaThreads);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kWmmaKStride) + d8]) =
          k_cur[n];
    }
    __syncthreads();

    // --- prefetch the next tile in the plan. Everything below covers its
    // latency. tile_start(t + 1) resolves to the first tile of the next phase
    // at the boundary, never to a skipped gap tile.
    const bool has_next = (t + 1u) < sweep_tiles;
    const std::uint32_t next_start = tile_start(t + 1u);
    if (has_next) {
      load_k(next_start, k_pre);
      if constexpr (!kHeadMajor)
        load_v(next_start, v_pre);
    }

    // --- S = Q K^T ---
    {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
      }
      // Each half writes its own slot, so the reader sums them instead of a
      // read-modify-write that would need a barrier between the halves.
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
    __syncthreads();

    // --- online softmax: kSoftmaxLanes threads per query row ---
    {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query =
          query_start + row_block_offset(rb) + row;
      const std::uint32_t absolute_query = start_pos + local_query;
      // Packed documents: a row sees its own document's keys and nothing
      // earlier. Without the array the window opens at zero, the unpacked
      // behavior, and the visible-key arithmetic is unchanged. The sweep above
      // starts at the block's first window; this mask stays the authority on
      // every tile it does run.
      const std::uint32_t row_begin =
          local_query < batch_size && row_key_begin != nullptr
              ? row_key_begin[local_query]
              : 0U;
      const std::uint32_t prefix_end =
          local_query < batch_size && row_prefix_end != nullptr
              ? row_prefix_end[local_query]
              : 0U;
      const std::uint32_t prefix_begin =
          local_query < batch_size && row_prefix_begin != nullptr
              ? row_prefix_begin[local_query]
              : 0U;
      float part_max = -INFINITY;
      float vals[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = key_start + col;
        const bool valid =
            local_query < batch_size &&
            AttentionKeyVisible(key_position, absolute_query, context_end,
                                row_begin, prefix_begin, prefix_end);
        const std::uint32_t tile = ((col / 16) * kRowBlocks) + rb;
        vals[m] = valid ? (s_lds[0][tile][row][col % 16] +
                           s_lds[1][tile][row][col % 16])
                        : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
      part_max = XorMax<1, kSoftmaxLanes>(part_max);
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
      }
      part_sum = XorSum<1, kSoftmaxLanes>(part_sum);
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0)
        row_scale[rg] = prior_scale;
    }
    __syncthreads();

    // The unpacked path shares each scale across both dimension tiles. Packed
    // V instead rescales immediately before PV, shortening register lifetimes
    // enough to retain six waves per SIMD with the causal-tail correction.
    if constexpr (!kHeadMajor) {
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
        float scale[8];
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
        }
#pragma unroll
        for (std::uint32_t t = 0; t < kDimTilesPerWave; ++t) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            o_acc[rb][t][i] *= scale[i];
          }
        }
      }
    }

    // --- stage V transposed. No barrier is needed here: the barrier after the
    // softmax already separates every read of K in the S phase from these
    // writes to the same buffer.
    //
    // Lane L owns key L % kKeys and each thread a dim slice, so consecutive
    // lanes write consecutive *columns* of V^T: two 16-bit writes share a dword
    // and the wave covers 16 banks. The mapping the coalesced global read would
    // prefer -- each lane taking 8 contiguous dims of one key -- puts all 32
    // lanes on rows kVtStride halves apart, which is one bank, and costs a
    // 32-way conflict on every write.
    if constexpr (!kHeadMajor) {
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        const auto* packed = reinterpret_cast<const __half*>(&v_cur[j]);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          kv_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
        }
      }
      __syncthreads();
    }

    // --- O += P V ---
    // Packed V is in registers: visit each row block's two dimension tiles
    // together, sharing its scales. Unpacked V comes from LDS: visit dimension
    // tiles first so the compiler can share their fragments across row blocks.
    // The order is compile-time constant and both paths keep the same
    // arithmetic.
#pragma unroll
    for (std::uint32_t outer = 0;
         outer < (kHeadMajor ? kRowBlocks : kDimTilesPerWave); ++outer) {
      float scale[8];
      if constexpr (kHeadMajor) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[outer * 16 + 2 * i + half_id];
      }
#pragma unroll
      for (std::uint32_t inner = 0;
           inner < (kHeadMajor ? kDimTilesPerWave : kRowBlocks); ++inner) {
        const std::uint32_t rb = kHeadMajor ? outer : inner;
        const std::uint32_t t = kHeadMajor ? inner : outer;
        const std::uint32_t dim_tile = wave + t * 8;
        v16h v_frag[kKeyBlocks];
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          if constexpr (kHeadMajor)
            v_frag[kb] = v_cur[t];
          else
            v_frag[kb] =
                LoadFrag(&kv_lds[(dim_tile * 16 + sub) * kVtStride + kb * 16]);
        }
        if constexpr (kHeadMajor) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            o_acc[rb][t][i] *= scale[i];
        }
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          const auto first_key = key_start + kb * 16;
          // Like Flash-Next, sum a query's final partial tile over visible
          // keys only. WMMA can round differently when a zero probability
          // multiplies a populated future value instead of chunk padding.
          // Complete tiles keep the matrix-core path and its original order.
          if (first_key + 15 > start_pos + query_start) {
            v8f tail = o_acc[rb][t];
            // Keep the position difference uniform across the wave; only the
            // even/odd row owner varies between its two half-waves.
            const int relative_key = static_cast<int>(first_key) -
                                     static_cast<int>(start_pos + query_start +
                                                      row_block_offset(rb));
#pragma unroll
            for (std::uint32_t key = 0; key < 16; ++key) {
              const float value = static_cast<float>(v_frag[kb][key]);
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                if (static_cast<int>(half_id) <
                        relative_key + 15 - static_cast<int>(2 * i) &&
                    static_cast<int>(half_id) >= relative_key +
                                                     static_cast<int>(key) -
                                                     static_cast<int>(2 * i)) {
                  tail[i] =
                      fmaf(__half2float(
                               p_lds[rb * 16 + 2 * i + half_id][kb * 16 + key]),
                           value, tail[i]);
                }
              }
            }
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i)
              if (static_cast<int>(half_id) <
                  relative_key + 15 - static_cast<int>(2 * i))
                next[i] = tail[i];
          }
          o_acc[rb][t] = next;
#if __clang_major__ >= 24
          // Bound overlapping LDS fragments in the unpacked tail. LLVM 24
          // otherwise spills them across the unrolled row/dimension tiles.
          if constexpr (!kHeadMajor)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
      }
    }

#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      k_cur[n] = k_pre[n];
    }
    if constexpr (kHeadMajor) {
      // Packed V is already in WMMA order. Load it after the current PV work;
      // the next QK/softmax hides its latency without retaining a second set
      // of fragments across the causal-tail calculation.
      if (has_next)
        load_v(next_start, v_cur);
    } else {
#pragma unroll
      for (std::uint32_t n = 0; n < kValueFragments; ++n)
        v_cur[n] = v_pre[n];
    }
  }
  if (tid % kSoftmaxLanes == 0) {
    row_max[tid / kSoftmaxLanes] = running_max;
    row_sum[tid / kSoftmaxLanes] = running_sum;
  }
  __syncthreads();

  // --- epilogue ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
    const std::uint32_t query_head = row_block_head(rb);
    const std::uint32_t row_offset = row_block_offset(rb);
#pragma unroll
    for (std::uint32_t t = 0; t < kDimTilesPerWave; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        const std::uint32_t local_query = query_start + row_offset + row;
        if (local_query >= batch_size) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(local_query) * kAttnWidth) +
            (static_cast<std::size_t>(query_head) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr && lse_out == nullptr) {
          value *= 1.0F / (1.0F + __expf(-gate[offset]));
        }
        out_context[offset] = value;
      }
    }
  }
  if (lse_out != nullptr && wave == 0) {
    for (std::uint32_t rg = lane; rg < kRows; rg += 32) {
      const std::uint32_t rb = rg / 16;
      const std::uint32_t local_query =
          query_start + row_block_offset(rb) + (rg % 16);
      if (local_query >= batch_size) {
        continue;
      }
      const float denominator = row_sum[rg];
      lse_out[(static_cast<std::size_t>(row_block_head(rb)) * batch_size) +
              local_query] =
          (denominator > 0.0F) ? (row_max[rg] + logf(denominator)) : -INFINITY;
    }
  }
}

// The reranker's contract, narrowed from core's launcher: no `gate`, no FP32 KV
// planes, no `out_context_bf16`, no `rope`, no `lse_out`, no `key_begin`, no
// `first_query`, no pack workspaces, no `skip_kv_write`. `row_key_begin` is a
// required parameter because a packed batch is the only thing submitted here.
// `k` and `v` stay in the signature because the runner names them, but this
// route reads the FP16 cache the fused kernel wrote and never touches them.
// Everything one shape's launch needs, so the per-shape body is written once and
// the dispatch over the accelerated table stays one expression.
struct WmmaLaunchArgs {
  const float* q;
  __half* k_cache_f16;
  __half* v_cache_f16;
  float* out_context;
  std::uint32_t layer_idx;
  std::uint32_t start_pos;
  std::size_t batch_size;
  std::uint32_t max_context;
  AcceleratedAttentionShape shape;
  const std::uint32_t* row_key_begin;
  const std::uint32_t* row_prefix_end;
  const std::uint32_t* row_prefix_begin;
  hipStream_t stream;
};

// Launches through the one instantiation built for kShape and reports false for
// every other geometry, so the caller keeps its fallback. The static_assert ties
// the accelerated table to its instantiations: a row the tile cannot be built
// for is a compile error, not a silent runtime miss.
template <AcceleratedAttentionShape kShape>
[[nodiscard]] bool LaunchWmmaShape(const WmmaLaunchArgs& args) {
  static_assert(WmmaShapeIsInstantiable(kShape),
                "every accelerated shape must be instantiable by the WMMA tile");
  if (args.shape.num_heads != kShape.num_heads ||
      args.shape.num_kv_heads != kShape.num_kv_heads ||
      args.shape.head_dim != kShape.head_dim) {
    return false;
  }
  using Shape =
      WmmaShape<kShape.num_heads, kShape.num_kv_heads, kShape.head_dim>;
  constexpr std::uint32_t kKvHeads = Shape::kKvHeads;
  constexpr std::uint32_t kGqa = Shape::kGqa;
  constexpr std::uint32_t kKvWidth = Shape::kKvWidth;
  constexpr std::size_t block_size = kWmmaThreads;

  const std::size_t layer_cache_offset =
      static_cast<std::size_t>(args.layer_idx) * args.max_context * kKvWidth;
  auto* layer_k = args.k_cache_f16 + layer_cache_offset;
  auto* layer_v = args.v_cache_f16 + layer_cache_offset;
  const dim3 grid(static_cast<unsigned int>((args.batch_size + kWmmaQueryRows -
                                             1) /
                                            kWmmaQueryRows),
                  kKvHeads * (kGqa / kWmmaHeads));
  // The kernel keeps core's parameter list, so the four the launcher no longer
  // exposes are named at the call: gate off, no LSE plane, and a sweep over the
  // whole cache from key 0 / query 0 - the reranker always runs a full forward.
  g_wmma_attention_launches.fetch_add(1, std::memory_order_relaxed);
  WmmaCausalAttention<Shape, kWmmaQueryRows, kWmmaKeys>
      <<<grid, block_size, 0, args.stream>>>(
          args.q, /*gate=*/nullptr, layer_k, layer_v, args.out_context,
          args.start_pos, args.batch_size, /*lse_out=*/nullptr, /*key_begin=*/0U,
          /*first_query=*/0U, args.row_key_begin, args.row_prefix_end,
          args.row_prefix_begin);
  return true;
}

// Tries every instantiation the accelerated table declares, in table order. The
// matching geometry launches; the others return false without emitting work, so
// adding a row to the table adds an instantiation here by construction.
template <std::size_t... kIndexes>
[[nodiscard]] bool LaunchWmmaTable(const WmmaLaunchArgs& args,
                                   std::index_sequence<kIndexes...>) {
  return (LaunchWmmaShape<kAcceleratedAttentionShapes[kIndexes]>(args) || ...);
}

bool LaunchQwenWmmaAttention(
    const float* q, [[maybe_unused]] const float* k,
    [[maybe_unused]] const float* v, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    const std::uint32_t* row_key_begin,
    const std::uint32_t* row_prefix_end,
    const std::uint32_t* row_prefix_begin, hipStream_t stream) {
  const AttentionSupportParams support_params{
      .batch_size = batch_size,
      .start_pos = start_pos,
      .max_context = max_context,
      .num_heads = num_heads,
      .num_kv_heads = num_kv_heads,
      .head_dim = head_dim,
      .has_k_cache_f16 = k_cache_f16 != nullptr,
      .has_v_cache_f16 = v_cache_f16 != nullptr,
  };
  // Core's launcher also refused a non-zero `first_query` that was not a whole
  // tile; with first_query fixed at 0 and batch_size non-zero (part of the
  // support predicate) that guard cannot fire, so it does not come along.
  if (!IsWmmaAttentionSupported(support_params)) {
    return false;
  }
  const WmmaLaunchArgs args{
      .q = q,
      .k_cache_f16 = static_cast<__half*>(k_cache_f16),
      .v_cache_f16 = static_cast<__half*>(v_cache_f16),
      .out_context = out_context,
      .layer_idx = layer_idx,
      .start_pos = start_pos,
      .batch_size = batch_size,
      .max_context = max_context,
      .shape =
          AcceleratedAttentionShape{num_heads, num_kv_heads, head_dim},
      .row_key_begin = row_key_begin,
      .row_prefix_end = row_prefix_end,
      .row_prefix_begin = row_prefix_begin,
      .stream = stream,
  };
  return LaunchWmmaTable(
      args, std::make_index_sequence<kAcceleratedAttentionShapes.size()>{});
}

std::uint64_t WmmaAttentionLaunchCount() {
  return g_wmma_attention_launches.load(std::memory_order_relaxed);
}

}  // namespace gufo::qwen3_reranker::hip
#endif  // defined(ENGINE_ENABLE_HIP)
