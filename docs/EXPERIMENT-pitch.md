# EXPERIMENT: weight pitch repack (k + 64) at upload

**Mechanism.** The seven projection weights per layer are uploaded into device
buffers pitched at `WeightPitch(k) = k + 64` elements per row (`src/hip/
weight_pitch.hpp`), rows copied verbatim by `hipMemcpy2D` through the existing
pinned 32 MiB staging with the padding zeroed once — the in-tree recipe at
gufo v0.43.0 `engine.cpp` (`put_pitched` :266-275, `UploadRows` :179-186). The
wider stride is carried to both GEMM legs: the tuned hipBLASLt route takes an
explicit `lda` on `Run` and builds the A layout with it, and the hipBLAS
fallback is a local `hipblasGemmEx` call in `runner.cpp` with `lda =
WeightPitch(k)` mirroring core `hipblas_gemm.hip:88-101`, because the core
thunk bakes `lda = K` and would read wrong data over a pitched buffer (the
fallback-leg guard: upload rewrite and lda rewrite land in one commit, and
`LaunchHipblasGEMMBF16` is no longer called — its thunk export in
`launch_thunks.{hpp,hip}` is left in place, now unreferenced). Embedding,
head rows, norm gains, and all activations stay contiguous, exactly as in the
wave-2 report's target map.

**Expected tok/s.** 0-3 %; structurally ~0 on R1x single-doc (weight-streaming
bound — pitch adds no bytes to the read set) and the whole chance sits on R8x
deep packs (compute/L2-bound row-head decorrelation). Any delta < 1.5 % is NO
GAIN (box noise floor).

**Numerics claim — conditional bit-identity.** The repack moves each row
verbatim and pads strictly outside the row width; hipBLASLt/hipBLAS derive
reads from the layout extents, and no vendored kernel ever sees a weight
matrix (verified in wave-2 §3), so same selected kernel ⇒ bit-identical
output. The condition is kernel selection: pitched row heads drop from the
256 B alignment class to the 16 B class, which can make Tensile/rocBLAS
reselect, and a different kernel can reorder accumulation. Reselection on the
tuned leg is instrumented (`plan_source ... source=heuristic` per shape); the
fallback leg reselects silently, which is why the tuned-route bit-identity is
asserted directly in `tuned_gemm_test.cpp` (same bytes at lda = k vs k + 64,
two route instances, `memcmp` equality) and the fallback leg is exercised by
the single-doc smoke cell below.

**Memory delta.** +2840 KiB/layer padding (q 512 + k 128 + v 128 + o 320 +
gate 1216 + up 1216 + down 320 KiB) × 36 layers = +99.84 MiB, +1.44 % of
projection bytes on a 128 GiB unified box. Pitched row pitches: 2624/4160/
9792 elements (5248/8320/19584 B) — all multiples of 16, none of 64.

**Bench cell (wave 4).** rerank-bench formation, both arms pointed at the
shipped plan DB (`GUFO_HIPBLASLT_PLAN_CACHE=plans/gfx1151-quantized-ladder.bin`
sha b78b875f…, arm caches under /tmp only): 40-doc R1x and 16-doc R8x with the
rank gate (`rank_order_identical true`, `top_k_agreement 1.0`) inside every
cell, **plus one single-document smoke cell** (rows = 1 declines
`TunesProjectionShape`, so it is the only routine traffic on the pitched
hipBLAS leg — a broken lda there is wrong scores the pack cells cannot see).
Gate on the wave-2 report §5: record every `gufo.dispatch event=hipblaslt
plan_source` line; shapes that flipped `database` → `heuristic` confound the
delta, break the tie with both arms cache-unset. The plan DB file itself is
untouched by this arm; stale records fail replay validation at the pitched
layout and retune once per shape (perf, not correctness).

**Rollback.** Revert the branch's commits; no on-disk artifact changes.
