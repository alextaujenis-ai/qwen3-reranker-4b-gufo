# Benchmarks

One device, one client, engines measured one at a time — with each grid's payload and host named
beside its numbers. This document records how the numbers in [README.md](../README.md) were produced,
the numbers themselves, and the checks that had to pass before any of them were quoted.

## Method

- **Device** — one AMD `gfx1151` GPU, Linux, ROCm 10.1. Both engines ran on the same machine, the
  same weights, and the same client; never at the same time.
- **Baseline** — llama.cpp `b13171`, built for `gfx1151` with ROCm, serving
  `llama-server --rerank` from a `bf16` GGUF converted from the official
  `Qwen/Qwen3-Reranker-4B` safetensors. One server served every cell — `--rerank -ngl 99 -c 8192
  -np 8 -b 2048 -ub 512` (`n_slots = 8`, `n_ctx_slot = 1024`, one model load, never restarted) — so
  the axis under test is client concurrency, not the slot count.
- **This extension** — the identity triple of the served binary: host **stock Gufo `v0.42.0`**,
  extension `v0.1.0`, binary sha256 `20b7319d00ca…`. No fork commit sits
  on the served path. The binary self-reports Extension API `0.3.92` and lists
  `qwen3_reranker_4b 0.1.0`. The build was configured from a checkout whose production code is
  byte-identical to the `v0.1.0` release and only differed in `docs/`, `tests/`, `bench/` and `plans/`. Stock core is verified at
  the file level: `hipblas_gemm.hip` and `prefill_chunk.cpp` match `git show v0.42.0:<file>` byte-for-byte, and
  the attention shape table is the stock single-row `kAcceleratedAttentionShapes`. The hipBLASLt plan database
  loads (`records=25 shapes=5`) and the dispatcher reports
  `event=attention route=wmma launches_fwd=36 layers=36`.
- **Payload** — `bench/rerank_corpus.json`, sha256
  `e2d50d47855f639ee75d033261c65c1e9eddaa51e19db4134ad4475326458ffb`: 16 documents, one query,
  `top_n` 10, byte-identical request body to both engines. llama.cpp reports 1,612
  `usage.total_tokens` for it; the extension's own per-request total is
  also 1,612 (6,448 tokens over the 4 reps at one stream, 51,584 over the 32 at eight), so both sides divide by the same token base, and each engine's tok/s is computed on its own reported total.
- **Payload per grid** — every grid block names its own corpus, and ratios are only drawn inside one
  payload. The llama.cpp baseline and the `v0.1.0` column run on the above `e2d50d47…` (1,612 tokens per
  request); `v0.2.0` through `v0.4.0` run on the certified pre-scrub bytes `c220371c…` (1,641), recovered
  from the pre-scrub tree and sha-verified on the box.
- **Accounting** — wall clock: `sum(usage.total_tokens) / wall` across the measured requests. That
  denominator covers HTTP parsing, admission, queueing, tokenization, the forward, and
  serialization on both sides, which is why it is the only denominator used for a cross-engine
  ratio.
- **Cell shape** — `RNx` means N concurrent streams with the server's connection cap set to match
  (1 at one stream, `N + 2` above it; llama.cpp keeps its eight slots and is driven with the same
  stream counts). Per cell: one excluded warmup, then 4 measured reps per stream, 3 independent
  repeats per cell, and two independent sweeps per engine. The timer starts after the warmup —
  starting it before divides 4 reps' tokens by 5 reps' wall time and reports 0.8x of the engine
  rate.
- **Quiet box** — a cell counts only if nothing else touched the GPU: no second model resident, no
  other serving process, verified before every cell by process list and by the device's GTT usage
  (`/sys/class/drm/card0/device/mem_info_gtt_used`). Both engines were measured in the same quiet
  window, one after the other. The probes bracket every run: before the first cell,
  `pgrep llama-server -> 0` with the reranker the only serving process and `:8082 /health` 200; after
  teardown, `unit=inactive rerank_procs=0 llama=0 ports(:8082|:8101)=0` and `gtt_used` back to
  18,661,376 bytes — byte-identical to the idle baseline both lanes recorded. With the reranker loaded and
  nothing else resident, `gtt_used` reads 8,508,055,552 bytes; that is the loaded reranker, not a co-tenant.
- **Correctness gate first** — every throughput cell is ranked against the certified reference
  (`bench/rerank_reference.json`) before its tok/s is recorded. A cell that returns non-200, or
  ranks differently from the capture, is `NO DATA` or `FAIL`, never a pass with a number attached.
  The two axes are tri-state and stay that way in the JSON: `null` means not measurable (no
  reference installed, or a reference captured against different corpus bytes) and carries a note
  saying which; `false` means the server answered and ranked differently.

## Served throughput — gufo + this extension vs llama.cpp

Measured on 2026-12-14, same quiet device, same corpus, one engine at a time. `tok/s` is the median
over the repeats of a sweep. llama.cpp `b13171` (frozen baseline, binary `3b331cc6…`) and the
**`v0.1.0`** extension grid (binary `20b7319d00ca…`) are over corpus `e2d50d47…` (1,612
`usage.total_tokens` per request); the **v0.2.0** sweep grid is over the certified corpus `c220371c…`
(1,641 per request). All ratios compare time, not numerators — token accounting is each server's own
`usage.total_tokens`.

| Cell | Streams | llama.cpp b13171 (bf16) tok/s | v0.1.0 tok/s | v0.2.0 tok/s | v0.2.0 pair (spread) | v0.2.0 vs llama | v0.2.0 vs v0.1.0 | Gates |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1x | 1 | 1,102.5 | 2,177.4 | **2,663.8** | 2,676.5 / 2,651.2 (0.95 %) | **2.42x** | **+4.9 %** | PASS |
| R2x | 2 | 1,110.2 | 2,116.5 | **2,679.6** | 2,677.2 / 2,682.0 (0.18 %) | **2.41x** | **+4.4 %** | PASS |
| R4x | 4 | 1,098.8 | 1,845.1 | **2,766.2** | 2,764.4 / 2,767.9 (0.13 %) | **2.52x** | **+23.2 %** | PASS |
| R8x | 8 | 1,099.0 | 1,500.1 | **2,805.1** | 2,803.4 / 2,806.7 (0.12 %) | **2.55x** | **+49.2 %** | PASS |

llama.cpp holds one flat rate at every slot count — its slots queue rather than parallelize. The
extension rises with streams: v0.1.0 was fastest at one stream and gave throughput back as concurrency
climbed (2,177.4 down to 1,500.1 at eight); v0.2.0 climbs across the range instead (2,663.8 up to
2,805.1), because the packed key sweep now starts at each row's own window and K/V traffic scales with
the real work. Gates are `rank_order_identical` and `top_k_agreement` per cell.

Raw sweeps as measured:

- llama.cpp `b13171` — R1x 1101.9 / 1103.1, R2x 1110.8 / 1109.7, R4x 1098.8 / 1098.8,
  R8x 1098.5 / 1099.4.
- v0.1.0 — R1x 2170.7 / 2184.1, R2x 2125.6 / 2107.4, R4x 1843.9 / 1846.2, R8x 1499.7 / 1500.5.
  The harness derives `run_id` from the answering binary's digest, so a forced repeat rewrites the same
  result file rather than writing a second record; sweep 1 was copied aside to
  `/opt/gufo/logs/20b7319d00ca-sweep1` before sweep 2 ran, and both sweeps are quoted from their own JSON.
- v0.2.0 — the pairs with spreads are in the table above, quoted from the per-sweep JSON under
  `/home/ai/rerank-fix/grid-v020/`.

### Attention sweep — the v0.2.0 grid

The `v0.2.0` extension opens the packed WMMA key sweep at the row-block window: a block starts where
its first row's window starts, rounded down to a whole 16-key tile, so the tiles in front of that window
— every one of them masked off for every row of the block — are never loaded. The v0.2.0 column in the
table above measures that build against the same host built from the `v0.1.0` tree on identical bytes, on
`amd2` (`gfx1151`), 2026-12-14 — the `v0.2.0 vs v0.1.0` column is that comparison, and the swept column
is `6cdfbcec61928c26` against the un-swept `c537cbf456eea071`.

- **Swept binary** — `/home/ai/sxs/build-stock42/gufo` sha256 `6cdfbcec61928c26…`
  (`6cdfbcec61928c2631c983653391937300141fe3d3901511fad84fb573a92b07`), stock Gufo `v0.42.0`,
  extension configured at build time with `-DGUFO_EXTENSION_DIRS=/home/ai/rerank-fix/ext`.
- **Un-swept baseline** — the same path built from the `v0.1.0` extension tree,
  `-DGUFO_EXTENSION_DIRS=/home/ai/sxs/ext-v0.1.0`, sha256 `c537cbf456eea071…`, same stock core, same
  plan cache (`plans-stock.bin`, `b78b875f0924…`).
- **Payload** — corpus `c220371ccb3ad99c…` (16 documents), **1,641 `usage.total_tokens` per request**.
- **Cell shape** — `REPS` ladder 40/20/12/8 at 1/2/4/8 streams, `REPEATS=2` (median of the pair),
  in-repo bench harness, server hand-served on `:8090` as root.
- **Self-gate** — `rank_order_identical` true and `top_k_agreement` 1.0 in every cell, plus the
  fast-path counter green: the engine agreeing with itself across its own repeats. Agreement with an
  external reference is the certified capture below.

The gain grows with the pack, which is where a masked-off key prefix costs real bandwidth: +4.9 % at one
stream, +4.4 % at two, +23.2 % at four, +49.2 % at eight. Throughput climbs across the range — 2,663.8 at
one stream up to 2,805.1 at eight.

The dispatcher restates its route line when the pack size changes, so the pack sizes above are checkable
on the served log (`GUFO_DISPATCH_TELEMETRY=1`). Distinct pack sizes per cell:
`1x rows=1664`, `2x rows=1664`, `4x rows=1664,4992`, `8x rows=1664,4992,6656`. Lines as served:

```
gufo.dispatch event=attention route=wmma launches_fwd=36 layers=36 rows=1664 forwards=1 forwards_total=213 launches_total=7668
gufo.dispatch event=attention route=wmma launches_fwd=36 layers=36 rows=4992 forwards=1 forwards_total=214 launches_total=7704
gufo.dispatch event=attention route=wmma launches_fwd=36 layers=36 rows=1664 forwards=1 forwards_total=217 launches_total=7812
gufo.dispatch event=attention route=wmma launches_fwd=36 layers=36 rows=6656 forwards=1 forwards_total=256 launches_total=9216
```

`launches_fwd=36 layers=36` is one accelerated launch per layer, checkable on the line itself; `rows`
moves between 1,664, 4,992 and 6,656 across consecutive forwards, and every change of that value is a
line on its own.

**Certified parity — FP32 golden, this build, both bands, 2026-12-14.** Graded on binary
`6cdfbcec61928c26…` served on `amd2` (`gfx1151`) with the served process's `exe` verified against that
digest, over the goldens' corpus bytes `c220371ccb3ad99c…` at 1,641 `usage.total_tokens` per request —
the same payload as the grid above. `frame margin_chat_frame`, gap rule 0.15. Served scores:
`53b2cc9305c5ef709fcdcca5f12757f2e2b76b9549aef67cda2277e97b67d83b`, byte-identical to the certified
capture of record: skipping all-masked tiles moves no score.

| Band | Docs | In band | Saturated | Mean abs delta | p99 | Max | Gap-rule flips | Spearman | Top-1 equal | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 7.0 — decision zone | 16 | 6 | 10 | **0.0083** | 0.0165 | 0.0165 | **0** | **1.0** | yes | **PASS** |
| 999 — all documents | 16 | 16 | 0 | **0.0115** | 0.0325 | 0.0325 | **0** | **1.0** | yes | **PASS** |

The goldens (`4aa333ac57ed062f…`) are HF `transformers` fp32 on CPU built from exactly these corpus
bytes, so this is the strongest reference available for this text; the llama.cpp capture `24f4594c…` sits
on different corpus bytes and grades different text. Bands, artifacts and the reproduce command:
[Golden score parity](#golden-score-parity-fp32-reference).


### The v0.3.0 grid — throughput holds, 2026-12-16

`v0.3.0` changes host-side plumbing only: the public-header include swap through the device TU
`launch_thunks`, loader validation guards, the tokenizer's two-door `Encode`/`EncodeText` frame defense,
and the manifest and docs. No kernel math and no packed-attention path changed, so the release gate on
throughput was "holds at or above `v0.2.0` within run noise" rather than a new speed claim. It passed,
and every cell came in above the `v0.2.0` cell it replaces.

| Cell | Streams | v0.3.0 tok/s | v0.3.0 pair (spread) | v0.3.0 vs llama | v0.3.0 vs v0.2.0 | Gates |
|---:|---:|---:|---:|---:|---:|---|
| R1x | 1 | **2,680.4** | 2,701.3 / 2,659.6 (1.56 %) | **2.43x** | **+0.62 %** | PASS |
| R2x | 2 | **2,692.7** | 2,693.8 / 2,691.6 (0.08 %) | **2.43x** | **+0.49 %** | PASS |
| R4x | 4 | **2,802.6** | 2,803.0 / 2,802.2 (0.03 %) | **2.55x** | **+1.32 %** | PASS |
| R8x | 8 | **2,841.3** | 2,841.7 / 2,840.9 (0.03 %) | **2.59x** | **+1.29 %** | PASS |

The concurrency curve keeps rising: 2,680.4 at one stream to 2,841.3 at eight, the same shape `v0.2.0`
showed, and the `llama.cpp` column above stays the flat reference at every slot count. Gates are
`rank_order_identical` true and `top_k_agreement` 1.0 in every cell, with the fast-path counter green.

- **Binary** — the `v0.3.0` extension built against stock Gufo `v0.42.0` core, served from the
  build tree on the box.
- **Box and date** — `amd2` (`gfx1151`), hand-served on `:8090` as root, measured 2026-12-16.
- **Payload** — the certified corpus `c220371ccb3ad99c…` (16 documents, 1,641 `usage.total_tokens` per
  request), in-repo bench harness, `REPS` ladder 40/20/12/8 at 1/2/4/8 streams, `REPEATS=2` (median of the
  pair).
- **Warmed plan cache** — the serving process logged
  `event=hipblaslt plan_cache instance=rerank_ext status=loaded records=25 shapes=5` and every
  `plan_source` line reads `source=database`. The same binary on a cold cache (`status=not_found`,
  `source=heuristic`) measured 2,457.5 / 2,454.9 / 2,533.6 / 2,549.2 — 8–10 % lower — so plan-cache state
  travels with these numbers, and every published column in this file is warmed.
- **Parity** — FP32 golden both bands PASS on this binary (decision-zone mean absolute delta **0.0083**,
  all-document band **0.0115**, **0** gap-rule flips, Spearman **1.0**), with served scores byte-identical
  to `v0.2.0`'s `53b2cc93…` — as expected when no kernel math moved.

### The v0.4.0 grid — kernel ownership moves, the measured rate does not

`v0.4.0` moves five kernel launches — `LaunchRMSNorm`, `LaunchBatchedRMSNorm`,
`LaunchBatchedResidualAdd`, `LaunchBatchedSwiGLUActivation`, `LaunchFloatToBfloat16` — out of the host
and into this extension under `gufo::qwen3_reranker::hip`, deletes `portable/ops.hpp`, and trims the
launch thunks to three forwarders. The bodies are verbatim ports from stock `v0.43.0`, so the release
gate on throughput is parity with the certified `v0.3.x` grid rather than a new speed claim.

| Cell | Streams | llama.cpp b13171 (bf16) | v0.3.x certified (warm) | v0.4.0 (warm) | v0.4.0 spread (pooled n=6) | v0.4.0 vs v0.3.x | v0.4.0 vs llama (cross-corpus) | Gates |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1x | 1 | 1,102.5 | 2,680.4 | **2,674.9** | 2,657.3 – 2,721.1 (2.39 %) | within noise (−0.21 %) | **2.43x** | PASS |
| R2x | 2 | 1,110.2 | 2,692.7 | **2,704.1** | 2,694.7 – 2,739.6 (1.66 %) | within noise (+0.42 %) | **2.44x** | PASS |
| R4x | 4 | 1,098.8 | 2,802.6 | **2,805.2** | 2,798.2 – 2,835.0 (1.31 %) | within noise (+0.09 %) | **2.55x** | PASS |
| R8x | 8 | 1,099.0 | 2,841.3 | **2,842.4** | 2,835.7 – 2,859.6 (0.84 %) | within noise (+0.04 %) | **2.59x** | PASS |

**Parity, not gain.** Every delta sits inside the spread of its own cell in the column beside it —
0.21 % against 2.39 %, 0.42 % against 1.66 %, 0.09 % against 1.31 %, 0.04 % against 0.84 % — and inside
this box's 1.5 % two-run noise floor, defined under Questions as *What is the noise floor here?*, so
no cell is a speedup and none is a regression. Vendoring relocated the device work; it did not change
it.

The spread column pools 3 repeats × 2 sweeps (n=6) where the certified `v0.3.x` column published the
spread of a 2-sample pair, and a pooled estimate is mechanically wider because it can capture tail
samples the pair never sees. On the certified basis this grid's R1x spreads were 1.81 % (sweep 1) and
1.51 % (sweep 2), both under the 2 % cool-down trigger, so no cell is owed a re-run.

Both sides of the parity comparison run corpus `c220371c…` with warmed hipBLASLt plans, which is what
makes it a legal comparison: the
serving process logged `event=hipblaslt plan_cache instance=rerank_ext status=loaded records=25
shapes=5` and every `plan_source` line in the warm log reads `source=database` (5 database, 0
heuristic).

The `vs llama` column is the arithmetic of the two columns beside it — 2.4262 / 2.4357 / 2.5530 /
2.5864 — and is labelled **cross-corpus** because the two sides are not the same payload: llama.cpp
`b13171` is frozen on corpus `e2d50d47…` at 1,612 `usage.total_tokens` per request while this grid runs
`c220371c…` at 1,641. That 1.8 % larger token base flatters the numerator, so the ratio is indicative
of the gap, not a same-payload measurement of it.

- **Host** — stock Gufo `v0.43.0`, Extension API `0.3.111`; the extension owns eight of the eleven launches and takes three from the
  public headers.
- **Binary** — `/opt/gufo/build/v0.43.0/gufo`, sha256 `8c5204d6a8e52394…`. Measured at extension
  `v0.4.0`: the tree hashes `e877fde4647afd19…` for
  `tests/wmma_multishape_test.cpp` and `3852bdff9625c1ea…` for `src/hip/kernels/ops.hpp` equal the
  published blobs, so the measured tree is the published tree.
- **Machine-readable record** — [`benchmarks.json`](benchmarks.json) carries the same numbers as typed
  rows (served requests at 1/2/4/8 streams on 16 documents, the 40-document cell, load-to-ready and peak
  device memory), each tied to the run id `gufo-2026-12-20-v040-amd2`. It lists no llama.cpp row: the
  rival column is frozen history, so it lives in the tables above rather than in a fresh release file.
- **Box and date** — `amd2` (`gfx1151`), hand-served on `:8090` with `GUFO_DISPATCH_TELEMETRY=1`,
  measured 2026-12-20.
- **Payload** — corpus `c220371ccb3ad99cda24f2eb74429b182a91fa0ce53e0f127b2cd3997afaf998` (16 documents,
  1,641 `usage.total_tokens` per request), recovered byte-exact from the pre-scrub tree
  and sha-verified on the box: the same bytes as the
  certified `v0.3.x` grid.
- **Cell shape** — `REPS` ladder 40/20/12/8 at 1/2/4/8 streams, `REPEATS=3`, two independent sweeps, so
  each published cell is the median of 6 samples; harness `b661d3f349579baf`, identical to the
  `v0.3.x` grid's.
- **Rank gate first** — reference `bench/rerank_reference.json` (sha256 `8afc17c7…`,
  `corpus_sha256=c220371c`): `rank_order_identical` true and `top_k_agreement` 1.0 in every cell, with
  the fast-path counter green (`dispatches=2268 cache_hits=2263` on the gate run). That reference is a
  live `Qwen3-Reranker-4B-oQ8e` capture, so this axis is **cross-precision bf16-vs-oQ8e**, not a
  llama.cpp comparison — the llama.cpp bf16 capture `24f4594c…` sits on `e2d50d47…` and grades other
  text. The reference's tail is tight: the pos4→pos5 gap is 0.00186 and the pos8–pos10 gaps are 4.1e-4
  and 1.8e-4, so top-3 agreement is the hard gate and a tail flip at this pairing is instrument noise.
- **Quiet box** — `pgrep -af "serve[ ]rerank"` reported one reranker and zero `llama-server` at every
  cell bracket; GTT residency rose with pack depth (8.94 GB at R1x to 10.47 GB after R8x) and stayed
  up, which is the resident arena plus a loaded plan cache, not a co-tenant.
- **Route** — `event=attention route=wmma launches_fwd=36 layers=36 rows=1664 forwards=1
  forwards_total=1 launches_total=36`: one accelerated launch per layer, and `rows` moves across the
  ladder as packs grow.

**FP32 golden parity on this binary — and the served scores are byte-identical.** Graded on
`8c5204d6a8e52394…` against the goldens `rerank_corpus_fp32_amd2.json` (`4aa333ac…`) over their own
corpus bytes `c220371c…`, sha-verified on the box — the strongest pairing available, since the goldens
and the payload are the same text. `frame margin_chat_frame`, gap rule 0.15.

| Band | Docs | Mean abs delta | p99 | Max | Gap-rule flips | Spearman | Top-1 equal | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 7.0 — decision zone | 6 | **0.0083** | 0.0165 | 0.0165 | **0** | **1.0** | yes | **PASS** |
| 999 — all documents | 16 | **0.0115** | 0.0325 | 0.0325 | **0** | **1.0** | yes | **PASS** |

The served-score capture hashes to `53b2cc9305c5ef709fcdcca5f12757f2e2b76b9549aef67cda2277e97b67d83b`
— the collection of record since it was first certified on the `v0.2.0` sweep binary
`6cdfbcec61928c26…`, matched by `v0.3.0`, and matched again here: a **three-version-stable numerics
chain** `v0.2.0 → v0.3.x → v0.4.0` on one digest. Five kernel launches were replaced with ports
and every score came out the same byte, which is the numeric proof that the ports are faithful, and it
is the reason the throughput table is read as parity rather than as a new engine.

### Long-document profile — 40 documents in one request, 2026-12-20

The grid above is a 16-document request. This cell asks what one request looks like when the document
set is 40 documents / ~24,000 words, on the same `amd2` box, the same binary `8c5204d6a8e52394…` and
the same warmed plan cache.

| Measure | Value | Basis |
|---|---|---|
| Request wall time | **15.03 s** (three timed repeats at 2,826.6 – 2,834.1 tok/s) | concurrency 1, median |
| Input token rate | **2,829.8 tok/s** (2,826.6 – 2,834.1, 0.27 % spread) | 42,519 `prompt_tokens` / wall |
| Documents per second | **2.66** | 40 / wall |
| Load-to-ready | **3.00 s** (3.04 / 3.00 / 3.00) | page cache evicted each run, exec → first 200 `/health` |
| Peak device memory | **10,946,695,168 B (10.19 GiB)** | hipMemGetInfo total−free peak (15,212,085,248) minus the no-server baseline (4,265,390,080), sampled at 100 ms in separate processes |
| Rank axis | **null — by design** | no certified reference exists over corpus `0bab168fb60810fe…`, so the axis reports null with this note rather than a verdict |

For scale, the same build answers a 16-document / 1,641-token request in 0.6135 s at one stream: the
40-document request carries 25.9x the tokens (42,519 against 1,641) in 24.5x the wall clock, so the packing path stays linear in
the document set with no per-request cliff.

Correctness for this payload rests on the parity result above — served scores byte-identical to
`53b2cc93…` and both golden bands PASS — not on a rank comparison against a reference that does not
exist for these bytes.

Two things a reader should take from the cell:

- **No `--context` on a rerank serve line.** The rerank modality registers `--model` plus the server
  options and nothing else; asking for a context window is refused outright:

  ```
  error: unexpected argument '--context' found
    Usage: gufo serve rerank --model <DIR> --port <N>
  ```

  The cell is therefore `measured-at-native-ceiling`: `--max-length 8192 --max-batch-tokens 8192`,
  documents unshrunk. That is sufficient because the 42,519-token figure is the **sum** across 40
  separate (query, document) pairs — about 1,063 tokens each — not one sequence, and every document is
  capped below the 8,192-row pack limit by the adapter. The server confirms it: `prompt_tokens=41089,
  documents=40`, pack rows observed at 7,296 / 8,192 / 3,456, six forwards for the request.
- **hipMemGetInfo is only comparable across processes.** The reading is constant while any HIP context
  of the sampling process itself is alive, so repeated samples from one process never move. The valid
  method — and the one used here — is one measurement with no server resident and another with the
  server resident, subtracted. GTT (`mem_info_gtt_used`) agrees within 0.4 % (idle 18,706,432 → loaded
  8,423,559,168 → in-flight 10,932,264,960) and is corroboration only; the published figure comes from
  hipMemGetInfo.

### The v0.5.0 grid — shared-prefix dedup and pitched weights, 2026-12-21

Every number in this section was measured on `gfx1151` on 2026-12-21 at `8c5fea4`, gated against the
certified rank anchor `24f4594c…`.

Two mechanisms ship together in this build:

- **Shared-prefix dedup, always on** — every scored sequence is
  `[system prefix][<Instruct>/<Query>/<Document> head][body][tail]`, so within a request all documents
  share their head; a pack hoists the shared span (floor: 32 rows) once and packs suffix rows behind it,
  executing `T − (P−1)·S` rows instead of `T` — up to ~3x fewer rows on short-document ranking. RoPE
  origins subtract the hoist span so suffixes continue their own document's position stream, answer rows
  scatter back through `slot × shared`, and the union visibility mask
  `[0, head) ∪ [window, row)` gives every row exactly the keys it saw un-hoisted. The contract is
  rank-exactness, not bit-equality: the WMMA sweep visits the same visible tile set in a new order, and
  FP addition is not associative, so logits can move in the last ULPs. Every cell measured holds the
  contract at **0 rank flips**.
- **Weight pitch (`k + 64`)** — the seven projection weights per layer upload at `k + 64` elements of
  pitch through the pinned staging buffer, rows verbatim with the pad zeroed once, and both GEMM legs —
  the tuned `hipBLASLt` route and the `hipBLAS` fallback — carry `lda = WeightPitch(k)`; embeddings,
  head rows, norm gains and all activations stay contiguous. Rows move whole and padding sits strictly
  outside the row width, so the same selected kernel produces bit-identical output; kernel selection is
  instrumented per shape.

Grid, `amd1` (`gfx1151`), corpus `bench/rerank_corpus.json` (`e2d50d47…`, 1,612 `usage.total_tokens`
per request), `REPS=2 REPEATS=2`, median of 2×2 samples, rank gate against the certified llama.cpp
capture `24f4594c…`:

| Cell | Streams | median tok/s | min–max | spread | Gates | vs v0.4.1 certified | vs llama b13171 |
|---:|---:|---:|---:|---:|---|---:|---:|
| R1x | 1 | **7,612.1** | 7,598.8 – 7,625.4 | 0.35 % | PASS | **2.85x** (2,674.9) | **6.90x** (1,102.5) |
| R2x | 2 | **7,666.0** | 7,656.6 – 7,675.3 | 0.24 % | PASS | **2.84x** (2,704.1) | **6.91x** (1,110.2) |
| R4x | 4 | **8,228.5** | 8,226.5 – 8,230.5 | 0.05 % | PASS | **2.93x** (2,805.2) | **7.49x** (1,098.8) |
| R8x | 8 | **8,623.2** | 8,619.8 – 8,626.6 | 0.08 % | PASS | **3.03x** (2,842.4) | **7.85x** (1,099.0) |

Gates are `rank_order_identical` true and `top_k_agreement` 1.0 in every cell, with the fast-path
counter green (dispatches 1,512 → 11,592, cache hits ~99.7 %). The `vs llama` column divides the
llama.cpp column of the section table above — **same corpus** `e2d50d47…`, so those ratios are
same-payload. The `vs v0.4.1` column compares against the certified `v0.4.1` grid, which ran corpus
`c220371c…`, so that pairing is **cross-corpus** and indicative.

Long-document cells, corpus `40doc.json` (`60e11e64…`), rank gate against the wave-4 reference
`fcfd164e…`:

| Cell | Box | median tok/s | min–max | spread | Rank gate | vs wave-4 BASE |
|---:|---|---:|---:|---:|---|---:|
| C40 | amd1 | **2,965.6** | 2,962.2 – 2,969.1 | 0.23 % | identical, top_k [1.0, 1.0] | **+8.0 %** (BASE 2,744.8) |
| C40 | amd2 | **2,736.4** | 2,734.9 – 2,737.9 | 0.11 % | identical, top_k [1.0, 1.0] | **+7.6 %** (BASE 2,543.2) |

The arm behaves identically on both boxes: C16 `amd2` 7,448.5 vs `amd1` 7,612.1 = 97.9 %, C40 2,736.4
vs 2,965.6 = 92.3 % — matching the boxes' own wave-4 BASE gap (92.7 %). The 40-document pack is where
dedup pays most visibly: a coalesced two-query pack printed
`dedup pack rows=4710 shared=61 groups=1 segments=17` in the serve log of the same dedup code — 16
documents from two different queries in one forward, 915 rows hoisted out of 5,625.

FP32 golden parity on this build (`amd2`, goldens `4aa333ac…` over their own corpus bytes `c220371c…`,
`frame margin_chat_frame`, gap rule 0.15):

| Band | Docs in band | Mean abs delta | p99 | Max | Gap-rule flips | Spearman | Top-1 equal | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 7.0 — decision zone | 6 | **0.0077** | **0.0235** | 0.0235 | **0** | **1.0** | yes | **PASS** |

`tools/certify_reference.py verify` against the in-tree reference: RC=0, `reference_sha256 24f4594c…`
— a byte-exact match to the certified rank anchor of record.

- **Binary** — stock Gufo `v0.43.0` relinked with `-DGUFO_EXTENSION_DIRS=<exp/v050>`, sha256
  `5f32c0b80f80…`; the same sources built on both boxes (`runner.cpp a95d0a01…`,
  `weight_pitch.hpp ee003718…` byte-identical), 0 warnings on touched files.
- **Harness** — `tools/rerank_stream_bench.py` `b661d3f349579baf`, one excluded warmup per cell,
  connection cap matched to the stream count, medians quoted.
- **Warmed plan cache** — `/tmp/amd1-plans.bin` on `amd1`, `/tmp/g2-plans.bin` on `amd2`; plan
  counters live in every cell. These columns run on the boxes' warmed plan copies, not the shipped plan
  database — the same stance the dedup-only anchors used.
- **Quiet box** — bracketed `pgrep llama[-]server` = 0 and a GTT probe bracket every cell;
  GTT ~8.7–9.2 GB reranker-resident during cells, back to the idle 18,661,376 B at teardown.
- **Dedup-only reference points** (same lineage, measured earlier the same day): C16 6,727.8 and
  C40 2,889.8 — the combined build adds **+13.1 %** on R1x and **+2.6 %** on C40 over those anchors,
  which is where the pitch repack shows up.

## Score parity against the reference

This block is the `v0.1.0` grid's parity gate: llama.cpp's capture over the post-scrub corpus
`e2d50d47…`, graded on binary `20b7319d00ca…`.

Throughput is quoted only for a build that scores like the reference engine. The capture
(`bench/rerank_reference.json`, sha256
`24f4594ce51489e1c653ee05d24ef032594813a737639391efa71a47a58189da`) is llama.cpp `b13171` serving the bf16 GGUF
built from the official safetensors, so the deltas below are **cross-engine** agreement: this
extension's scores against llama.cpp's on the same 16 documents and the same request body. Each
engine's own `rank_order_identical` result is a weaker thing — stability across its own repeats — and
is reported as such, not as agreement between engines.

- Median absolute score delta: **3.97e-05 at one stream (3.22e-05 – 3.97e-05 across all eight cells)**
- Worst absolute score delta: **0.0061** at one and two streams, 0.0075 at four and eight
- Rank-order flips vs the reference: **0**
- `top_k_agreement`: **1.0 in every cell**
- The same comparison in logit space: median |delta| of `yes - no` **0.0093 – 0.0115**

Parity is the ranking contract, not a bit-exactness claim: bf16 accumulation order differs between
engines, so scores land within the band above rather than on top of each other. What has to hold —
and holds in every cell measured here — is that the order and the top-k set are the reference's.

## Golden score parity (FP32 reference)
The block above grades this extension against llama.cpp: two engines, both bf16. That is the comparison
a deployer asks for, and it is not the strongest reference available. The strongest is a **golden set built
in fp32 on CPU with HF `transformers`** (`torch 2.15.0+cpu`), one `(query, document)` pair per forward,
from the official `Qwen/Qwen3-Reranker-4B` safetensors, with no document packing and no plan cache.
Grading served bf16 scores against it is **cross-engine and cross-precision** at once.

Three artifacts, named separately because they are three different things:

| Artifact | What it is | sha256 |
|---|---|---|
| FP32 goldens | `rerank_corpus_fp32_amd2.json` — HF `transformers` fp32 CPU, one pair per forward, created 2026-12-07 | `4aa333ac57ed062f77e05770bd5a9e7a64377c34a24f2251e571052c89d4aadf` |
| Corpus the goldens were built from | the 16-document corpus as it stood before the scrub, recovered byte-for-byte from the pre-scrub tree | `c220371ccb3ad99cda24f2eb74429b182a91fa0ce53e0f127b2cd3997afaf998` |
| Served score collection | this extension's `/v1/rerank` output over exactly those corpus bytes, which is what the two verdicts below grade | `53b2cc9305c5ef709fcdcca5f12757f2e2b76b9549aef67cda2277e97b67d83b` |

The llama.cpp capture used above (`24f4594c…`) is a fourth thing again — a bf16 `llama-server` capture
over the current corpus — and is not the FP32 reference. The short label that appears in the served
collection's filename names the engine build that was graded; it is not a
reference digest. The served collection is a determinism claim about the engine, not a reference either.

Both verdicts were re-derived on 2026-12-14 from a capture taken off the **served stock binary** —
the same process that produced every throughput cell above — posted
against the goldens' corpus bytes. That capture is **bit-identical** to the collection of record at
`53b2cc93…` across all 16 documents, so the numbers below describe the artifact that ships, not a
historical build.

| Band | Docs in band | Mean abs delta | p99 | Max | Rank flips | Spearman rho | Top-1 equal | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 7.0 — decision zone | 6 | **0.0083** | 0.0165 | 0.0165 | **0** | **1.0000** | yes | **PASS** |
| 999 — all documents | 16 | **0.0115** | 0.0325 | 0.0325 | **0** | **1.0000** | yes | **PASS** |

**What the bands mean.** `--band` cuts on the *golden's* absolute margin, not on anything the served
engine chooses: the tolerances (mean ≤ 0.03, p99 ≤ 0.10, hard max ≤ 0.15) apply only to documents whose
fp32 margin lies within ±7 of zero. Ten of the 16 sit past that line, where a golden score like
`1.87e-06` carries one significant digit and the margin it implies is uncertain by more than any absolute
tolerance — including them would gate the reference's precision rather than the engine's numerics. Band
7.0 excludes them; band 999 deliberately includes them as the stricter absolute check. The scale-free
axes — the 0.15 gap rule, Spearman, top-1 — run over all 16 documents at both bands. The saturated tail
alone reports mean 0.0134, max 0.0325.

**What this does not claim.** Absolute accuracy on this corpus is not certifiable: it is
saturation-dominated, so the rank axes carry the verdict and the decision-zone delta is the number that
means anything. The goldens were built from the pre-scrub corpus, and the scrub rewrote exactly two
documents — indices 4 and 12, margins −12.03 and −11.23, both in the saturated tail. Band 7.0's decision
zone is indices 1, 2, 9, 13, 14 and 15, which contains neither, so band 7.0 stands on text the scrub never
touched; band 999 includes both rewritten documents, so its mean and p99 describe pre-scrub bytes for those
two.

**Reproduce** — pure stdlib, no GPU and no network, against a served capture. `--engine` is a
`[[index, score], …]` file; `compare_ref.py` does not take a URL.

```sh
# capture: POST the goldens' corpus bytes to a running server, keep [index, score] pairs
python3 tools/compare_ref.py \
  --goldens /path/to/rerank_corpus_fp32_amd2.json \
  --engine  /path/to/served_scores.json \
  --label gufo-bf16 --frame margin_chat_frame --band 7.0
# and again with --band 999
```

The goldens are generated off this repository by `tools/make_goldens.py` and are not bundled here; point
`--goldens` at your copy. `tools/certify_reference.py verify` prints `CERTIFIED` for the in-tree corpus
`e2d50d47…` and reference `24f4594c…`, which is the llama.cpp pair — a different gate from this one.

## Questions

**Why is llama.cpp the baseline?** It is the reranker most people actually deploy today:
`llama-server --rerank` is the default way to serve this checkpoint outside a training stack, it
runs on the same GPU with the same weights, and it exposes the same `/v1/rerank` contract, so one
client measures both. A baseline that was not runnable on your hardware would not answer the
question anyone is asking, which is "what do I get over what I already have?"

**Why does the ratio move with concurrency?** Because the two engines scale differently, not
because the payload changes. This extension is serial across the forward — a mutex hands the device
one forward at a time — so admitting more streams buys headroom in the batch, not another device.
What that headroom is worth depends on how much of the batch is wasted work: on the un-swept `v0.1.0`
build more streams meant more masked-off key tiles, and throughput fell from 2,177.4 tok/s at one
stream to 1,500.1 at eight (−31 %) while median latency rose from 0.59 s to 6.93 s. Opening the packed
key sweep at each row-block's own window turned that curve upward — the shipping build climbs from
2,674.9 at one stream to 2,842.4 at eight on the same payload. llama.cpp's slots are independent contexts, and a rerank request is one forward
over the whole document batch, so they never engage: with eight slots live for every cell it measured
1098.8–1110.2 tok/s (worst repeat-to-repeat spread 1.34 %) while its median latency grew from 1.46 s
at one stream to 9.18 s at eight. The slots were there and the throughput never moved. The ratio is
therefore tracking this engine's curve, and the honest way to quote it is per cell rather than as one
number for all concurrencies.

**What does parity prove, and what does it not?** It proves that the fast path is still the same
model: same frame, same `yes`/`no` read, same ranking, on the same bytes the reference was captured
from. It does not prove the scores are better than anyone else's, and it does not cover payloads
outside the corpus — a document long enough to truncate, or a different instruction, is a different
measurement and would need its own capture.

**What is the noise floor here?** On the certified 2-sample basis the widest cell spread in the table is
1.56 % (`v0.3.0` R1x); llama.cpp's worst cell is 1.34 % at R2x and every other cell of that engine was
under 0.9 %. The `v0.4.0` grid reports a pooled n=6 spread instead, which is mechanically wider than a
pair spread because it can capture tail samples a pair never sees: its R1x figure is 2.39 % pooled
against 1.81 % and 1.51 % per sweep. A cell must span at least a second of wall clock to count. So:
differences below about 1.5 % between two runs of the same cell on this box are not a result, and a
comparison is only quotable when both sides use the same estimator — which is why the `v0.4.0` parity
statement leans on the per-sweep numbers beside the certified pairs, not on the pooled column. Anything measured on
a busy device — a second model resident, another tenant — is outside this table entirely: co-tenancy
is unmeasured at this revision, and [Support](SUPPORT.md) lists a quiescent device as part of the
supported configuration.

**How do I reproduce it?** Serve each engine on the same box, run the same client, and check the
gate before reading the number:

```sh
# This extension (a stock Gufo checkout + this repository as an extension directory)
# The bench stance raises --max-connections to match the stream count (1, else streams + 2).
# Run the server as root, or as a user that can read the model directory: a checkpoint under
# /opt/models/gufo/ owned by root is unreadable by a regular user, and the probe then fails with
# "rerank provider not available for model: …" rather than a permission error.
gufo serve rerank --model qwen3-reranker-4b --port 8082 &
BASE=http://127.0.0.1:8082 MODEL=qwen3-reranker-4b STREAMS=1 REPS=4 REPEATS=3 \
  CELL=R1x OUT=/tmp/R1x.json python3 tools/rerank_stream_bench.py

# llama.cpp, same client and corpus
llama-server -m qwen3-reranker-4b-bf16.gguf --rerank -ngl 99 -c 8192 -np 8 \
  -b 2048 -ub 512 --host 127.0.0.1 --port 8101 &
BASE=http://127.0.0.1:8101 MODEL=qwen3-reranker-4b-bf16 STREAMS=1 REPS=4 REPEATS=3 \
  CELL=R1x OUT=/tmp/llama-R1x.json python3 tools/rerank_stream_bench.py
```

### Traps that have destroyed cells

- Asking the rerank server for a context window. `serve rerank` registers `--model` plus the server
  options and nothing else, so `--context 49152` is refused with
  `error: unexpected argument '--context' found`. A long-document cell runs at the native ceiling
  (`--max-length 8192 --max-batch-tokens 8192`) and says so; the per-document cap in the adapter means a
  ~1,100-token document never needed a wider window.

- Editing a systemd drop-in without `systemctl daemon-reload` keeps the unit systemd already loaded,
  so a cell runs with the multiplier you meant and reports the one you did not get. After any edit:
  `daemon-reload`, restart, re-read and sha `/proc/<MainPID>/exe`.
- Load a co-resident model before the reranker. Starting the reranker first starves it and the other
  server exits on a device-memory refusal mid-window.
- Sampling `hipMemGetInfo` twice from one process. The reading is constant while any HIP context of
  the sampler's own is alive, so the second sample never moves and the delta comes out zero. Baseline and
  peak must come from separate processes: one run with no server resident, one with the server resident.
- The model id is build-specific: an in-tree build answers `Qwen3-Reranker-4B`, this extension
  answers `qwen3-reranker-4b`, and `llama-server` answers whatever alias it was served with. A client
  pinned to the wrong id measures nothing.
- Verify a llama.cpp teardown by pid, never by a `pkill -f` pattern: a pattern that fails to match
  silently leaves a server answering `/health` on behalf of a cell it never started.

`REFERENCE=` (empty) measures throughput only; leaving it pointed at `bench/` is what keeps the rank
gate live. Stamp each cell with the corpus sha256 and the digest of the binary the server actually
execs (`sha256sum /proc/<MainPID>/exe`) — a cell that cannot name its binary cannot be reproduced.
Set `GUFO_HIPBLASLT_PLAN_CACHE` to `plans/gfx1151-quantized-ladder.bin` or you are measuring
untuned GEMM resolution, which is a different engine.
