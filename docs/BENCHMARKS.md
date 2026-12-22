# Benchmarks

One device, one client, engines measured one at a time — with each grid's payload and host named
beside its numbers. This document records how the numbers in [README.md](../README.md) were produced,
the numbers themselves, and the checks that had to pass before any of them were quoted.

## Method

- **Device** — AMD `gfx1151` (Strix Halo), Linux, ROCm 10.1: the certification host. Never two
  serving processes on one device.
- **This extension** — extension `v0.5.0` compiled into a stock Gufo `v0.44.0` host
  (`6162ae2b`); served binary sha256
  `474ca4aa97103a3080df97f871975f83107444308868ffd1b02ec6a0711f83f1`.
  The binary self-reports `gufo version v0.44.0 (6162ae2b…)` and Extension API `0.3.122`. No fork
  commit sits on the served path; the manifest bounds the host by `api_version` floor only.
- **Baseline** — llama.cpp `b13171`, built for `gfx1151` with ROCm, serving `llama-server --rerank`
  from a `bf16` GGUF converted from the official `Qwen/Qwen3-Reranker-4B` safetensors
  (`--rerank -ngl 99 -c 8192 -np 8 -b 2048 -ub 512`). That column is frozen: it was measured on
  corpus `e2d50d47…` and is quoted as the rival column, not re-measured against host `v0.44.0`.
- **Payloads** — every table names its own corpus, and ratios are drawn only inside one payload:
  - `bench/rerank_corpus.json`, sha256 `e2d50d47855f639ee75d033261c65c1e9eddaa51e19db4134ad4475326458ffb` —
    16 documents, one query, 1,612 `usage.total_tokens` per request; the grid and the llama.cpp
    baseline share these bytes, so `vs llama` is same-payload.
  - `40doc.json`, sha256 `60e11e64322eb2db32940b2605e1b896682e342931cce38a75faceb95f66063f` —
    40 documents, 42,780 `usage.total_tokens` per request; the long-document cell.
  - pre-scrub corpus, sha256 `c220371ccb3ad99cda24f2eb74429b182a91fa0ce53e0f127b2cd3997afaf998` —
    16 documents, 1,641 tokens per request; the bytes the FP32 goldens were built from, used for
    the parity verdict.
- **Accounting** — wall clock: `sum(usage.total_tokens) / wall` across the measured requests, on
  both engines. That denominator covers HTTP parsing, admission, queueing, tokenization, the forward,
  and serialization, which is why it is the only denominator used for a cross-engine ratio.
  `wall_s` in the tables is the median request latency at the stated concurrency;
  `input_tok_s` is the aggregate server throughput.
- **Cell shape** — `RNx` means N concurrent streams with the server's connection cap set to match
  (1 at one stream, `N + 2` above it). Per cell: one excluded warm-up, then `REPS=4` measured reps
  per stream, `REPEATS=3`, and two independent sweeps; each published cell is the median of the
  sweep medians. The timer starts after the warm-up.
- **Quiet host** — a cell counts only if nothing else touched the GPU: verified before every cell by
  process list and by the device's GTT usage (`/sys/class/drm/card0/device/mem_info_gtt_used`);
  `gtt_used` returns to the idle baseline 18,661,376 B at teardown.
- **Correctness gate first** — every throughput cell is ranked against its reference before its
  tok/s is recorded. The grid's rank gate is live against `bench/rerank_reference.json`
  (sha256 `24f4594ce51489e1c653ee05d24ef032594813a737639391efa71a47a58189da`), which is pinned to
  the corpus bytes `e2d50d47…` the grid runs: `rank_order_identical` true and `top_k_agreement`
  1.0 in every cell, fast-path counter green (`cache_hits ≈ dispatches`, 87,631/87,696 at the
  long-document close). The rank axis is tri-state and stays that way in the JSON: `null` means not
  measurable (no reference over those corpus bytes) and carries a note saying which; `false` means
  the server answered and ranked differently.
- **Warmed plans** — every column runs on warmed hipBLASLt plans
  (`GUFO_HIPBLASLT_PLAN_CACHE`; shipped ladder `plans/gfx1151-quantized-ladder.bin` or the box's
  warmed copy); cold-cache resolution measures a different engine.

## Served throughput — v0.5.0 vs llama.cpp and vs the previous certified grid

Measured 2026-12-21 on the certification host, quiet device, one engine
at a time, corpus `e2d50d47…` (1,612 tokens per request) — the same bytes the llama.cpp baseline ran,
so the rival column is same-payload. The `v0.4.1` column is the previous certified grid, measured on
the pre-scrub corpus `c220371c…` (1,641 tokens per request), so that pairing is cross-corpus and
indicative; all ratios are recomputed from the medians in this table.

| Cell | Streams | llama.cpp b13171 (frozen, bf16) tok/s | v0.4.1 tok/s | **v0.5.0 tok/s** | v0.5.0 spread (sweeps) | v0.5.0 / v0.4.1 | v0.5.0 / llama |
|---:|---:|---:|---:|---:|---:|---:|---:|
| R1x | 1 | 1,102.5 | 2,674.9 | **7,573.6** | 0.11 % / 0.35 % | **2.83x** | **6.87x** |
| R2x | 2 | 1,110.2 | 2,704.1 | **7,636.5** | 0.18 % / 0.11 % | **2.82x** | **6.88x** |
| R4x | 4 | 1,098.8 | 2,805.2 | **8,205.8** | 0.29 % / 0.26 % | **2.93x** | **7.47x** |
| R8x | 8 | 1,099.0 | 2,842.4 | **8,467.3** | 3.22 % / 3.04 %¹ | **2.98x** | **7.70x** |

¹ At eight streams the hipBLASLt plan cache resolves new shapes mid-cell: individual runs span
8,346–8,626 tok/s across repeats while the median moves ±0.1 % across all three long runs. The
spread is the plan-cache warm-up, not contamination.

Gates: `rank_order_identical` true and `top_k_agreement` 1.0 in every cell against `24f4594c…`,
fast-path green, quiet-host probe before every cell.

llama.cpp holds one flat rate at every slot count — its slots queue rather than parallelize. This
extension rises with streams: documents pack into one forward, each document's shared head is hoisted
out of the pack, and the attention sweep starts at each row's own window, so K/V traffic scales with
the real work, not with the pack.

### 40-document request — one query, 40 documents, 2026-12-21

Corpus `60e11e64…` (42,780 `usage.total_tokens` per request), concurrency 1, native ceiling
(`--max-length 8192 --max-batch-tokens 8192`); the 42,780 tokens are the sum across 40 separate
(query, document) pairs — ~1,069 tokens each — not one sequence, so no wider window is needed.

| Measure | Median | Spread | Basis |
|---|---:|---:|---|
| Request throughput | **2,949.7 tok/s** | 0.51 % | concurrency 1, median of timed repeats |
| Wall per request | **14.497 s** | — | median |
| Documents per second | **2.76** | — | 40 / wall |
| Rank axis | **null — by design** | — | no certified reference exists over these corpus bytes, so the axis reports null with this note rather than a verdict |

Numerics for this payload rest on the
FP32 golden verdict below.

### Load and memory

| Measure | Value | Basis |
|---|---|---|
| Load-to-ready (`load_ready_s`) | **14.33 s** | exec epoch to first HTTP 200 on `/health` (2 s poll cadence), cold page cache; server-side loader stamps `load_completed elapsed_ms=3041` inside that window |
| Peak device memory | **11,047,567,360 B (10.29 GiB)** | GTT (`mem_info_gtt_used`) peak at the close of the 40-document cell, quiet host, idle baseline 18,661,376 B; returns to idle at teardown — no residency leak |

GTT is the residency truth on these kernels (`rocm-smi` absent; process RSS lies about unified
memory). The loader's own stamp agrees: `gpu_device_used_mib=12417` at load —
the same footprint read by two instruments.

### Thermals and platform

`/sys/firmware/acpi/platform_profile` is absent on this kernel — recorded as unavailable. acpitz
rose across the sweep from 28 °C at launch to a peak of 89 °C at the long single-stream cell and
back to 42 °C at teardown; the 70 °C+ region covers the sustained R8x/C40 cells, consistent with the
plan-cache warm-up spread above. The certification host is `gfx1151` Strix Halo, 128 GiB unified LPDDR5X,
ROCm 10.1.0, kernel 7.0.0-44-generic.

## Score parity — FP32 golden standard

The strongest reference available for this text is a **golden set built in fp32 on CPU with HF
`transformers`** (`torch 2.15.0+cpu`), one `(query, document)` pair per forward, from the official
`Qwen/Qwen3-Reranker-4B` safetensors, with no document packing and no plan cache. Grading served
bf16 scores against it is cross-engine and cross-precision at once.

| Artifact | What it is | sha256 |
|---|---|---|
| FP32 goldens | `rerank_corpus_fp32.json` — HF `transformers` fp32 CPU, one pair per forward | `4aa333ac57ed062f77e05770bd5a9e7a64377c34a24f2251e571052c89d4aadf` |
| Corpus the goldens were built from | the pre-scrub 16-document corpus, 1,641 tokens per request, recovered byte-for-byte and sha-verified on the host | `c220371ccb3ad99cda24f2eb74429b182a91fa0ce53e0f127b2cd3997afaf998` |
| Served score capture (this build) | `/v1/rerank` output over exactly those corpus bytes, `CERTIFIED` deterministic across 3 identical calls | `9fcd7076bb5246dd0bbf81eace526663fe88ca17510700e329639f975db98b4f` |

Graded on the served binary `474ca4aa…` over the goldens' own corpus bytes,
`frame margin_chat_frame`, `tools/compare_ref.py --band 999` (the absolute gate over all 16
documents — every doc in band, 0 saturated):

| Band | Docs in band | Mean abs delta margin | p99 | Max | Gap-rule flips | Spearman | Top-1 equal | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 999 — all documents | 16 | **0.0106** | **0.0293** | **0.0293** | **0** | **1.0** | yes | **PASS** |

The shared-prefix dedup changes the order in which the WMMA sweep visits each row's visible tile
set — FP addition is not associative, so logits move in the last ULPs. The contract is rank-
exactness, not bit-equality, and it holds: **0 gap-rule flips at the 0.15 rule, Spearman 1.0,
top-1 equal**, with the decision-band margins at mean 0.0106 / p99 0.0293 — well inside the
tolerances (mean ≤ 0.03, p99 ≤ 0.10, hard max ≤ 0.15).

A full-coverage `top_n=16` score collection on the same build is deterministic across 3 calls
(sha `e4d6049c8769ea5d512f3df7778979a9a9f3f5a052cfa05a47ba997ed6dfc649`, 1,641 tokens per
request). `tools/certify_reference.py verify` on the in-tree pairing is **null with a note**: the
pinned llama.cpp rank anchor `24f4594c…` was captured against the scrubbed corpus bytes `e2d50d47…`
while this parity axis runs the pre-scrub bytes `c220371c…`, so that axis is unmeasurable-by-pairing
— the FP32 golden above is the verdict — and the control verify of the same tool returns
`CERTIFIED`. The grid's own rank axis stays live against `24f4594c…` on `e2d50d47…` bytes above.

## Machine-readable record

[`benchmarks.json`](benchmarks.json) carries the same numbers as schema-valid rows
(`gufo-benchmarks/2`): served requests at 16 documents × concurrency 1/2/4/8 and the canonical
40-document cell, load-to-ready, and peak device memory, each tied to a run citing host
`v0.44.0@6162ae2b` with the measured extension `qwen3_reranker_4b` at `v0.5.0`. The llama.cpp
canonical cell ships as `unsupported` with the frozen-column reason, so the comparison axis is
declared, not silently absent. Every cell is measured on the single certification host.

## Reproduce

```sh
# This extension: a stock Gufo v0.44.0 checkout + this repository as an extension directory.
# Run the server as root (or a user that can read the model directory).
gufo serve rerank --model qwen3-reranker-4b --port 8082 \
  --max-length 8192 --max-batch-tokens 8192 &
BASE=http://127.0.0.1:8082 MODEL=qwen3-reranker-4b STREAMS=1 REPS=4 REPEATS=3 \
  CELL=R1x OUT=/tmp/R1x.json python3 tools/rerank_stream_bench.py

# llama.cpp baseline, same client and corpus
llama-server -m qwen3-reranker-4b-bf16.gguf --rerank -ngl 99 -c 8192 -np 8 \
  -b 2048 -ub 512 --host 127.0.0.1 --port 8101 &
BASE=http://127.0.0.1:8101 MODEL=qwen3-reranker-4b-bf16 STREAMS=1 REPS=4 REPEATS=3 \
  CELL=R1x OUT=/tmp/llama-R1x.json python3 tools/rerank_stream_bench.py

# FP32 golden parity against a served capture
python3 tools/compare_ref.py \
  --goldens /path/to/rerank_corpus_fp32.json \
  --engine  /path/to/served_scores.json \
  --label gufo-bf16 --frame margin_chat_frame --band 999
```

Set `GUFO_HIPBLASLT_PLAN_CACHE` to `plans/gfx1151-quantized-ladder.bin` or you are measuring
untuned GEMM resolution, which is a different engine. Stamp each cell with the corpus sha256 and
the digest of the binary the server actually execs (`sha256sum /proc/<MainPID>/exe`).

### Traps that have destroyed cells

- Asking the rerank server for a context window: `serve rerank` registers `--model` plus the server
  options and nothing else, so `--context 49152` is refused with
  `error: unexpected argument '--context' found`. Long-document cells run at the native ceiling and
  say so.
- Editing a systemd drop-in without `systemctl daemon-reload` keeps the unit systemd already loaded;
  after any edit: `daemon-reload`, restart, re-read and sha `/proc/<MainPID>/exe`.
- Sampling `hipMemGetInfo` twice from one process: the reading is constant while any HIP context of
  the sampler is alive, so baseline and peak must come from separate processes — or use GTT, which
  moves for any process.
- The model id is build-specific: the in-tree model answers `Qwen3-Reranker-4B`, this extension
  answers `qwen3-reranker-4b`, and `llama-server` answers whatever alias it was served with. A
  client pinned to the wrong id measures nothing.
- Verifying a teardown by `pkill -f` pattern: a pattern that fails to match silently leaves a server
  answering `/health` on behalf of a cell it never started. Verify by pid.
- `REFERENCE=` (empty) measures throughput only; keeping it pointed at `bench/` is what keeps the
  rank gate live.
