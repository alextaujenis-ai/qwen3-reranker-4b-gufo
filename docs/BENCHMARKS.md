# Benchmarks

One device, one client, engines measured one at a time — with each grid's payload and host named
beside its numbers. This document records how the numbers in [README.md](../README.md) were produced,
the numbers themselves, and the checks that had to pass before any of them were quoted. The
machine-readable record of the same run is [benchmarks.json](benchmarks.json).

## Method

- **Device** — AMD `gfx1151` (Strix Halo), Linux, ROCm 10.1: the certification host. One serving
  process on the device at a time, exclusive formation for the whole measurement window.
- **This extension** — extension `v0.6.0`, measured at revision
  `13d91cd97d6ff1e1f0d3b35ee41b3bd4da556acc`, compiled into a stock Gufo `v0.46.0` host
  (`bfb658d4fc406042e2bac270613df935a41678f9`, Extension API `0.3.154`). No fork commit sits on
  the served path; the manifest bounds the host with `api_version ">= 0.3.111, < 0.3.155"`.
- **Baseline** — llama.cpp `b13368-7b923e60` (release v1.2.0), built for `gfx1151` with ROCm,
  serving `llama-server --reranking` from a `bf16` GGUF converted from the official
  `Qwen/Qwen3-Reranker-4B` safetensors. Both engines answered `POST /v1/rerank` and reported
  `usage.total_tokens`, so every ratio below is same-payload.
- **Payloads** — every table names its own corpus:
  - web search: 16 documents of ~128 tokens each, one query per request;
  - RAG query: 40 documents of ~1k tokens each;
  - length ladder: 16 documents at a fixed per-document length, rungs 128 → 8,192 tokens per
    document (total input 2,048 → 131,072 tokens per request).
- **Accounting** — wall clock: `sum(usage.total_tokens) / wall` across the measured requests, on
  both engines. That denominator covers HTTP parsing, admission, queueing, tokenization, the
  forward, and serialization, which is why it is the only denominator used for a cross-engine
  ratio.
- **Cell shape** — `RNx` means N concurrent streams with the server's connection cap set to match.
  Per cell: one excluded warm-up, then measured reps per stream, three repeats, and the published
  cell is the median. The timer starts after the warm-up.
- **Quiet host** — a cell counts only if nothing else touched the GPU: verified before every cell
  by process list and by the device's GTT usage (`/sys/class/drm/card0/device/mem_info_gtt_used`).
- **Correctness gate first** — every throughput cell is ranked against its reference before its
  tok/s is recorded: `rank_order_identical` true and `top_k_agreement` 1.0 in every web-search
  cell, fast-path counter green (`cache_hits ≈ dispatches`) in every cell. The llama.cpp reference
  column was captured under the same battery and gates on its own quiet window and frozen.
- **Warmed plans** — every column runs on warmed hipBLASLt plans
  (`GUFO_HIPBLASLT_PLAN_CACHE`; shipped ladder `plans/gfx1151-quantized-ladder.bin`); cold-cache
  resolution measures a different engine.

## Served throughput — v0.6.0 vs llama.cpp `b13368`

Measured 2026-12-31 on the certification host, quiet device, one engine at a time, both engines
over identical corpus bytes. `wall_s` is the median request latency at the stated concurrency;
`input_tok_s` is the aggregate server throughput. Gains are `subject / reference − 1`.

| Suite | Documents | Streams | llama.cpp (tok/s) | **v0.6.0 (tok/s)** | Gain |
|---|---:|---:|---:|---:|---:|
| requests | 16 | 1 | 2,734.4 | **8,367.2** | +206.0% |
| requests | 16 | 2 | 2,746.5 | **8,410.4** | +206.2% |
| requests | 16 | 4 | 2,744.8 | **9,068.1** | +230.4% |
| requests | 16 | 6 | 2,739.6 | **9,562.6** | +249.1% |
| requests | 16 | 8 | 2,666.0 | **9,646.6** | +261.8% |
| requests | 40 | 1 | 2,769.5 | **9,406.6** | +239.6% |
| requests | 40 | 2 | 2,721.3 | **9,547.7** | +250.9% |
| requests | 40 | 4 | 2,666.1 | **9,879.0** | +270.5% |
| requests | 40 | 6 | 2,662.6 | **9,784.5** | +267.5% |
| requests | 40 | 8 | 2,659.2 | **9,760.2** | +267.0% |

llama.cpp is flat across the stream sweep because its slots queue instead of parallelizing; this
extension speeds up under load because whole documents ride one forward pass, the framing every
document shares is computed once per request, and attention reads only the keys each row needs.

## Input throughput by input length

16 documents at a fixed per-document length, concurrency 1. `input_tokens` is the request total;
the per-document rung is `input_tokens / 16`. The ladder runs to a nominal 8,192-token document,
which fits the 16,384-token framed ceiling with tokenizer expansion headroom.

| Tokens / document | llama.cpp (tok/s) | **v0.6.0 (tok/s)** | Gain |
|---:|---:|---:|---:|
| 128 | 2,988.9 | **5,153.5** | +72.4% |
| 256 | 2,883.5 | **4,286.0** | +48.6% |
| 512 | 2,745.4 | **3,778.5** | +37.6% |
| 1,024 | 2,645.4 | **3,491.5** | +32.0% |
| 2,048 | 2,407.2 | **3,216.1** | +33.6% |
| 4,096 | 1,954.7 | **2,697.1** | +38.0% |
| 8,192 | 1,353.5 | **1,921.8** | +42.0% |

## Cold start and device memory

| Measure | **v0.6.0** | llama.cpp `b13368` |
|---|---|---|
| Load-to-ready (`load_ready_s`) | **2.02 s** | 2.02 s |
| Peak device memory | **13,742,415,872 B (12.80 GiB)** | 10,393,796,608 B (9.68 GiB) |

Load-to-ready is the exec epoch of `gufo serve rerank` (and of `llama-server` for the rival) to
the first HTTP 200 on `/health`. Peak device memory is the measurement-window maximum of GTT
(`mem_info_gtt_used`); it returns to the idle baseline at teardown — no residency leak. The GGUF
reference maps weights demand-first from disk, so its lower steady-state footprint is a property
of the mmap'd format; this extension uploads BF16 weights to resident memory once at start-up and
never touches disk on the forward path.

## Accuracy — fp32 golden parity

The goldens (`rerank_corpus_fp32.json`, sha256 `4aa333ac…`) are Hugging Face `transformers` fp32
on CPU over pre-scrub corpus bytes `c220371c…`, one pair per forward. The served collection is this
extension's scores over exactly those bytes, compared by `tools/compare_ref.py` on the
certification host, 2026-12-31:

| Attribute | Result | Gate |
|---|---|---|
| Ranking order (Spearman ρ) | **1.0** | exactly 1.0 |
| Rank flips | **0** | 0 (0.15-gap rule) |
| Rank agreement | **100%** | 100% |
| Top-1 document | **equal** | must match |
| Mean score margin | **0.0077** | ≤ 0.030 |
| p99 score margin | **0.0235** | ≤ 0.100 |

**Verdict: PASS.** The order is identical to the fp32 reference and the scores differ only in the
second decimal place. Those differences come from the order of additions inside the GPU kernels,
which changes the last bits of a number but never the order a caller sees.

## Reproducing a cell

Build per [BUILD.md](BUILD.md), serve with the shipped plan ladder warmed, then drive the battery
with the in-tree harness (`tools/rerank_stream_bench.py`, env-only: `STREAMS`, `REPS`, `CELL`,
`REPEATS`, `OUT`). Each cell's rank axis is evaluated against the reference pinned beside the
corpus before its tok/s is recorded. The full run's machine-readable record validates against the
registry schema with the upstream validator:

```sh
tools/registry.py benchmarks docs/benchmarks.json qwen3_reranker_4b 0.6.0 --gufo-dir <gufo-checkout>
```
