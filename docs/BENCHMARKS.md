# Benchmarks

Two engines, one payload, one device. This document records how the numbers in
[README.md](../README.md) were produced, the numbers themselves, and the checks that had to pass
before any of them were quoted.

## Method

- **Device** — one AMD `gfx1151` GPU, Linux, ROCm 10.1. Both engines ran on the same machine, the
  same weights, and the same client; never at the same time.
- **Baseline** — llama.cpp `b13171` (`88405c1a`), built for `gfx1151` with ROCm, serving
  `llama-server --rerank` from a `bf16` GGUF converted from the official
  `Qwen/Qwen3-Reranker-4B` safetensors. One server served every cell — `--rerank -ngl 99 -c 8192
  -np 8 -b 2048 -ub 512` (`n_slots = 8`, `n_ctx_slot = 1024`, one model load, never restarted) — so
  the axis under test is client concurrency, not the slot count.
- **This extension** — the identity triple of the served binary: host **stock Gufo `v0.42.0`** at core
  `4c07096a` (`4c07096a292d2ae55860fab8996bac94c3f8f513`), extension `main` at `13021a3`, binary
  `/opt/gufo/releases/ship-stock42-4c07096a-ext-d41c593/bin/gufo` sha256 `20b7319d00ca…`. No fork commit sits
  on the served path. The binary self-reports
  `gufo version ship-stock42-4c07096a-ext-d41c593 (4c07096a…)`, Extension API `0.3.92`, and lists
  `qwen3_reranker_4b 0.1.0 (../../ship42/ext-13021a3)`. The `ext-d41c593` build stamp names the checkout the
  build was configured from; `git diff d41c593..13021a3 -- src/` is empty, so the served production code is
  byte-identical to `main` and only `docs/`, `tests/`, `bench/` and `plans/` differ. Stock core is verified at
  the file level: `hipblas_gemm.hip` and `prefill_chunk.cpp` match `git show v0.42.0:<file>` byte-for-byte, and
  the attention shape table is the stock single-row `kAcceleratedAttentionShapes`. The hipBLASLt plan database
  loads (`records=25 shapes=5`) and the dispatcher reports
  `event=attention route=wmma launches_fwd=36 layers=36`.
- **Payload** — `bench/rerank_corpus.json`, sha256
  `e2d50d47855f639ee75d033261c65c1e9eddaa51e19db4134ad4475326458ffb`: 16 documents, one query,
  `top_n` 10, byte-identical request body to both engines. llama.cpp reports 1,612
  `usage.total_tokens` for it; the extension's own per-request total is
  also 1,612 (6,448 tokens over the 4 reps at one stream, 51,584 over the 32 at eight), so both sides divide by the same token base, and each engine's tok/s is computed on its own reported total.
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

Measured on 2026-12-14, same quiet device, same corpus bytes, one engine at a time. `tok/s` is the
median over the repeats of a sweep; the raw-cell list below carries each sweep as measured.

| Cell | Streams | llama.cpp b13171 (bf16) tok/s | This extension tok/s | Ratio (gufo / llama.cpp) | Gates |
|---:|---:|---:|---:|---:|---|
| R1x | 1 | 1,102.5 | **2,177.4** | **1.97x** | PASS / PASS |
| R2x | 2 | 1,110.2 | **2,116.5** | **1.91x** | PASS / PASS |
| R4x | 4 | 1,098.8 | **1,845.1** | **1.68x** | PASS / PASS |
| R8x | 8 | 1,099.0 | **1,500.1** | **1.37x** | PASS / PASS |

Token accounting on both sides came from the server's own `usage.total_tokens`
(1,612 per request on this corpus), so the ratio compares time, not numerators.
Raw cells, both sweeps as measured — sweep 1 / sweep 2, then each sweep's repeat-to-repeat spread —
with the table carrying the median of the pair.

- llama.cpp `b13171` — R1x 1101.9 / 1103.1 (0.60 %, 0.36 %), R2x 1110.8 / 1109.7 (0.31 %, 1.34 %),
  R4x 1098.8 / 1098.8 (0.27 %, 0.10 %), R8x 1098.5 / 1099.4 (0.20 %, 0.07 %).
- This extension — R1x 2170.7 / 2184.1 (0.62 %), R2x 2125.6 / 2107.4 (0.86 %), R4x 1843.9 / 1846.2 (0.12 %),
  R8x 1499.7 / 1500.5 (0.05 %). The harness derives `run_id` from the answering binary's digest, so a forced
  repeat rewrites the same result file rather than writing a second record; sweep 1 was copied aside to
  `/opt/gufo/logs/20b7319d00ca-sweep1` before sweep 2 ran, and both sweeps are quoted from their own JSON.
- Against the previous band of record for this extension — measured on a host that carried fork commits, over the
  unscrubbed 1,641-token denominator — the same four cells normalized to 1,612 tokens land at 2,185.1 /
  2,111.3 / 1,791.9 / 1,501.3. The stock-core numbers above differ by −0.35 %, +0.25 %, +2.97 % and −0.08 %.
  Removing the fork commits from the served path cost nothing measurable; the apparent slowdown quoted before the
  scrub was the token denominator, not the engine.

Gates, per engine: llama.cpp's cells were gated on `rank_order_identical` and `top_k_agreement`
against its own capture, which proves the cell was deterministic and complete, not that it agrees
with the other engine. This extension's cells are gated the same way and then scored against the same
capture — that comparison is the parity block below.

## Score parity against the reference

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
| Corpus the goldens were built from | the 16-document corpus as it stood before the scrub, recovering it byte-for-byte with `git show '8ce5e39^:bench/rerank_corpus.json'` | `c220371ccb3ad99cda24f2eb74429b182a91fa0ce53e0f127b2cd3997afaf998` |
| Served score collection | this extension's `/v1/rerank` output over exactly those corpus bytes, which is what the two verdicts below grade | `53b2cc9305c5ef709fcdcca5f12757f2e2b76b9549aef67cda2277e97b67d83b` |

The llama.cpp capture used above (`24f4594c…`) is a fourth thing again — a bf16 `llama-server` capture
over the current corpus — and is not the FP32 reference. `97bedf3`, which appears in the served
collection's filename, is a commit **in this repository** naming the engine that was graded; it is not a
reference digest. The served collection is a determinism claim about the engine, not a reference either.

Both verdicts were re-derived on 2026-12-14 from a capture taken off the **served stock binary** —
`ship-stock42-4c07096a-ext-d41c593`, the same process that produced every throughput cell above — posted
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
means anything. A decision-zone corpus of at least 40 documents per query is still owed. The goldens were
built from the pre-scrub corpus, and the scrub rewrote exactly two documents — indices 4 and 12, margins
−12.03 and −11.23, both in the saturated tail. Band 7.0's decision zone is indices 1, 2, 9, 13, 14 and
15, which contains neither, so band 7.0 stands on text the scrub never touched; band 999 includes both
rewritten documents, so its mean and p99 describe pre-scrub bytes for those two. A goldens re-capture
against the current corpus `e2d50d47…` has not been run and is the honest next step.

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
one forward at a time — so admitting more streams buys headroom in the batch, not another device:
this extension measured 2,177.4 tok/s at one stream and 1,500.1 at eight — it gives back
31 % of its throughput while median latency rises from 0.59 s to 6.93 s. llama.cpp's slots are independent contexts, and a rerank request is one forward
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

**What is the noise floor here?** Worst repeat-to-repeat spread across the cells above is
1.34 % (llama.cpp R2x; every other cell was under 0.9 %), and a cell must span at least a second of wall clock to count, so run-to-run noise
stays well inside the gaps this table quotes. Differences below about 1.5 % between two
runs of the same cell on this box are not a result; treat them as the instrument. Anything measured on
a busy device — a second model resident, another tenant — is outside this table entirely: co-tenancy
is unmeasured at this revision, and [Support](SUPPORT.md) lists a quiescent device as part of the
supported configuration.

**How do I reproduce it?** Serve each engine on the same box, run the same client, and check the
gate before reading the number:

```sh
# This extension (a stock Gufo checkout + this repository as an extension directory)
# The bench stance raises --max-connections to match the stream count (1, else streams + 2).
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

- Editing a systemd drop-in without `systemctl daemon-reload` keeps the unit systemd already loaded,
  so a cell runs with the multiplier you meant and reports the one you did not get. After any edit:
  `daemon-reload`, restart, re-read and sha `/proc/<MainPID>/exe`.
- Load a co-resident model before the reranker. Starting the reranker first starves it and the other
  server exits on a device-memory refusal mid-window.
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
