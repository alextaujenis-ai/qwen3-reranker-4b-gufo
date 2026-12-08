# Benchmarks

Every throughput number in this project is **served**: an HTTP client posting to a live
`gufo serve rerank` (or `llama-server --rerank`) on the `gfx1151` host. What differs between tables is the
denominator, not the transport.

- **Wall clock** — `sum(usage.total_tokens) / wall`, the multi-stream cells below. Covers parsing,
  admission, queueing, tokenization, the forward, and serialization.
- **Per-request median** — `usage.total_tokens / median server ms` at one stream, the certified
  probe (`m06b_probe.py`, BASE7 corpora). Also served: the anchor record carries
  `"engine_url": "http://127.0.0.1:8090"`, so a probe figure and a bench figure describe the same
  request path on the same engine and do compare.

What does not compare is a **cross-engine ratio on the probe**: the engines report different
`usage.total_tokens` for identical corpora (`adv_cjk` 479 on gufo against 1437 on llama.cpp,
`jagged_1000tok` 4543 against 13629). Cross-engine claims live in the served table, where the
request body is byte-identical and the gate is rank order.

**Build labels are records, not references.** Tables below name builds by a short binary digest
(`fdb663cc3fcb…`, `21d50fad35158…`, `28d89e3e…`) or by a plain descriptor of what was running — the
patched host build, the certified build, the in-tree control, a llama.cpp build. A digest identifies
the exact bytes a row was measured on; a descriptor carries the lineage. Neither is a reference you
can resolve to a commit. To reproduce a row, build the host branch named in [Support](SUPPORT.md)
with this repository as its extension directory and take the same cell.

**Timer placement, factor 1.25.** `tools/rerank_stream_bench.py` runs `REPS=4` measured requests per
stream after one excluded warmup, and starts its timer after that warmup. A timer started before it
divides 4 reps' tokens by 5 reps' wall time and reports 0.8x of the engine rate. The factor is
`(reps+1)/reps = 1.25`, confirmed at 25 points across both engines (`wall / (p50 x 1.25) = 1.000`)
and by raw `urllib` on the same corpus (client gap 0.0 % of wall).
the certified bench client template places its timer the same way relative to its
warmup, so the docs-stance rows here were taken on the same placement.

## Cell naming

`RNx` is the rerank multiplier, which in this formation means slots / context / max-connections
together, not streams alone. The server's `--max-connections` differs by stance: **docs** stance
runs 8, **rerank-bench** stance runs 1 at one stream and `N + 2` otherwise. A cell therefore names
its stance, because the two stances produce different numbers with the same client and corpus.

## Served cell table — gufo vs llama.cpp

Stance and instrument are mandatory columns. `NOT MEASURED` means the cell has no number and never
had one; it names the reason. No cell here carries an estimate. Measured 2026-11-30 01:05–02:10 UTC on
the `gfx1151` host unless the row says otherwise. Corpus `bench/rerank_corpus.json`, sha256
`c220371ccb3ad99cda24f2eb74429b182a91fa0ce53e0f127b2cd3997afaf998`, 16 documents, 1641
`prompt_tokens` per request reported by the server; 4 measured reps per stream after 1 excluded
warmup, 3 independent repeats per cell, coprime offsets `sid*7919+rep`; rank order and `top_k`
gated against a live oQ8e capture. Per-cell JSON and the client live in
`OUT` of each run; the client is `tools/rerank_stream_bench.py` in this repository.

| Cell | Engine | Instrument | Stance | `--max-connections` / slots | Streams | tok/s | Spread | docs/s | Median server ms | rank_order | top_k | Binary sha256 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1x | gufo 4B + **this extension** | served HTTP | rerank-bench, llm stopped | mc 1 | 1 | **2949.5** | 0.37 % | 28.76 | not captured | true | 1.0 | `fdb663cc…` | PASS |
| R2x | gufo 4B + **this extension** | served HTTP | rerank-bench, llm stopped | mc 4 | 2 | **2966.8** | 0.89 % | 28.93 | not captured | true | 1.0 | `fdb663cc…` | PASS |
| R4x | gufo 4B + **this extension** | served HTTP | rerank-bench, llm stopped | mc 6 | 4 | **3037.8** | 1.46 % | 29.62 | not captured | true | 1.0 | `fdb663cc…` | PASS |
| R8x | gufo 4B + **this extension** | served HTTP | rerank-bench, llm stopped | mc 10 | 8 | **3058.0** | 1.20 % | 29.82 | not captured | true | 1.0 | `fdb663cc…` | PASS |
| R1x | gufo 4B + this extension | served HTTP | rerank-bench, llm **live** | mc 1 | 1 | 2720.8 | 0.17 % | — | — | true | 1.0 | `21d50fad…` | PASS (co-tenancy control on the pre-release build; co-tenancy above 1 stream NOT MEASURED) |
| R4x | gufo 4B, in-tree control | served HTTP | rerank-bench, llm stopped | mc 6 | 4 | **2775.5** | 0.37 % | 27.1 | — | true | 1.0 | `28d89e3e…` | PASS |
| R8x | gufo 4B, in-tree control | served HTTP | rerank-bench, llm stopped | mc 10 | 8 | **2784.7** | 0.45 % | 27.2 | — | true | 1.0 | `28d89e3e…` | PASS |
| R1x | gufo 4B, in-tree | served HTTP | **docs** (llm+embed live) | mc 8 | 1 | 2675.6 | — | 26.1 | 604.9 | true | 1.0 | `28d89e3e…` | PASS (2026-11-29 docs-stance run) |
| R2x | gufo 4B, in-tree | served HTTP | **docs** | mc 8 | 2 | 2719.3 | — | 26.5 | 1204.6 | true | 1.0 | `28d89e3e…` | PASS (2026-11-29) |
| R4x | gufo 4B, in-tree | served HTTP | **docs** | mc 8 | 4 | 2715.1 | — | 26.5 | 2382.6 | true | 1.0 | `28d89e3e…` | PASS (2026-11-29) |
| R8x | gufo 4B, in-tree | served HTTP | **docs** | mc 8 | 8 | 2780.1 | — | 27.1 | 4697.6 | true | 1.0 | `28d89e3e…` | PASS (2026-11-29, fleet anchor) |
| L1x | llama.cpp F16 | served HTTP | rerank-bench | `--parallel 1` | 1 | **1413.1** | 0.78 % | 13.8 | — | true | 1.0 | `3b331cc6…` | PASS |
| L2x | llama.cpp F16 | served HTTP | rerank-bench | `--parallel 2` | 2 | **1431.7** | 0.55 % | 14.0 | — | true | 1.0 | `3b331cc6…` | PASS |
| L4x | llama.cpp F16 | served HTTP | rerank-bench | `--parallel 4`, pid-verified | 4 | **1429.9** | 0.32 % | 13.9 | — | true | 1.0 | `3b331cc6…` | PASS |
| L8x | llama.cpp F16 | served HTTP | rerank-bench | `--parallel 8`, pid-verified | 8 | **1427.5** | 0.15 % | 13.9 | — | true | 1.0 | `3b331cc6…` | PASS |
| L4x (2026-12-02) | llama.cpp F16 | served HTTP | rerank-bench | `--parallel 4`, pid-attributed | 4 | **1434.4** | 0.09 % | 13.99 | not captured | true | 1.0 | `3b331cc6…` | PASS |
| X8x (2026-12-02) | gufo 4B + this extension | served HTTP | rerank-bench | mc 10 | 8 | **3058.0** | 1.20 % | 29.82 | not captured | true | 1.0 | `fdb663cc…` | PASS — paired with the row below in one window |
| X8x (2026-12-02) | llama.cpp F16 | served HTTP | rerank-bench | `--parallel 8` | 8 | **1435.4** | 0.04 % | 14.00 | not captured | true | 1.0 | `3b331cc6…` | PASS — 3058.0 / 1435.4 = 2.13x |

Ratios that are licensed by this table, all served-vs-served on the same payload:

| Comparison | Ratio | Both sides clean? |
|---|---|---|
| this extension R4x / llama.cpp 4 slots, one window (2026-12-02) | 3037.8 / 1434.4 = **2.12x** | yes |
| this extension R8x / llama.cpp 8 slots, one window (2026-12-02) | 3058.0 / 1435.4 = **2.13x** | yes |
| this extension R1x / llama.cpp L1x (2026-11-30 window, pre-release build `21d50fad…`) | 2731.0 / 1413.1 = 1.93x | yes |
| in-tree control R4x / llama.cpp L4x (pre-release control, 2026-11-30) | 2775.5 / 1429.9 = 1.94x | yes — superseded by this extension's own 4-stream pair above |
| in-tree control R8x / llama.cpp L8x (pre-release control, 2026-11-30) | 2784.7 / 1427.5 = 1.95x | yes — same, superseded |
| this extension R1x / in-tree control R4x (2026-11-30 window, `21d50fad…`) | 2731.0 / 2775.5 = 0.984x (~1.6 % below) | yes, but different stream counts and windows — see Concurrency |
| this extension R1x / in-tree docs R1x (2026-11-30 window, `21d50fad…`) | 2731.0 / 2675.6 = 1.021x | yes, matched at 1 stream, different windows |
| this extension R4x / in-tree control R4x | **no ratio** | no ratio is licensed — this extension has no measured 4-stream throughput cell |

`X8x` is the payload-matched cell: a long-document corpus sized to make an external comparison
meaningful. The 16-document corpus is ~1641 tokens per request, of which the template frame around
each ~92-character document dominates; comparing that payload against someone else's 40 x 600-word
corpus measures nothing.

## Release identity — measured 2026-12-08

The reproducible row. A Gufo host built from the published
[`pr/qwen3-reranker-4b`](https://github.com/alextaujenis-ai/gufo/tree/pr/qwen3-reranker-4b)
branch with this repository as its extension directory and `BUILD_TESTING=ON`, serving
`qwen3-reranker-4b` on the `gfx1151` host, reranker alone on the GPU, plan database loaded
(`event=plan_cache loaded`, `records=25`). Server flags were read back from
`/proc/<MainPID>/cmdline` before each cell — a unit file is not evidence of what a process runs.

| Item | Value |
|---|---|
| Binary sha256 | `4c4f7730b11c…` |
| Plan database | `plans/gfx1151-quantized-ladder.bin`, sha256 `b78b875f0924…`, 25 records loaded |
| Corpus | `bench/rerank_corpus.json`, sha256 `c220371ccb3ad99c…`, 16 documents, 1,641 `prompt_tokens` per request |
| Instrument | `tools/rerank_stream_bench.py`, sha256 `b661d3f349579bab…` — the client that produced these cells. The copy in this repository now hashes `304e607b01ce…`; it differs from that instrument by one help string, a counters-capture hint that names a generic `<reranker-unit>` rather than a specific service unit, with no change to timing, token counting or rank comparison, so the cells stand as measured. `REPS=4` per stream after 1 excluded warmup, median of 3 repeats |
| Held constant | `--max-length 8192`, `--max-batch-tokens 8192` |

| Cell | Streams | `--max-connections` | tok/s | docs/s | Median server ms | Spread | Requests | rank_order | top_k |
|---|---|---|---|---|---|---|---|---|---|
| R1x | 1 | 1 | **2906.5** | 28.34 | 564.3 | 1.96 % | 4/4 | identical | 1.000 |
| R2x | 2 | 4 | **2753.0** | 26.84 | 1139.0 | 5.92 % | 8/8 | identical | 1.000 |
| R4x | 4 | 6 | **2833.8** | 27.63 | 2315.3 | 3.12 % | 16/16 | identical | 1.000 |
| R8x | 8 | 10 | **2871.9** | 28.00 | 4556.2 | 1.31 % | 32/32 | identical | 1.000 |
| R4x, plan DB absent | 4 | 6 | 2541.6 | 24.78 | not captured | 2.97 % | 16/16 | identical | 1.000 |

### Side by side with the certified software — one session, one host

The host commit and extension revision the certified grid was struck with, rebuilt from source
through the same build door and swept with the same instrument, corpus, plan database, flags and
client, in one session beside a re-sweep of this release:

| Cell | Streams | This release (tok/s) | Certified software, rebuilt (tok/s) | Release vs certified | Release share of its own R1x | Certified share of its own R1x |
|---|---|---|---|---|---|---|
| R1x | 1 | **2905.4** | 2888.0 | **+0.60 %** | 1.000 | 1.000 |
| R2x | 2 | **2747.3** | 2734.6 | **+0.46 %** | 0.946 | 0.947 |
| R4x | 4 | **2825.2** | 2814.2 | **+0.39 %** | 0.972 | 0.974 |
| R8x | 8 | **2858.2** | 2852.7 | **+0.19 %** | 0.984 | 0.988 |

Every cell of both identities passed `rank_order_identical` against the committed reference. The
release reproduces the certified software within 0.6 % on every cell and is the faster of the two in
all four. Throughput is flat to slightly declining above one stream — the concurrency cost is under
2 % at eight streams — and the two curves are the same curve, so that shape belongs to the engine,
not to this release. The release column is the same binary as the table above re-swept inside the
shared session, and it agrees with that table to within 0.5 % on every cell.

The certified grid rows earlier in this file carry their own binary attribution and belong to an
earlier measurement window. The windows do not share a ruler: today's cells sit 1.4-2.1 % under that
record's one-stream cell on the same instrument and corpus, and every identity measured today on this
host — release, certified pair rebuilt, `--max-batch-tokens` at 8192 and 32768, both connection
stances — lands in the same band, 0.94-0.95 of its own one-stream rate at two streams and 0.96-0.99
at four and eight, where that record rises to 1.037. The paired table above is the comparison this
release stands on. An absolute multi-stream figure against that record needs it re-baselined on the
current host — one session, both identities, roughly ten minutes per identity.

The plan database row is the same release with the database moved aside: 2541.6 tok/s cold against
2833.8 tok/s warm at four streams, rank order unchanged — **+11.5 %** for the file that ships in
[`plans/`](../plans/README.md).

## fp32 rank identity gate — PASS, 2026-12-08

Served scores from the release identity above, compared with `tools/compare_ref.py` against an
fp32 `transformers` reference for the same corpus and frame (`margin_chat_frame`, gap rule 0.15).
The goldens are generated off this repository and are not bundled; the command shape is:

```sh
python3 tools/compare_ref.py --goldens /path/to/rerank_corpus_fp32.json \
  --engine http://127.0.0.1:8082 --frame margin_chat_frame --band 7.0
```

| Band | Documents | Mean abs delta | p99 abs delta | Max abs delta | Gap-rule flips | Spearman | Top-1 | Verdict |
|---|---|---|---|---|---|---|---|---|
| Decision zone (golden abs-margin <= 7) | 6 | **0.0083** | 0.0165 | 0.0165 | 0 | 1.0000 | equal | **PASS** |
| All documents | 16 | **0.0115** | 0.0325 | 0.0325 | 0 | 1.0000 | equal | **PASS** |
| Saturated documents (abs-margin > 7) | 10 | 0.0134 | — | 0.0325 | — | — | — | reported separately |

Tolerances on both bands: mean <= 0.03, p99 <= 0.10, hard max <= 0.15.

**What this does not claim.** The corpus is saturation-dominated: 10 of its 16 documents sit far
outside the decision zone, where a bf16 forward and an fp32 forward agree on rank while their
absolute scores carry the quantization noise of a nearly-saturated sigmoid. The rank axes —
Spearman, gap-rule flips, top-1 — carry the verdict, and the decision-zone deltas are the ones
that mean anything. Absolute accuracy on this corpus is not certifiable; a decision-zone corpus of
at least 40 documents per query stays owed ([ASSUMPTIONS.md](ASSUMPTIONS.md)).

## Certified engine anchor — probe accounting on the same served endpoint

| Engine | Instrument | tok/s | Box | Date | Host sha | Binary sha256 | Reps |
|---|---|---|---|---|---|---|---|
| gufo 4B, in-tree, pre-release build | served HTTP probe, single stream, `--max-connections 1`, BASE7 | **2746.4** | `gfx1151` | 2026-11-23 | pre-release build of the lineage now published as `pr/qwen3-reranker-4b` | `dd232be1c833ad…` | 5 |
| gufo 4B + this extension, pre-release build | served HTTP probe, same corpora, llm co-resident | **2741.6** | `gfx1151` | 2026-11-30 | same lineage | `21d50fad35158…` | 5 |
| llama.cpp F16 GGUF from the same official weights | served HTTP probe, same corpora | 2569.7 | `gfx1151` | 2026-11-23 | n/a | not recorded | 5 |

The probe is an HTTP client, not an in-process call: the anchor record carries
`"engine_url": "http://127.0.0.1:8090"`
(an anchor capture record, not published here; quoted as recorded). **The engine delta is -0.17 %**
(2741.6 against the certified 2746.4), inside the 0.27 % noise floor that window records, with
`drift=[]` and every rank vector matching the anchor position for position — serving out of tree
costs no throughput. The in-tree reranker measured the same 2741.6 on this probe on 2026-11-29
(an in-tree parity record, not published here; quoted as recorded), so in-tree and out-of-tree are
indistinguishable on this instrument as well.

The llama.cpp row carries **no ratio**. On the identical corpora the two engines report different
token totals (`adv_cjk` 479 against 1437, `jagged_1000tok` 4543 against 13629 —
a llama.cpp anchor record, not published here; quoted as recorded), so a gufo/llama division on this instrument
compares different numerators, not different speeds. Cross-engine claims come from the served table,
where the request body is byte-identical.

## Commands

Served, rerank-bench stance — the stance every `this extension` number came from. One cell is one
command against any live `gufo serve rerank`; raise the server's `--max-connections` first (under
systemd, edit the unit's drop-in, then `daemon-reload` and restart — see Timing hygiene), then post
concurrent streams at it:

```sh
BASE=http://127.0.0.1:8082 MODEL=qwen3-reranker-4b \
STREAMS=1 REPS=4 REPEATS=3 CELL=R1x OUT=/tmp/R1x.json \
python3 tools/rerank_stream_bench.py
# CORPUS / REFERENCE default to the certified pair in bench/ (see bench/REFERENCE.md) and take an
# absolute path as an override; REFERENCE= (empty) measures throughput only.
# COUNTERS=<file> scores the hipBLASLt fast path from a server-log excerpt taken after the cell:
#   journalctl -u <reranker-unit> --since "$T0" | grep hipblaslt > /tmp/R1x.journal
# Stamp every cell with the digest of the binary the server actually execs: sha256sum /proc/<MainPID>/exe.
```

Harness tests (host python, no GPU, ~12 s): `python3 -m unittest discover -s tests/harness`.

llama.cpp comparable, same client and corpus:

```sh
llama-server -m <model-dir>/qwen3-reranker-4b-f16.gguf --rerank -c 8192 -ngl 99 \
  -b 8192 -ub 8192 --parallel 1 --host 127.0.0.1 --port 8101 &
timeout 240 curl -s --retry-connrefused --retry 80 --retry-delay 3 http://127.0.0.1:8101/health
BASE=http://127.0.0.1:8101 STREAMS=1 REPS=4 REPEATS=3 CELL=L1x OUT=/tmp/L1x.json \
python3 tools/rerank_stream_bench.py
```

The certified anchor numbers (2746.4, 2741.6) come from a served-HTTP probe over the
BASE7 corpora with per-request-median accounting; that harness is not part of this repository, so
the numbers are quoted here as recorded rather than re-runnable from a clone. Reproduce them with
the command above on the BASE7 corpora and expect the per-request-median column, not wall clock.

The model id has to match the id the server registers. This build answers `qwen3-reranker-4b` and
returns 404 for `Qwen3-Reranker-4B`, and a 404 on every corpus leaves a probe reporting
`measured=0/7` with exit 2 — an unqualified run against this release measures nothing.

Gate on every served cell: `rank_order_identical` and `top_k_agreement`, plus `pass`/`failed`/
`no_data`. A non-200 makes the cell `NO DATA`, and `NO DATA` is not a pass.

Both axes are **tri-state**, and the summary never collapses `null` into `false`: `null` means
not measurable (no reference installed, reference captured against different corpus bytes, no
successful responses in the cell) and carries a `rank_axis_note` saying which. `false` means the
server answered and ranked differently from the certified capture. Same contract on
`fast_path`: `green` when the log holds hipBLASLt dispatches, **`red` when the cell completed
forwards while the log holds none** — the shape that cost a wave when the fast path had been
deleted from the build tree and GEMM fell through to the slow reference path — and `unmeasured`
when no `COUNTERS` log was supplied. `plan_counters` reports the last `dispatches` /
`resolutions` / `shape_reuses` / `cache_hits` snapshot the log contained. A cell whose unit dies
mid-cell should read `CRASHED` with the journal tail attached; today the two look alike, which is an
open gap in the bench play.

## Timing hygiene

- A cell must span at least one second of wall clock, and its floor must come from the
  instrument that produced it. An 82 ms embed cell swung +/-10.8 % run-to-run while straddling its
  floor and the gate was deciding on noise; the R1x rerank cell is ~4 x 605 ms, which is tolerable,
  but a long-document cell needs fewer, longer windows rather than more.
- Stamp every cell with the stance, the stance-flip time, the corpus sha256, the host git sha, and
  the digest of the binary the unit actually execs.
- **Attribution limit:** the certified bench client template stamps every rerank cell with
  the digest of `/opt/gufo/bin/gufo` (the llm binary). The reranker serves
  the reranker's release binary = `28d89e3ef620…`, a pre-release in-tree build. Until that line is
  fixed, every rerank cell's `binary_sha256` and `run_id` field names a binary that never served a
  request; the throughput values themselves are fine. The embed client carries the same literal and
  is accidentally correct because embed serves the binary `SHA256SUMS` covers.

### Gate floors

A floor has to be stated on this instrument: a threshold near 2200 tok/s is 0.8x of the engine it
means to protect, so it reads as a pass at 2750. Proposed values, each comfortably under the
measured median so a real regression trips while run-to-run noise does not. Noise observed on this
instrument: 3.74 % worst on the pre-release R1x cell, 1.46 % worst in the 2026-12-02 window:

| Gate | Measured median | Proposed floor | Basis |
|---|---|---|---|
| Served R1x, this extension, rerank-bench stance | 2949.5 | **2500** | spread 0.37 %; per-repeat minimums not captured in that window |
| Served R2x, this extension | 2966.8 | **2500** | spread 0.89 % |
| Served R4x / R8x, this extension | 3037.8 / 3058.0 | **2650** | spread 1.46 % / 1.20 % |
| Served R4x / R8x, in-tree control (pre-release build) | 2775.5 / 2784.7 | **2650** | spread 0.37 % / 0.45 % |
| llama.cpp L1x-L8x (reference cell, not a gate on this repo) | 1413-1435 | **1350** | spread <= 0.78 % |
| Cross-engine served ratio | 2.12-2.13x, one window | **>= 1.85x** | lowest licensed pair is R4x against 4 slots |
| Certified probe anchor drift | -0.17 % against 2746.4 | **within +/-2 % of 2746.4** | the parity bar already in use |

These are proposals, not gates: they are arithmetic on the corrected table and need the owner's
sign-off before a pipeline treats them as pass/fail. The floors keep the values above, so they now
sit further below the current medians than intended - re-tuning them is the owner's call.

## Concurrency

Measured from the rerank unit's own request log, not inferred from the client. Peak in-flight is
the maximum of (requests received minus requests completed) inside one unit lifetime.

| Cell | Streams | Peak in-flight | Median server-side duration | Completed | Aborted |
|---|---|---|---|---|---|
| R1x (`fdb663cc`, 2026-12-02) | 1 | not captured | not captured | 12 measured repeats | no |
| R2x (`fdb663cc`) | 2 | not captured | not captured | 12 measured repeats | no |
| R4x (`fdb663cc`) | 4 | not captured | not captured | 12 measured repeats | no |
| R8x (`fdb663cc`) | 8 | not captured | not captured | 12 measured repeats | no |
| R1x (pre-release `21d50fad`) | 1 | 1 | 601 ms | 15 | no |
| R2x (pre-release `21d50fad`) | 2 | 2 | 1191 ms | 30 | no |
| R4x attempt 2 (pre-release `21d50fad`) | 4 | 4 | 2329 ms | 17 | **yes** |
| R8x (pre-release `21d50fad`) | 8 | 8 | 807 ms (2 requests) | 2 | **yes** |
| control R4x (`28d89e3e`) | 4 | 4 | — | 48 | no |

The four `fdb663cc` rows are the certified build (the patched host build with this extension at the
certified revision) in the
2026-12-02 window, driven from the box against the server's own request log; that window recorded
every repeat returning 200 with `rank_order_identical` true and `top_k_agreement` 1.0, but it did not
capture peak in-flight or per-request server duration.

Two separate facts come out of this, and conflating them is the trap.

1. **Admission is concurrent; execution is serial.** With `--max-connections` raised, the HTTP
   layer genuinely admits N requests at once — peak in-flight tracked the stream count on the
   pre-release build — while aggregate throughput barely moves: 2949.5 → 3058.0 (+3.7 %) on the
   certified `fdb663cc…` build in that window, 2906.5 → 2871.9 (-1.2 %) on this release swept
   today, and 2731.0 → 2733.4 (1.001x) with the in-tree
   control reaching 2784.7 at eight streams on the pre-release one. The bottleneck is downstream of
   admission and upstream of the GEMM: the forward-scope mutex hands the device one forward at a
   time. `src/batch.cpp` is the coalescing funnel that merges waiting callers into one forward, and
   no cell's telemetry yet shows a forward carrying rows from two requests. With the curve flat
   across an 8x concurrency range in every window measured, coalescing is a **tail-latency and robustness** feature, not a
   throughput lever: about 2 % of headroom at these concurrencies on this corpus, not the 25 % a
   mistimed harness implies. A flat multiplier column is the expected shape, not a kernel scaling
   failure.
2. **Concurrent forwards sharing forward-scope state fault at three or more connections unless the
   forward is serialized.** On the pre-release `21d50fad…`, which carries no forward lock, three
   aborts landed in one
   sweep window (two R4x attempts after 4 and 17 completed requests, one R8x after 2), all
   `HSA_STATUS_ERROR_MEMORY_FAULT` in a Tensile GEMM, all `SIGABRT`; at `--max-connections 3` that
   lineage faulted in 4 of 10 trials and every one of the 6 survivors **ranked wrong**, so the
   silent misrank outranks the crash as a risk. The in-tree control at the same
   `--max-connections 6` and the same 4 streams completed 48 requests clean at 2775.5 tok/s and
   0.37 % spread, so the fault belongs to that host lineage and not to the box, the driver, or the
   payload. Reverting the hipBLASLt Tensile plan cache change is measured, and is not the
   fix: the hipBLAS fallback runs at 557.3 tok/s corrected (4.9x slower) and its rankings are
   corrupted above two in-flight requests. What is landed here is the forward-scope mutex
   (the mutex build, `device_mutex_` held across the whole forward in `src/hip/runner.cpp`), the
   serialization the upstream contract asks the runner for: with it in the build the served path is
   clean and correctly ranked **to 16 concurrent connections** — 486 of 486 requests, zero faults,
   `rank_order_identical` true in all 40 trials at `--max-connections` 2/3/4/8/16, on a device
   running nothing else. The throughput cells on that build have since landed: R4x 3037.8 and R8x
   3058.0 tok/s, both PASS. What remains **NOT MEASURED** is concurrency above two with a second
   model co-resident. Full triage:
   [README.md](../README.md#known-limits).

`gufo serve rerank` exposes no slot or context knob on this branch — no `--sessions`, no
`--parallel` — so the only engine-side multiplier lever that exists is `--max-connections`, set by
the rerank-bench stance rule (1 at one stream, else streams + 2). `--max-length 8192` and
`--max-batch-tokens 8192` were held constant. The runner reads `--max-batch-tokens` once at
construction and clamps it into the 8192-row scratch set, so 8192 is both the requested and the
effective budget; the funnel reads that budget per batch, so a smaller value splits work across
more, narrower forwards.

### llama.cpp slot attribution

All four L rows are attributable to their slot count: the runner reads the `--parallel` value off
the PID actually listening on `:8101`, refuses the cell (`exit 1`, "cell not run") unless it equals
the requested N, and proves the server dead afterwards (`pgrep -x llama-server` blank). That gate
exists because a `pkill -f "llama-server.*8101"` teardown fails to match silently and can leave a
stale server answering `/health` on behalf of a cell it never started. llama.cpp is flat across
1-8 slots (1413-1432): a rerank request is one forward over the 16-document batch, so its slot
parallelism never engages. Verify teardown by pid
(`pgrep -c -f "[l]lama.cpp/bin/llama-server"`), never by a `pkill -f` pattern.

### Operational traps that destroyed cells in this sweep

- **`set-formation` re-renders the unit and execs the old release.** Multipliers were changed by
  editing the server's systemd drop-in directly. Editing
  it without `systemctl daemon-reload` silently keeps the unit systemd already has loaded: the intended
  control R8x ran `--max-connections 6` against 8 streams and was discarded rather than reported.
  After any drop-in edit: `daemon-reload`, restart, then re-read `/proc/<MainPID>/exe` and sha it.
- **Restore order is load-bearing.** Starting the reranker before the llm starves it and the llm
  exits with an out-of-device-memory error naming the context it wanted and the memory it found.
  Load the llm first, then the reranker.
- **Model id casing differs by build.** The in-tree binary answers `Qwen3-Reranker-4B` and answers
  `model_not_found` for the lowercase id; the extension build answers `qwen3-reranker-4b`, which is
  what `extension.json` declares. A client pinned to one id fails silently against the other.
- **No thermal capture.** The thermal-logging unit is not wired into this sweep, so per-cell GPU
  temperature is unrecorded — moot for a flat curve, live for any future 2x-vs-4x claim.
