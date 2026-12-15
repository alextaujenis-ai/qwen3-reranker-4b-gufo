# Qwen3-Reranker-4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that serves **Qwen3-Reranker-4B** reranking on
AMD `gfx1151`. It registers a `rerank` provider, so `gufo serve rerank` answers `POST /v1/rerank` —
one query, N documents, one relevance score each — using the official checkpoint's own chat frame,
scored off the `yes`/`no` rows of the language-model head.

**Where it stands.** Builds and runs on a **stock Gufo `v0.42.0`** checkout — core `4c07096a`, no fork,
no patched host — and is measured on real hardware on that host. The grid of record is **2,663.8 tok/s**
at one stream and **2,805.1 at eight** against llama.cpp `b13171`'s flat 1,102.5 / 1,099.0 on the same
device and the same bf16 weights (**2.42x** at one stream, **2.55x** at eight), with **0** rank-order
flips. Against the FP32 golden reference built on CPU with HF `transformers`, served scores land inside
the reference's bands in both bands measured — mean absolute margin delta **0.0083** in the decision
zone, **0** rank flips, Spearman **1.0**, served scores `53b2cc93…`. The packed key sweep opens at the
row-block window, which is what turns the concurrency curve upward: **+49.2 %** at eight streams over the
same bytes un-swept. Host, extension, binary and served-score digests behind every number are recorded
with the method in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Everything below is what runs today.

## Highlights

- **Stock host, BF16 native** — compiles into a stock Gufo `v0.42.0` release, loads the official
  `Qwen/Qwen3-Reranker-4B` safetensors directly, and answers standard `/v1/rerank` shapes.
- **Ahead of llama.cpp in every cell** — 2,663.8 tok/s at one stream vs llama.cpp's 1,102.5 (2.42x),
  and pulling further ahead at eight streams: 2,805.1 vs 1,099.0 (2.55x).
- **Two parity gates, not one** — against llama.cpp's certified capture, median absolute score delta
  3.97e-05, worst 0.0061, 0 rank-order flips, `top_k_agreement` 1.0; against the **FP32 golden**
  reference built in fp32 on CPU, mean absolute margin delta **0.0083** in the decision zone and
  **0.0115** over all 16 documents, 0 flips and Spearman 1.0 at both bands.
- **1–16 concurrent streams, correct under concurrency** — the forward is serialized, so concurrent
  requests queue instead of corrupting each other: 486 of 486 requests clean and correctly ranked at
  connection caps 2–16.
- **Self-contained attention** — packed-document attention is compiled into the extension, so the
  host is never asked for a symbol a stock release does not export; what it must match is the eight
  launch signatures in `src/hip/portable/ops.hpp`.

## Performance

`gufo serve rerank` vs `llama-server --rerank`: one `gfx1151` device, the same 16-document
corpus, the same client, one engine at a time on a quiet box, rank order gated before any
throughput number was recorded. Method, gates, and reproduction:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Streams | llama.cpp b13171 (bf16) | v0.1.0 | v0.2.0 | v0.2.0 vs llama |
|---:|---:|---:|---:|---:|
| 1 | 1,102.5 | 2,177.4 | **2,663.8** | **2.42x** |
| 2 | 1,110.2 | 2,116.5 | **2,679.6** | **2.41x** |
| 4 | 1,098.8 | 1,845.1 | **2,766.2** | **2.52x** |
| 8 | 1,099.0 | 1,500.1 | **2,805.1** | **2.55x** |

llama.cpp holds one flat rate at every slot count — its slots queue rather than parallelize. This
extension does the opposite: it gets faster as streams rise, because documents pack into one forward and
the attention sweep now starts at each row's own window, so K/V traffic scales with the real work, not
with the pack. The v0.1.0 column falls across concurrency; the v0.2.0 column rises — same stock core,
same plan cache, same client, measured 2026-12-14 against the un-swept build of identical bytes
(baseline `c537cbf456eea071…`): +4.9 % at one stream up to **+49.2 % at eight**. FP32 golden parity
certified on this binary — both bands PASS, 0 flips, Spearman 1.0, served scores `53b2cc93…`.

### Where the speed comes from

- **BF16 forward straight from safetensors** — no requantization step, no conversion tax.
- **hipBLASLt tuned plan database** — GEMM plans tuned once, persisted, loaded at start-up; the
  database ships in [`plans/`](plans/README.md) and the served process confirms it at start-up:
  `event=hipblaslt plan_cache instance=rerank_ext status=loaded records=25 shapes=5`.
- **Shape-memo seeding** — one tuned algorithm reused across row counts on a persistent plan-cache
  hit.
- **Matrix-core (WMMA) attention owned by the extension** — the packed-document row-key windows live
  in the extension's own kernels, and the route a forward took is printed by the dispatcher
  (`event=attention route=…`, with that forward's `rows=` on the same line). Print it with
  `GUFO_DISPATCH_TELEMETRY=1`; the shipped systemd unit leaves that at `0`, so the line does not
  appear unless you set it.
- **Cross-document packing, swept from the row-block window** — several documents ride one forward,
  each row attending only to its own document's keys. `row_key_begin` is non-decreasing down a packed
  block, so the key loop opens at the first row's window rounded down to a whole 16-key tile. Every
  tile behind that floor is masked off for every row of the block and contributes nothing to the
  running max, the running sum or the accumulators, so skipping it is numerically identical; rounding
  down keeps the tile that straddles the window. The mask stays the authority on every tile the sweep
  runs (`src/hip/kernels/attention_wmma.hip`).
- **Cross-request coalescing** — a funnel merges callers waiting on the device into one budgeted
  batch, each row keeping its own query and instruction. It buys tail latency and robustness at these
  concurrencies, not a throughput multiple.
- **Forward-scope serialization** — a mutex across the whole forward is what makes 1–16 concurrent
  streams safe *and* correct.
- **Single-forward LogitScore read** — the score is `sigmoid(yes − no)` at each document's answer
  position; no second pass, no extra head.
- **Answer-preserving truncation** — documents are right-trimmed under `--max-length` so the answer
  position always survives.

## Supported

- Text reranking: one query, N documents, scores ordered most-relevant first.
- `gufo serve rerank`, `POST /v1/rerank` (and the host's rerank aliases).
- A per-request instruction in the model's `<Instruct>` slot; `--instruction` supplies the default a
  request gets when it carries none.
- 1–16 concurrent in-flight requests per process, with the forward serialized (see
  [docs/SUPPORT.md](docs/SUPPORT.md)).
- Three start-up knobs: `--max-length` (token cap per framed document, default 8192),
  `--max-batch-tokens` (row budget per forward, default and ceiling 8192), `--instruction`. None of
  them changes without a restart.

## Not supported

- Multimodal input — non-text parts return `kUnsupportedInput`.
- Any other checkpoint — the probe accepts Qwen3-Reranker-4B's shape only, including
  Qwen3-Reranker-0.6B and Qwen3-Embedding, which share its dense config fields.
- Windows, and any GPU other than `gfx1151`.
- Hot reconfiguration, and score post-processing.

Assumptions and open verification items are recorded in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## Requirements

- AMD `gfx1151` GPU, Linux, ROCm 10.1 with the HIP 7.16 runtime (`libamdhip64.so.7.16`) — the
  supported configuration, recorded in [docs/SUPPORT.md](docs/SUPPORT.md).
- A Gufo host built from a **stock `v0.42.0` checkout with this extension included**. Older releases
  fail at link: the eight launches this extension calls on core code are declared in
  `src/hip/portable/ops.hpp`, and a mangled `Launch*` name covers every parameter.
- The weights, fetched separately (see [Model weights](#model-weights)).

## Build from source

Check out a stock Gufo release, then build Gufo with this repository as an extension directory:

```sh
git clone https://github.com/gufo-org/gufo && cd gufo && git checkout v0.42.0
cmake -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo
cmake --build build --target gufo
```

`gufo extension list` and `gufo diagnose --section extensions` confirm it is compiled in. The extension is
released at `v0.1.0`. A source build against a stock checkout is the install route: there is no prebuilt
artifact to download and no registry entry.

For the tuned throughput, point the server at the plan database that ships here:

```sh
export GUFO_HIPBLASLT_PLAN_CACHE=/absolute/path/to/qwen3-reranker-4b-gufo/plans/gfx1151-quantized-ladder.bin
```

Without it the server still serves, resolving each GEMM shape on first use — see
[`plans/README.md`](plans/README.md).

## Test

`BUILD_TESTING=ON` is required — a default Gufo build compiles the tests out.

```sh
cmake -B build -DGUFO_EXTENSION_DIRS=$PWD -DBUILD_TESTING=ON
cmake --build build
ctest -L cpu --test-dir build                        # no GPU needed
python3 -m unittest discover -s tests/harness        # bench harness self-tests, stdlib only
```

The `hip` label covers the device flavors and needs the `gfx1151` GPU; `tokenizer`, `loader` and
`runner_score` skip with 77 when the checkpoint or the device is absent. Full guide — host checkout,
weights, running, bench cells, and what each build failure means: [BUILD.md](BUILD.md).

## Model weights

Not in this repository, never redistributed here.

```sh
gufo model install qwen3-reranker-4b
```

| | |
|---|---|
| Hugging Face | `Qwen/Qwen3-Reranker-4B` |
| License | Apache-2.0 |
| Size | ~8.1 GB across 2 safetensors shards plus config and tokenizer |

`models.lock.json` pins every file's size and sha256; the install verifies them.

## Acknowledgements

The [Qwen3-Reranker-0.6B gufo engine](https://github.com/headbouyJB/qwen3-reranker-gufo) by
headbouyJB, since retired into gufo core via
[gufo-org/gufo#1548](https://github.com/gufo-org/gufo/pull/1548), established the structure this
extension follows: probe the checkpoint, build the model's own chat frame, score the `yes`/`no` rows
of the language-model head. This port applies that method to the 4B checkpoint and copies no source
from it.

## License and support

Extension source: MIT ([LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md)).
Bench method and numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Supported configuration, known
limits, and how to file a report: [docs/SUPPORT.md](docs/SUPPORT.md).
