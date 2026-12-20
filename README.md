# Qwen3-Reranker-4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that serves **Qwen3-Reranker-4B** reranking on
AMD `gfx1151`. It registers a `rerank` provider, so `gufo serve rerank` answers `POST /v1/rerank` —
one query, N documents, one relevance score each — using the official checkpoint's own chat frame,
scored off the `yes`/`no` rows of the language-model head.

**Where it stands.** Builds and runs on a **stock Gufo `v0.43.0`** checkout — core
[`b4ffa663`](https://github.com/gufo-org/gufo/commit/b4ffa663343bc76d565d554a91a4985e8fe005e7), no fork,
no patched host: eight of the eleven launches the reranker performs are compiled into the extension,
and the manifest bounds the host by `api_version` floor only. The `v0.4.0` column of the grid below is
measured on that host; each release re-runs the grid on the stock host of its own release. The grid of
record is **2,674.9 tok/s** at one stream and **2,842.4 at eight** against llama.cpp `b13171`'s flat
1,102.5 / 1,099.0 on the same device and the same bf16 weights (**2.43x** at one stream, **2.59x** at
eight), with **0** rank-order flips.

`v0.4.0` is the release that moves those five kernel launches out of the host and into this extension,
and it reads the way a relocation should: throughput holds at the certified `v0.3.x` rate in every cell
(−0.21 %, +0.42 %, +0.09 %, +0.04 % — all inside the certified grid's own widest cell spread of 1.56 %
at R1x, so no cell is a gain or a regression), and the served scores come back **byte-identical** to
the collection of record `53b2cc93…` — the digest `v0.2.0` and `v0.3.x` also served, so the numerics
are stable across three versions. Against the FP32 golden reference built on CPU with HF
`transformers`, graded on the
shipping binary over the goldens' own corpus bytes, both bands PASS: mean absolute margin delta
**0.0083** in the decision zone, **0.0115** over all 16 documents, **0** gap-rule flips, Spearman
**1.0**. The packed key sweep opens at the row-block window, which is what turns the concurrency curve
upward: **+49.2 %** at eight streams over the same bytes un-swept. Host, extension, binary and
served-score digests behind every number are recorded with the method in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). Everything below is what runs today.

## Highlights

- **Stock host, BF16 native** — compiles into a stock Gufo `v0.43.0` release, loads the official
  `Qwen/Qwen3-Reranker-4B` safetensors directly, and answers standard `/v1/rerank` shapes.
- **Ahead of llama.cpp in every cell** — 2,674.9 tok/s at one stream vs llama.cpp's 1,102.5 (2.43x),
  and pulling further ahead at eight streams: 2,842.4 vs 1,099.0 (2.59x).
- **Two parity gates, not one** — against llama.cpp's certified capture, median absolute score delta
  3.97e-05, worst 0.0061, 0 rank-order flips, `top_k_agreement` 1.0; against the **FP32 golden**
  reference built in fp32 on CPU, mean absolute margin delta **0.0083** in the decision zone and
  **0.0115** over all 16 documents, 0 flips and Spearman 1.0 at both bands.
- **1–16 concurrent streams, correct under concurrency** — the forward is serialized, so concurrent
  requests queue instead of corrupting each other: 486 of 486 requests clean and correctly ranked at
  connection caps 2–16.
- **Long documents in one request** — a 40-document / 42,519-token rerank serves in 15.03 s (2,829.8
  input tok/s, 2.66 documents per second) at the native 8,192-token ceiling, peak device memory 10.19
  GiB, and the process is ready to serve 3.00 s after exec with a cold page cache.
- **Self-contained kernels** — packed-document attention and five ported kernel launches
  (`RMSNorm`, `BatchedRMSNorm`, `BatchedResidualAdd`, `BatchedSwiGLUActivation`,
  `FloatToBfloat16`) are compiled into the extension, so the host is never asked for a symbol a
  stock release does not export. Only three launches — `LaunchGEMV`, `LaunchHipblasGEMMBF16`,
  `LaunchBatchedEmbeddingLookup` — come from the public headers (`prefill_quant_gemm.hpp`,
  `ops/token.hpp`), forwarded by `src/hip/portable/launch_thunks.hip`.

## Performance

`gufo serve rerank` vs `llama-server --rerank`: one `gfx1151` device, a 16-document corpus, the same
client, one engine at a time on a quiet box, rank order gated before any throughput number was
recorded. Each column names its own corpus and host in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — the
llama.cpp baseline and the `v0.1.0` column run on the post-scrub corpus `e2d50d47…`, while `v0.2.0`
through `v0.4.0` run on the certified pre-scrub bytes `c220371c…`. Method, gates, and reproduction:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Streams | llama.cpp b13171 (bf16) | v0.1.0 | v0.2.0 | v0.3.0 | v0.4.0 | v0.4.0 vs llama (cross-corpus) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,102.5 | 2,177.4 | 2,663.8 | 2,680.4 | **2,674.9** | **2.43x** |
| 2 | 1,110.2 | 2,116.5 | 2,679.6 | 2,692.7 | **2,704.1** | **2.44x** |
| 4 | 1,098.8 | 1,845.1 | 2,766.2 | 2,802.6 | **2,805.2** | **2.55x** |
| 8 | 1,099.0 | 1,500.1 | 2,805.1 | 2,841.3 | **2,842.4** | **2.59x** |

The `v0.4.0` column is the shipping build: stock `v0.43.0` core `b4ffa663`, corpus `c220371c…`, each
cell the median of 6 samples across two sweeps, warmed plans, rank gate PASS in every cell. The
`vs llama` column divides the two columns beside it and is labelled **cross-corpus**: llama.cpp is
frozen on corpus `e2d50d47…` (1,612 tokens per request) while this grid runs `c220371c…` (1,641), and
that 1.8 % larger token base tends to flatter the numerator, so read the ratio as indicative rather
than as a same-payload measurement.

llama.cpp holds one flat rate at every slot count — its slots queue rather than parallelize. This
extension does the opposite: it gets faster as streams rise, because documents pack into one forward and
the attention sweep now starts at each row's own window, so K/V traffic scales with the real work, not
with the pack. The v0.1.0 column falls across concurrency; the v0.2.0, v0.3.0 and v0.4.0 columns rise. The
v0.2.0 gain over v0.1.0 was measured 2026-12-14 on the same stock core, plan cache and client against the
un-swept build of identical bytes (baseline `c537cbf456eea071…`): +4.9 % at one stream up to
**+49.2 % at eight**. FP32 golden parity
certified on the shipping `v0.4.0` binary over the goldens' own corpus bytes — both bands PASS, 0
flips, Spearman 1.0, served scores byte-identical to `53b2cc93…`, which is what a faithful port looks
like.

All columns assume a **warmed hipBLASLt plan cache** (`plan_cache status=loaded`, plans replayed from the
shipped database). The same `v0.3.0` binary measured cold — `plan_cache status=not_found`, plans resolved
by heuristic — came in at 2,457.5 / 2,454.9 / 2,533.6 / 2,549.2, 8–10 % below the warmed grid; every
published column here uses warmed plans.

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
- Untrusted text is scored as text: the chat frame comes from this extension alone, so a
  control-token spelling inside `<Instruct>`, `<Query>` or `<Document>` encodes as ordinary
  subwords and cannot open or close a turn.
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
- A Gufo host built from a **stock `v0.43.0` (or newer) checkout with this extension included** —
  the manifest declares `api_version ">= 0.3.111"`, floor only. The three host launches are the
  only signatures the host must keep; the rest of the kernels are compiled into the extension.
- The weights, fetched separately (see [Model weights](#model-weights)).

## Build from source

Check out a stock Gufo release, then build Gufo with this repository as an extension directory:

```sh
git clone https://github.com/gufo-org/gufo && cd gufo && git checkout v0.43.0
cmake -G Ninja -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo
cmake --build build --target gufo -j
```

`./build/gufo extension list` and `./build/gufo diagnose --section extensions` confirm the extension
is compiled into `./build/gufo`. The extension is version `0.4.0`. A source build against a stock
checkout is the install route: there is no prebuilt artifact to download and no registry entry.
The build needs a hipcc-capable ROCm toolchain, CMake and Ninja; allow roughly 30 minutes for the
cold full-host build (32 cores, `-j`). Serving requires checkpoint weights first:
`./build/gufo model install qwen3-reranker-4b`. A build directory configured under another generator
cannot be re-configured: use a fresh one, or drop `-G Ninja` and take CMake's default. A staged weights
directory must contain `1_LogitScore/config.json` — without it the probe rejects the checkpoint and the
rerank provider reports unavailable.

For the tuned throughput, point the server at the plan database that ships here:

```sh
export GUFO_HIPBLASLT_PLAN_CACHE=/absolute/path/to/qwen3-reranker-4b-gufo/plans/gfx1151-quantized-ladder.bin
```

Without it the server still serves, resolving each GEMM shape on first use — see
[`plans/README.md`](plans/README.md).

## Test

`BUILD_TESTING=ON` is required — a default Gufo build compiles the tests out.

```sh
cmake -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo -DBUILD_TESTING=ON
cmake --build build
ctest -L cpu --test-dir build                        # no GPU needed
python3 -m unittest discover -s tests/harness        # bench harness self-tests, run from this clone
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

Gufo core ships a Qwen3-Reranker model directory, and its layout is the structure this extension
follows: [`src/models/qwen3_reranker/`](https://github.com/gufo-org/gufo/tree/v0.43.0/src/models/qwen3_reranker)
probes the checkpoint (`probe.cpp`), builds the model's own chat frame (`prompt.cpp`), and scores the
`yes`/`no` rows of the language-model head (`runner.cpp`, `engine.cpp`). Core serves
`qwen3-reranker-0.6b` from there; this extension applies the same shape to the 4B checkpoint and copies
no source from it. Copyright and permission notices, including the MIT prior-art notice, are in
[THIRD_PARTY.md](THIRD_PARTY.md#prior-art--no-source-copied).

## License and support

Extension source: MIT ([LICENSE](LICENSE)). Ports from Gufo carry its copyright and MIT permission
notice in [THIRD_PARTY.md#gufo](THIRD_PARTY.md#gufo).
Bench method and numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Supported configuration, known
limits, and how to file a report: [docs/SUPPORT.md](docs/SUPPORT.md).
