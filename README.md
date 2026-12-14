# Qwen3-Reranker-4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that serves **Qwen3-Reranker-4B** reranking on
AMD `gfx1151`. It registers a `rerank` provider, so `gufo serve rerank` answers `POST /v1/rerank` —
one query, N documents, one relevance score each — using the official checkpoint's own chat frame,
scored off the `yes`/`no` rows of the language-model head.

**Where it stands.** Builds and runs on a **stock Gufo `v0.42.0`** checkout — core `4c07096a`, no fork,
no patched host — and is measured on real hardware on that host: **2,177.4 tok/s** at one stream against
llama.cpp `b13171`'s 1,102.5 on the same device, the same bf16 weights and the same corpus (**1.97x**),
with **0** rank-order flips and scores matching llama.cpp's certified capture to a median absolute delta of
**3.97e-05**. Against the FP32 golden reference built on CPU with HF `transformers`, served scores land
inside the reference's bands in both bands measured — mean absolute margin delta **0.0083** in the
decision zone, **0** rank flips, Spearman **1.0**. Every rate is served by
`/opt/gufo/releases/ship-stock42-4c07096a-ext-d41c593/bin/gufo` (sha256 `20b7319d00ca…`), whose
production code is byte-identical to `main`. The host, extension and binary digests behind every number are
recorded with the method in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Everything below is what runs today.

## Highlights

- **Stock host, BF16 native** — compiles into a stock Gufo `v0.42.0` release, loads the official
  `Qwen/Qwen3-Reranker-4B` safetensors directly, and answers standard `/v1/rerank` shapes.
- **Ahead of llama.cpp in every cell** — 2,177.4 tok/s at one stream vs llama.cpp's 1,102.5 (1.97x),
  and still ahead at eight streams: 1,500.1 vs 1,099.0 (1.37x).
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

`gufo serve rerank` vs `llama-server --rerank`: one `gfx1151` device, the same 16-document corpus
(1,612 `usage.total_tokens` per request), the same client, one engine at a time on a quiet
box, rank order gated before any throughput number was recorded. Method,
gates, and reproduction: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Streams | llama.cpp b13171 (bf16) | This extension | Ratio |
|---:|---:|---:|---:|
| 1 | 1,102.5 | **2,177.4** | **1.97x** |
| 2 | 1,110.2 | **2,116.5** | **1.91x** |
| 4 | 1,098.8 | **1,845.1** | **1.68x** |
| 8 | 1,099.0 | **1,500.1** | **1.37x** |

Both engines are measured on one engine at a time; the ratio is quoted per cell rather than as one
number, because the two scale differently. llama.cpp holds roughly one rate at every slot count —
1,098.8–1,110.2 tok/s, while its median latency grows in step with the stream count, so its
slots queue rather than parallelize. This extension is fastest at one stream and gives throughput
back as concurrency rises (2,177.4 tok/s at one stream down to 1,500.1 at eight, so 31 % of peak is given
back across 1→8 streams), because admission
is concurrent but the forward is serialized: more in-flight requests buy queue headroom, not extra
device time. It stays ahead of
llama.cpp in every cell measured, from 1.97x at one stream to 1.37x at eight. Both
engines passed the rank gate in every cell.

### Where the speed comes from

- **BF16 forward straight from safetensors** — no requantization step, no conversion tax.
- **hipBLASLt tuned plan database** — GEMM plans tuned once, persisted, loaded at start-up; the
  database ships in [`plans/`](plans/README.md) and the served process confirms it at start-up:
  `event=hipblaslt plan_cache instance=rerank_ext status=loaded records=25 shapes=5`.
- **Shape-memo seeding** — one tuned algorithm reused across row counts on a persistent plan-cache
  hit.
- **Matrix-core (WMMA) attention owned by the extension** — the packed-document row-key windows live
  in the extension's own kernels, and the route a forward took is printed by the dispatcher
  (`event=attention route=…`). Print it with `GUFO_DISPATCH_TELEMETRY=1`; the shipped systemd unit
  leaves that at `0`, so the line does not appear unless you set it.
- **Cross-document packing** — several documents ride one forward, each row attending only to its own
  document's keys.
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
