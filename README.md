# Qwen3-Reranker-4B for Gufo

A reranker for [Gufo](https://github.com/gufo-org/gufo): you send one query and a set of
documents, and it returns every document with a relevance score from 0 to 1, most relevant first. It
runs the official Qwen3-Reranker-4B checkpoint with unmodified weights, scored exactly the way
the model was designed to score, in native BF16 on AMD Strix Halo (`gfx1151`), compiling into a stock Gufo
`v0.46.0` release with no fork and no host patches. It answers the standard `/v1/rerank` endpoint,
carries its own attention and glue kernels so the host is never asked for anything a stock release
does not export, and serializes forwards so concurrent requests queue safely instead of tripping
over each other. Every cell of the certification battery came back measured, fast-path green, and
correctly ranked.

- **8,367.2 tok/s at one stream, rising to 9,646.6 tok/s at eight.** It gets faster as it gets
  busier, where most engines just queue.
- **3.1x–3.7x faster than llama.cpp at every stream count.** llama.cpp `b13368` holds a flat
  2,659.2 tok/s to 2,769.5 tok/s on the same device, same bf16 weights, same payloads.
- **Verified against the fp32 gold standard.** Ranking is identical to the 32-bit CPU reference
  Spearman ρ 1.0, zero ranking flips, same top document.

## Highlights

- **BF16 native.** Official safetensors load directly; no requantization, no conversion step.
- **Safe concurrency.** Serialized forwards; 1–16 streams queue cleanly.
- **Long documents.** Up to 40 documents in one request, with a 16,384-token framed ceiling giving
  tokenizer expansion headroom over the native 8,192-token context.
- **Tunable serving.** `--max-length`, `--max-batch-tokens` and `--instruction` shape the server
  per deployment.
- **Rank-verified throughout.** Every published number was gated against a certified reference
  before it counted.
- **Stock-host build.** Compiles into a stock Gufo release with self-contained kernels; no host
  patches.
- **Single-pass scoring.** Every score is read from the model head in the same forward that
  scores the pack.
- **Cross-request coalescing.** Concurrent callers merge into one batch, each query keeping its
  own instruction.
- **Cross-document packing.** Many documents ride a single forward pass, each attending only to
  its own text.
- **Shared-prefix dedup, always on.** Repeated request framing is computed once per request, not
  once per document.
- **Tuned GEMM plan database.** Matrix plans are tuned once, ship in this repo, and load at
  start-up.
- **Answer-preserving truncation.** Over-long documents are trimmed without losing what is scored.
- **Matrix-core attention in-extension.** Packed-document attention runs on the extension's own
  WMMA kernels.
- **Pitched weight upload.** Weights load in an aligned memory layout so the matrix cores read at
  full stride.

## Performance

This release is about **3x faster than llama.cpp** at every stream count, and it gets faster with
more concurrent streams. Every number below is
measured end to end over HTTP on one quiet AMD Strix Halo (`gfx1151`) machine, same 16-document
corpus, same client, one engine at a time. A cell only counts if its ranking comes back exactly
right first. Full method, gates and digests: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Throughput

Web-search workload: 16 documents of ~128 tokens each, one query per request.

| Streams | llama.cpp `b13368` | **v0.6.0** | Gain |
|---:|---:|---:|---:|
| 1 | 2,734.4 tok/s | **8,367.2 tok/s** | +206.0% |
| 2 | 2,746.5 tok/s | **8,410.4 tok/s** | +206.2% |
| 4 | 2,744.8 tok/s | **9,068.1 tok/s** | +230.4% |
| 6 | 2,739.6 tok/s | **9,562.6 tok/s** | +249.1% |
| 8 | 2,666.0 tok/s | **9,646.6 tok/s** | +261.8% |

llama.cpp is reference build `b13368` (v1.2.0), measured over the same corpus bytes, so the rival
column is a same-payload comparison.

**The win:** v0.6.0 beats llama.cpp **3.1x–3.6x in every web-search cell** and **3.4x–3.7x in
every RAG cell** (40 documents of ~1k tokens each, 9,406.6 to 9,879.0 tok/s). llama.cpp stays flat
no matter how many streams you open, because its slots queue instead of parallelizing. This release
speeds up under load, from 8,367.2 tok/s at one stream to 9,646.6 tok/s at eight, because whole
documents ride one forward pass, the framing every document shares is computed once per request
instead of once per document, and attention reads only the keys each row actually needs. The lead
holds across document length too: at every measured length rung from 128 to 8,192 tokens per
document, v0.6.0 is ahead — +72.4% at 128 tok/doc and +42.0% at 8,192 tok/doc. All columns use
warmed GEMM plans; a cold plan cache measures a different engine and runs 8–10 % slower on this
hardware.

### Accuracy - fp32 Golden Parity

A reranker answers one question per document: *how relevant is this, on a scale of 0 to 1.* The
gold standard for that score is the same model run in exact 32-bit floating point (fp32) on a CPU
with Hugging Face `transformers`. That is the slowest, most precise way to run it. We score the same 16
documents with this release (bf16 on the GPU) and compare our scores to the fp32 reference, one by
one. Perfect means identical scores. The promise that actually matters is identical **ranking**,
and that is exact:

| Attribute | Our score | Acceptable range | What it means |
|---|---|---|---|
| Ranking order (Spearman ρ) | **1.0** | exactly 1.0 | Our ranked list and the fp32 ranked list are the same list, in the same order |
| Top-ranked document | same document | must match | The single most-relevant answer is identical |
| Ranking flips | **0** | 0 (0.15-gap rule) | No two documents separated by any real gap ever swap places |
| Mean score difference | **0.0077** | ≤ 0.030 | The typical score sits under one-hundredth off the fp32 score, on a scale of one |
| p99 score difference | **0.0235** | ≤ 0.100 | Even the closest 1 % of documents stay within two-and-a-half hundredths |

**Verdict: PASS. This is as close to fp32 as bf16 gets.** The order is perfect, the winner is identical,
and the scores differ only in the second decimal place. Those differences come from the order of
additions inside the GPU kernels, which changes the last bits of a number but never the order a
caller sees. Measured 2026-12-31 on the certification host against goldens built from corpus bytes
`c220371c…`; capture, gates and reproduction live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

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
- Three start-up knobs: `--max-length` (token cap per framed document, default 16384),
  `--max-batch-tokens` (row budget per forward, default and ceiling 16384), `--instruction`. None of
  them changes without a restart.

## Not supported

- Multimodal input: non-text parts return `kUnsupportedInput`.
- Any other checkpoint: the probe accepts Qwen3-Reranker-4B's shape only, including
  Qwen3-Reranker-0.6B and Qwen3-Embedding, which share its dense config fields.
- Windows, and any GPU other than `gfx1151`.
- Hot reconfiguration, and score post-processing.

Assumptions and open verification items are recorded in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## Requirements

- AMD `gfx1151` GPU, Linux, ROCm 10.1 with the HIP 7.16 runtime (`libamdhip64.so.7.16`). This is
  the supported configuration, recorded in [docs/SUPPORT.md](docs/SUPPORT.md).
- A Gufo host built from a **stock `v0.46.0` checkout with this extension included**.
  The manifest declares `api_version ">= 0.3.111, < 0.3.155"`. The three host launches are the
  only signatures the host must keep; the rest of the kernels are compiled into the extension.
- The weights, fetched separately (see [Model weights](#model-weights)).

## Build from source

Check out a stock Gufo release, then build Gufo with this repository as an extension directory:

```sh
git clone https://github.com/gufo-org/gufo && cd gufo && git checkout v0.46.0
cmake -G Ninja -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo
cmake --build build --target gufo -j
```

`./build/gufo extension list` and `./build/gufo diagnose --section extensions` confirm the extension
is compiled into `./build/gufo`. The extension is version `0.6.0`. A source build against a stock
checkout is the from-source route; releases are published through the Gufo extension registry
(`gufo-org/gufo-extension`).
The build needs a hipcc-capable ROCm toolchain, CMake and Ninja; allow roughly 30 minutes for the
cold full-host build (32 cores, `-j`). Serving requires checkpoint weights first:
`./build/gufo model install qwen3-reranker-4b`. A build directory configured under another generator
cannot be re-configured: use a fresh one, or drop `-G Ninja` and take CMake's default. A staged weights
directory must contain `1_LogitScore/config.json`; without it the probe rejects the checkpoint and the
rerank provider reports unavailable.

For the tuned throughput, point the server at the plan database that ships here:

```sh
export GUFO_HIPBLASLT_PLAN_CACHE=/absolute/path/to/qwen3-reranker-4b-gufo/plans/gfx1151-quantized-ladder.bin
```

Without it the server still serves, resolving each GEMM shape on first use. See
[`plans/README.md`](plans/README.md).

## Test

`BUILD_TESTING=ON` is required. A default Gufo build compiles the tests out.

```sh
cmake -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo -DBUILD_TESTING=ON
cmake --build build
ctest -L cpu --test-dir build                        # no GPU needed
python3 -m unittest discover -s tests/harness        # bench harness self-tests, run from this clone
```

The `hip` label covers the device flavors and needs the `gfx1151` GPU; `tokenizer`, `loader` and
`runner_score` skip with 77 when the checkpoint or the device is absent. The full guide covers host checkout,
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
follows: [`src/models/qwen3_reranker/`](https://github.com/gufo-org/gufo/tree/v0.46.0/src/models/qwen3_reranker)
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
