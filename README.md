# Qwen3-Reranker-4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that serves **Qwen3-Reranker-4B**
reranking on AMD `gfx1151`. It registers a `rerank` provider, so `gufo serve rerank`
answers `POST /v1/rerank` — one query, N documents, one relevance score each — using the
official checkpoint's own chat frame, scored off the `yes`/`no` rows of the language-model
head. Built and measured on real hardware; not part of the Gufo release.

## Highlights

- **BF16 native, Hugging Face compatible** — loads the official `Qwen/Qwen3-Reranker-4B`
  safetensors directly; standard `/v1/rerank` request and response shapes.
- **2,906.5 tok/s at one stream, 2,871.9 at eight, measured at this release** — and in a
  same-session A/B against the certified software rebuilt on the same host, this release tracks it
  within 0.6 % on every cell and runs faster in all four.
- **Ranks verified against an fp32 reference** — Spearman ρ = 1.0000, zero gap-rule flips,
  identical top-1 on the certified 16-document corpus; mean absolute logit-margin deviation
  **0.0083** in the decision zone against a tolerance of 0.03.
- **Tuned plan database ships** — `plans/` loads at start-up for **+11.5 %** served throughput at
  four streams over the same build with the database moved aside.
- **About 2x llama.cpp on matched served cells** — 2.12x at four streams, 2.13x at eight, each
  pair measured in one window on the same payload.
- **Scores match llama.cpp closely, not just the ranking** — median absolute score delta
  0.0006; every document within 0.004 except one ambiguous middle doc (0.037); Spearman
  ρ = 1.0 over the top 10.
- **1–16 concurrent streams**, clean and correctly ranked — every measured cell order-identical
  to the committed reference capture with `top_k_agreement` 1.0; 486 of 486 requests across 40
  trials at connection caps 2–16.
- **Builds against a patched Gufo host** — the requirement is enforced by the linker, not by
  a version number.

## Performance

Every number here is served: an HTTP client posting to a live `gufo serve rerank` on one
`gfx1151` host, identical 16-document corpus (1,641 prompt tokens/request), `REPS=4` per stream
after one excluded warmup, median of 3 repeats, rank order gated before any throughput number is
quoted. Method, provenance and the per-cell contract: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**At this release** — a Gufo host built from the published [`pr/qwen3-reranker-4b`](https://github.com/alextaujenis-ai/gufo/tree/pr/qwen3-reranker-4b)
branch with this repository compiled in, tuned plan database loaded, reranker alone on the GPU,
measured 2026-12-08:

| Streams | tok/s | docs/s | Median server ms | Spread | rank_order | top_k |
|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | **2,906.5** | 28.34 | 564.3 | 1.96 % | identical | 1.000 |
| 2 | 2,753.0 | 26.84 | 1139.0 | 5.92 % | identical | 1.000 |
| 4 | 2,833.8 | 27.63 | 2315.3 | 3.12 % | identical | 1.000 |
| 8 | 2,871.9 | 28.00 | 4556.2 | 1.31 % | identical | 1.000 |

Throughput is flat to slightly declining above one stream — the concurrency cost is under 2 % at
eight streams — and that shape is the engine's, not this release's. The certified software, rebuilt
from source through the same build door and swept side by side in one session on the same host, sits
0.19-0.60 % *below* this release in every cell and gives 0.947 / 0.974 / 0.988 of its own
one-stream rate at two / four / eight streams against this release's 0.946 / 0.972 / 0.984. Paired
cells, provenance and the earlier-window grid labelled as such:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#side-by-side-with-the-certified-software--one-session-one-host).

**vs llama.cpp** — measured 2026-12-02, one window per pair, against `llama-server --rerank`
running an F16 GGUF built from the same official weights, same client, same corpus:

| Streams | llama.cpp (tok/s) | This extension (tok/s) | Ratio |
|---:|---:|---:|---:|
| 4 | 1,434.4 | **3,037.8** | **2.12x** |
| 8 | 1,435.4 | **3,058.0** | **2.13x** |

Both sides of each pair were captured in the same window, so each ratio stands on its own; the
absolute figures are that window's and are not the ruler for the release table above.

llama.cpp is flat across its slot counts (1,413–1,435 tok/s, spread under 0.8 %) — its slot
parallelism never engages on rerank payloads — so the ratio tracks this engine, not the
baseline. Both engines passed the rank-order gate in every cell.

**Score agreement, measured directly** — one identical request to each engine (same query,
same 16 documents):

| Document band | llama.cpp | This extension | Max \|Δ\| |
|---|---:|---:|---:|
| Relevant | 0.9984–0.9996 | 0.9991–0.9997 | **0.0006** |
| Ambiguous | 0.6555 | 0.6926 | 0.037 |
| Marginal | 0.0025–0.0111 | 0.0009–0.0084 | **0.0027** |
| Noise floor | 0.000003–0.000836 | 0.000016–0.000238 | 0.0006 |

## Accuracy

A score is `sigmoid(yes − no)` read off the language-model head at each document's answer
position, in bf16, with no post-processing. Two independent axes are measured on the certified
16-document corpus (`bench/rerank_corpus.json`, sha256 `c220371ccb3ad99c…`).

**Against an fp32 `transformers` reference — PASS, 2026-12-08.** `tools/compare_ref.py`, frame
`margin_chat_frame`, gap rule 0.15, served scores from the release identity above:

| Measure | Decision zone (6 of 16 docs) | All 16 documents | Tolerance |
|---|---:|---:|---|
| Spearman ρ | **1.0000** | **1.0000** | exact rank order |
| Gap-rule flips | **0** | **0** | 0 |
| Top-1 document | equal | equal | equal |
| Mean absolute logit-margin delta | **0.0083** | **0.0115** | <= 0.03 |
| p99 absolute delta | 0.0165 | 0.0325 | <= 0.10 |
| Max absolute delta | 0.0165 | 0.0325 | <= 0.15 |

Ten of the 16 documents are saturated: their fp32 logit margins sit far outside the decision
zone, where a bf16 and an fp32 forward agree on rank while their absolute scores carry the noise of
a nearly flat sigmoid. Those are reported separately (mean 0.0134, max 0.0325), the rank axes
carry the verdict, and no absolute-accuracy claim is made on this corpus — a decision-zone corpus
of at least 40 documents per query stays owed ([docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md)).

The llama.cpp comparison, engine against engine on one identical request, is in
[Performance](#performance).

### The tactics, in the order they landed:

- **BF16 forward straight from safetensors** — no requantization step, no conversion tax.
- **hipBLASLt tuned plan database** — GEMM plans tuned once, persisted, loaded at start-up:
  **+11.5 %** at four streams, measured with this release. The database ships in
  [`plans/`](plans/README.md).
- **Shape-memo seeding** — one tuned algorithm reused across row counts on a persistent plan
  cache hit: **+9.1 %** at batch 2560, measured.
- **Cross-document packing** — several documents ride one forward; row-key attention windows
  in the patched host keep each row attending only to its own document's keys.
- **Cross-request coalescing** — a funnel merges callers waiting on the device into one
  budgeted batch, each row keeping its own query and instruction.
- **Forward-scope serialization** — a mutex across the whole forward is what makes 1–16
  concurrent streams safe *and* correct.
- **Single-forward LogitScore read** — the score is `sigmoid(yes − no)` at each document's
  answer position; no second pass, no extra head.
- **Answer-preserving truncation** — documents are right-trimmed under `--max-length` so the
  answer position always survives.

### Performance timeline

Raw served figures at each milestone, all on one `gfx1151` host. Each row is the raw value recorded
in its own window, so rows do not subtract from one another; the release's own cells and the
same-session paired comparison are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#release-identity--measured-2026-12-08).

| Date | Technique | Raw tok/s | Host | Source |
|---|---|---|---|---|
| 2026-11-23 | First llama.cpp comparison — in-tree 4B, per-request-median probe | 2,746.4 vs llama.cpp F16 2,569.7 | `gfx1151` | docs/BENCHMARKS.md, Certified engine anchor |
| 2026-11-30 | hipBLASLt fast path restored to the build tree | 560.2 → 2,712.2 | `gfx1151` | docs/BENCHMARKS.md, Commands |
| 2026-11-30 | Pinned hipBLASLt plan database, same binary and flags | 2,731.1 → 2,959.8 (+8.4 %) | `gfx1151` | plans/README.md |
| 2026-12-01 | Covering plan database across the full shape ladder | 3,099.6 | `gfx1151` | plans/README.md |
| 2026-12-02 | Certified grid, forward-serialized, 1 / 4 / 8 streams | 2,949.5 / 3,037.8 / 3,058.0 | `gfx1151` | docs/BENCHMARKS.md, Served cell table |
| 2026-12-08 | Release identity on the published host branch, fp32 gate green, paired A/B against the certified software rebuilt on the same host | 2,906.5 single-stream; within 0.6 % of the certified software in every cell | `gfx1151` | docs/BENCHMARKS.md, Release identity |

## Supported

- Text reranking: one query, N documents, scores ordered most-relevant first.
- `gufo serve rerank`, `POST /v1/rerank` (and the host's rerank aliases).
- A per-request instruction in the model's `<Instruct>` slot; a sensible default if omitted.
- 1–16 concurrent in-flight requests (see [docs/SUPPORT.md](docs/SUPPORT.md)).
- Two knobs, read at start-up: `--max-length` (token cap per framed document, default 8192)
  and `--max-batch-tokens` (row budget per forward, ceiling 8192).

## Not supported

- Multimodal input — non-text parts return `kUnsupportedInput`.
- Any other checkpoint — the probe accepts Qwen3-Reranker-4B's shape only.
- Score post-processing, hot reconfiguration, and stock Gufo releases (see Requirements).

Assumptions and open verification items are recorded in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## Requirements

- AMD `gfx1151` GPU, Linux, ROCm 10.1 — the supported configuration, recorded in
  [docs/SUPPORT.md](docs/SUPPORT.md).
- A Gufo host built from source **with this extension included**. Stock releases lack the
  packed-attention entry points this extension calls, and fail at link time — the safe
  direction. The patched host branch is published at the link below.
- The weights, fetched separately (see [Model weights](#model-weights)).

## Patched Gufo host

This extension compiles into a Gufo built from the maintainer's patched branch:

- Host branch: [`pr/qwen3-reranker-4b`](https://github.com/alextaujenis-ai/gufo/tree/pr/qwen3-reranker-4b), the
  maintainer's fork of upstream Gufo carrying the packed-attention host changes this extension
  calls, branched from upstream `main`.

Check out that branch, then build Gufo with this repository as an extension directory. Run the
configure from the directory holding both checkouts, and give the extension directory as an absolute
path:

```sh
cmake -S gufo -B gufo/build -DGUFO_EXTENSION_DIRS="$PWD/qwen3-reranker-4b-gufo"
cmake --build gufo/build --target gufo
```

`gufo extension list` and `gufo diagnose --section extensions` confirm it is compiled in.

## Install

Once this repository is public, the standard route works:

```sh
gufo extension install https://github.com/alextaujenis-ai/qwen3-reranker-4b-gufo@<commit>
```

The extension installs into the host binary you already run — against a patched host, that is
all you need. For the tuned throughput the point the server at the plan database that ships here:

```sh
export GUFO_HIPBLASLT_PLAN_CACHE=/absolute/path/to/qwen3-reranker-4b-gufo/plans/gfx1151-quantized-ladder.bin
```

Without it the server still serves, resolving each GEMM shape on first use — see
[`plans/README.md`](plans/README.md).

## Registry

This project is going through the Gufo extension registry process. Once the extension is
listed and the host-side patches it depends on are accepted upstream, install is one line
from stock tooling:

```sh
gufo extension install qwen3_reranker_4b
```

Until then, build from source against the patched host branch above.

## Build and test

Configure from the directory holding both checkouts — the Gufo checkout of the host branch above and
this repository beside it. `BUILD_TESTING=ON` is required: a default Gufo build compiles the tests
out, and `ctest` then reports success over nothing.

```sh
cmake -S gufo -B gufo/build -DGUFO_EXTENSION_DIRS="$PWD/qwen3-reranker-4b-gufo" -DBUILD_TESTING=ON
cmake --build gufo/build
ctest -L cpu --test-dir gufo/build                   # 9 flavors, no GPU needed
python3 -m unittest discover -s tests/harness        # bench harness self-tests, stdlib only
```

The `hip` label covers the device flavors and needs the `gfx1151` GPU. `tokenizer`, `loader` and
`runner_score` additionally need a checkpoint on disk: export `GUFO_QWEN3_RERANKER_DIR` at the
`Qwen/Qwen3-Reranker-4B` checkout and they run against it, and with that variable unset they skip with
return code 77. A smaller pass count on a machine that holds no checkpoint is therefore the expected
result, not a regression. Full guide — host checkout, weights, running, bench cells, and what each build
failure means: [BUILD.md](BUILD.md).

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

## License and support

Extension source: MIT ([LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md)).
Bench method: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Support and supported revisions:
[docs/SUPPORT.md](docs/SUPPORT.md).
