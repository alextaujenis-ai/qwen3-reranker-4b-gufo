# Support

## What is supported

One configuration, end to end, and it is narrow on purpose:

| Axis | Supported | Evidence |
|---|---|---|
| Host | A stock Gufo checkout at release `v0.43.0` or any release whose Extension API is at or above the declared floor `0.3.111`, with this extension via `GUFO_EXTENSION_DIRS` — no fork: eight of the eleven launches (the packed-document attention trio and five ported kernel launches) are compiled into the extension | the split is checkable on any build with the link proof in [Build](../BUILD.md) §1 — three host launches undefined, eleven extension definitions; `/v1/rerank` rank order PASSes on the corpus in `bench/` against the served binary — stock Gufo `v0.43.0` core `b4ffa663`, and earlier `v0.42.0` core `4c07096a` binary sha256 `20b7319d00ca…` — with method, cells and the file-level stock-core verification in [Benchmarks](BENCHMARKS.md) |
| GPU | AMD `gfx1151` | same runs |
| Software | ROCm 10.1 / HIP 7.16 (`libamdhip64.so.7.16`), Linux | same runs |
| Command | `gufo serve rerank`, `POST /v1/rerank` | `/ready` 200, `/v1/rerank` rank order PASS |
| Model | Qwen3-Reranker-4B bf16 safetensors at the revision pinned in `models.lock.json` | `/opt/models/gufo/qwen3-reranker-4b`, probe accepted |
| Input | Text query plus text documents | 16-document corpus: the in-tree `bench/rerank_corpus.json` is 1,612 `usage.total_tokens` per request, the certified pre-scrub bytes the throughput grid runs on are 1,641 |
| **Concurrency** | **1-16 in-flight requests per process, with the forward serialized** | 486 of 486 requests clean and rank order correct at `--max-connections` 2/3/4/8/16 across 40 trials, quiescent device |

Anything outside that table is unsupported in the honest sense: nobody has run it, so there is no
claim to defend. A stock Gufo release is the host this extension targets: eight of the eleven
launches the reranker performs are defined inside the extension (`src/hip/kernels`, namespace
`gufo::qwen3_reranker::hip`) — the packed-document attention trio and five kernel launches ported
verbatim from the host's files at `v0.43.0` — so the host is never asked for a symbol it does not
export. What the host must still match is the three launches forwarded from its public headers by
`src/hip/portable/launch_thunks.hip` — `LaunchGEMV`, `LaunchHipblasGEMMBF16`,
`LaunchBatchedEmbeddingLookup` — a mangled `Launch*` name covers every parameter, so a host that
changes one fails at link or at module load, loudly. The `api_version` `">= 0.3.111"` in
`extension.json` is a floor only: it refuses older hosts, while those three signatures sit on
paths Gufo's own SURFACE record marks NO_PROMISE, so the floor gives them no protection — see
[ASSUMPTIONS.md](ASSUMPTIONS.md) A1 and A2.

Build labels below (`21d50fad…`, `20683f7`, `88f32d90`) name development builds and host commits
that are not in this repository's history. They record which artifact a measurement was taken on;
the reproducible requirement is the host revision and the extension directory, not the label.

## Known limits, stated plainly

- **A document that spells a control token scores on its own text, and its token count moves with
  it.** A delimiter spelled inside `<Query>` or `<Document>` encodes as ordinary subwords, not as the
  control id its characters resemble, so both its score and `usage.total_tokens` differ from an engine
  that maps the spelling to the id. The substitution is not free in length either: the spelling costs
  several subword ids where one control id would have stood, so a document sitting near the 8,192-token
  ceiling can be trimmed, or refused when truncation is off, where the same bytes would otherwise have
  scored. The corpus in `bench/` contains no such spelling, which is why
  `53b2cc93…` and 1,612 tokens per request hold; reproduce against a corpus of your own with that
  difference in mind.
- **Attention has two routes, and the measured build takes the matrix-core one.** The extension owns
  both a WMMA (matrix-core) path and a scalar fallback, and
  `src/hip/kernels/attention_policy.hpp` lists the geometries an accelerated kernel is instantiated
  for: `{32, 8, 128}` — the Qwen3-Reranker-4B prefill shape — alongside core's tiled 24/4/256 triple.
  The dispatcher prints the route one forward took when telemetry is enabled with
  `GUFO_DISPATCH_TELEMETRY=1`; the shipped systemd unit defaults it to `0`, so the line does not appear
  until you set it. On the served binary the cells in
  [Benchmarks](BENCHMARKS.md) record `event=attention route=wmma launches_fwd=36 layers=36`: one
  accelerated launch per layer, checkable on the line itself. A geometry outside the table falls back
  to scalar attention and the line says so with `reason=launcher_refused`, so the log — not a
  guess from a throughput figure — tells you which route served. See
  [ASSUMPTIONS.md](ASSUMPTIONS.md) A18.
- **Concurrent forwards that share forward-scope state fault at three or more connections unless the
  forward is serialized.** On the pre-release build without serialization (`21d50fad…`) the threshold is
  **three** concurrent reranks, not four: at `--max-connections 3`, 4 of 10 trials aborted and
  **every one of the 6 survivors returned a wrong ranking**; at 4 streams, 7 of 10 aborted. The
  silent misrank is the dangerous half — the process stays up and answers 200s at roughly its
  normal rate. The mechanism is shared forward-scope state: concurrent forwards hand one device
  scratch and one process-global hipBLASLt GEMM to several request threads, so a per-call host
  allocation aborts while in-flight kernels are reading recycled scratch. Verbatim journal:

  ```
  Warning: Queue error - HSA_STATUS_ERROR_MEMORY_FAULT
  *** GPU HANG ANALYSIS - VGPU(0x5e3fb32dd100) Queue(0x77cbe69d4000)
  faulting addr: 0x75b92fa1f000, kernel: Cijk_Alik_Bljk_BSS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x32_MI16x16x1_..._ISA1151_...
  rocblaslt error: Could not initialize Tensile host: unordered_map::at
  rocBLAS error: Could not initialize Tensile host: No devices found
  gufo-rerank.service: Main process exited, code=killed, status=6/ABRT
  ```

  **With forward-scope serialization in the build, the served path is clean and correctly ranked to
  16 concurrent connections:** `20683f7` holds `device_mutex_` across the whole forward in
  `src/hip/runner.cpp`, and on that code 486 of 486 requests served with zero faults and
  `rank_order_identical` true in all 40 trials at `--max-connections` 2/3/4/8/16, with the throughput
  cells at 1/2/4/8 streams (2,674.9/2,704.1/2,805.2/2,842.4 tok/s on the `v0.4.0` grid, recorded in
  [Benchmarks](BENCHMARKS.md)) pass the same rank gate. That clean result
  is measured on a **quiescent device** — the co-resident llm was stopped for the run — so
  concurrency above two with a second model on the same GPU is untested, not proven safe.

  A gufo-side process-wide mutex around `hipblasLtMatmul` stops the abort
  (20/20 green) yet still misranks at three or more connections: it is crash insurance, not a
  correctness fix — only the forward-scope lock is. The thread-safe Tensile plan cache is not available
  upstream; reverting `88f32d90` to the hipBLAS fallback is measured and is not the fix —
  557.3 tok/s (4.9x slower) with corrupted rankings above two in-flight requests. If you hit a
  fault at three or more, capture `journalctl -u gufo-rerank --since -10m` and the
  `--max-connections` in force, and check whether the build carries `device_mutex_`.
- **Cross-request coalescing is implemented and visible at the pack level.** The funnel in
  `src/batch.cpp` merges waiting callers into one forward, and `src/adapter.cpp:207` routes every
  request through it. Served throughput and rank order are clean at 1, 2, 4 and 8 streams, and on the
  `v0.4.0` grid throughput climbs across that range — 2,674.9 tok/s at one stream to 2,842.4 at eight on
  identical bytes, grid in [Benchmarks](BENCHMARKS.md). The dispatcher's pack sizes show it on the line:
  forwards at `rows=4992` and `rows=6656`, exact multiples of the `rows=1664` pack a single request
  produces. The route line carries a row count rather than a request id, so per-caller attribution comes
  from the funnel's contract in `src/batch.hpp`.
- **Cancellation is checked per pack, not mid-forward.** The funnel consults the token at entry and
  before each batch that would carry the caller's rows (`src/batch.cpp:254`), so a disconnect during
  a forward is observed after that forward's device work. `tests/adapter_test.cpp:290` asserts the
  between-pack case; assertions there are non-fatal and counted, with the total returned from `main`
  (`tests/adapter_test.cpp:34-42`, `:389-392`), so one failure cannot hide the next. That suite links
  the HIP tier and has not been run at this HEAD.
- **No hot reconfiguration.** `--instruction`, `--max-length` and `--max-batch-tokens` are each read
  once while the provider constructs the runner (`src/provider.cpp:41`, `:56`,
  `src/hip/runner.cpp:791`); changing one means restarting the unit. A request that carries its own
  `instruction` is still honoured per request — `src/adapter.cpp:154` resolves the request value over
  the configured default.
- **Text only.** Image, audio and video parts return `RerankStatus::kUnsupportedInput` naming the part
  kind.
- **4B only.** Qwen3-Reranker-0.6B and Qwen3-Embedding are rejected by the probe, the latter despite
  sharing the dense config fields.
- **Windows unverified**, and the `gfx1151` kernels are the only device target.
- **No published artifact.** The only build route that works is a source build of a stock Gufo
  `v0.43.0` checkout with this repository named in `GUFO_EXTENSION_DIRS`; `gufo extension install`
  from a Git URL or the registry requires a public push that is not authorized.

## Filing a report

Open an issue with all of the following; a report missing the first three cannot be triaged, because
the same number can come from a different stance or a different binary.

1. `gufo --version` and the host git sha of the Gufo checkout that built the binary (`git -C <gufo> rev-parse HEAD`).
2. sha256 of the binary that actually answered — `sha256sum /proc/$(pgrep -f 'serve rerank')/exe`, not of whatever `SHA256SUMS` describes.
3. The exact command line and stance of the server, including `--max-connections`.
4. The request body (or corpus name plus its sha256) and the response body.
5. Whether the scores or only the timings are wrong, and the number of requests that were in flight
   when it went wrong — concurrent forwards sharing forward-scope state fault at three or more
   connections unless the forward is serialized, so "it died under load" needs that number
   before it can be triaged. Scores that differ between documents in one packed request, on a host
   built without row-key windows, means the row keys were dropped somewhere — that is a real bug, and
   A2 explains why it must never be "fixed" by passing `nullptr`.
6. ROCm and HIP versions (`rocminfo | head -20`), kernel, and whether other GPU services were resident.

Security issues go to the maintainer privately rather than into a public issue.

## Maintainer and release posture

Maintained by the operator of the `gfx1151` fleet that runs this extension, as the sole user of record.

Version `0.4.0` is what `extension.json` declares for this tree. There is no registry entry and no
prebuilt artifact: a source build against a stock Gufo `v0.43.0` checkout is the install route.

The manifest declares the host range as `api_version: ">= 0.3.111"` — a floor, with no ceiling.
The floor is the Extension API of the host this release is certified against: stock Gufo `v0.43.0`,
core `b4ffa663`. The range carries no ceiling because the extension owns eight of the eleven
launches it performs (attention trio plus five kernel ports), and the three it still takes from
the host are bound through the public headers, so a host that changes one fails loudly at link or at module
load rather than silently mis-scoring. Older hosts are refused: below API revision `0.3.111` the
extension may call a host that predates a signature it was verified against.

Supported host revisions, stated as a list rather than a promise:

| Host revision | Status |
|---|---|
| stock `v0.43.0` | **the certified host** — core `b4ffa663`, Extension API `0.3.111`; the served rank-order gate and the `v0.4.0` throughput grid both run on it (binary `/opt/gufo/build/v0.43.0/gufo`, sha256 `8c5204d6a8e52394…`, extension measured at `2346688`), and the extension owns eight of its eleven launches, so nothing here asks the host for a non-stock symbol. Certification reaches Extension API `0.3.111` exactly — it is not a claim about any later API revision |
| a stock release at or above `v0.43.0` (Extension API ≥ `0.3.111`) | supported by the manifest floor: rebuild, re-run the rank-order gate; the three header-forwarded launches must still match the host signatures, and the failure mode if one does not is a loud link or load error |
| a stock release older than `v0.43.0` | **unsupported** — refused at configure by the `api_version` floor |

The supported-host contract is the declared `api_version` floor, an operator decision recorded as
closed in [ASSUMPTIONS.md](ASSUMPTIONS.md) A17.

## Obtaining help with weights

Weights are Apache-2.0, fetched separately, and never bundled. If `gufo model install` fails, check the
per-file sha256 in `models.lock.json` against the files on disk before suspecting the extension; the
probe then rejects a checkpoint whose `1_LogitScore/config.json` declares answer-token ids other than
9693 and 2152.
