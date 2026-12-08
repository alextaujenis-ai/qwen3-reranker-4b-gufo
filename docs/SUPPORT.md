# Support

## What is supported

One configuration, end to end, and it is narrow on purpose:

| Axis | Supported | Evidence |
|---|---|---|
| Host | Gufo built from [`pr/qwen3-reranker-4b`](https://github.com/alextaujenis-ai/gufo/tree/pr/qwen3-reranker-4b), the maintainer's fork branch, or a descendant of it, with this extension via `GUFO_EXTENSION_DIRS` | built and served on a `gfx1151` host: `/ready` 200 and `/v1/rerank` rank order PASS on the corpus in `bench/` |
| GPU | AMD `gfx1151` | same runs |
| Software | ROCm 10.1, Linux | same runs |
| Command | `gufo serve rerank`, `POST /v1/rerank` | `/ready` 200, `/v1/rerank` rank order PASS |
| Model | Qwen3-Reranker-4B bf16 safetensors at the revision pinned in `models.lock.json` | checkpoint installed at the model root passed to `--model`, probe accepted |
| Input | Text query plus text documents | 16-document corpus, 1641 tokens/request |
| **Concurrency** | **1-16 in-flight requests per process, with the forward serialized** | 486 of 486 requests clean and rank order correct at `--max-connections` 2/3/4/8/16 across 40 trials, quiescent device |

Anything outside that table is unsupported in the honest sense: nobody has run it, so there is no
claim to defend. Stock Gufo releases are unsupported at any revision, and not merely because they lack
the packed-document row-key attention windows — a stock host fails to link this extension at all, since
those windows are mangled C++ parameters of the `gufo::hip::Launch*` entry points it calls. See
[ASSUMPTIONS.md](ASSUMPTIONS.md) A1 and A2.

Build labels below (`21d50fad…`, the mutex build, the plan-cache build) name development builds and
host binaries that are not in this repository's history. They record which artifact a measurement was taken on;
the reproducible requirement is the host branch and the extension directory, not the label.

## Known limits, stated plainly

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
  Main process exited, code=killed, status=6/ABRT
  ```

  **With forward-scope serialization in the build, the served path is clean and correctly ranked to
  16 concurrent connections:** the mutex build holds `device_mutex_` across the whole forward in
  `src/hip/runner.cpp`, and on that code 486 of 486 requests served with zero faults and
  `rank_order_identical` true in all 40 trials at `--max-connections` 2/3/4/8/16, with the throughput
  cells at 1/2/4/8 streams (2949.5/2966.8/3037.8/3058.0 tok/s) served clean on the same build. That clean result
  is measured on a **quiescent device** — the co-resident llm was stopped for the run — so
  concurrency above two with a second model on the same GPU is untested, not proven safe.

  Two things stay open. A gufo-side process-wide mutex around `hipblasLtMatmul` stops the abort
  (20/20 green) yet still misranks at three or more connections: it is crash insurance, not a
  correctness fix — only the forward-scope lock is. And the thread-safe Tensile plan cache upstream
  is still owed; reverting the hipBLASLt Tensile plan cache to the hipBLAS fallback is measured and is not the fix —
  557.3 tok/s (4.9x slower) with corrupted rankings above two in-flight requests. If you hit a
  fault at three or more, capture `journalctl -u <reranker-unit> --since -10m` and the
  `--max-connections` in force, and check whether the build carries `device_mutex_`.
- **Cross-request coalescing is implemented; its gain is unmeasured.** The funnel in
  `src/batch.cpp` merges waiting callers into one forward, and `src/adapter.cpp:207` routes every
  request through it. Served throughput and rank order are clean at 1, 2, 4 and 8 streams on a build
  carrying it, and aggregate throughput barely moves across that range (+3.7 % on the certified
  window's build at 2949.5 → 3058.0, -1.2 % on this release swept today at 2906.5 → 2871.9) — the
  pre-release curve was flat (2731.0 → 2733.4, 1.001x, while median latency doubled). No
  cell's telemetry records a forward carrying rows from two different requests, so coalescing stays a
  tail-latency and robustness feature rather than a throughput lever, and the packs served above two
  streams have never been timed as a coalescing gain.
- **Cancellation is checked per pack, not mid-forward.** The funnel consults the token at entry and
  before each batch that would carry the caller's rows (`src/batch.cpp:254`), so a disconnect during
  a forward is observed after that forward's device work. `tests/adapter_test.cpp:290` asserts the
  between-pack case; assertions there are non-fatal and counted, with the total returned from `main`
  (`tests/adapter_test.cpp:34-42`, `:389-392`), so one failure cannot hide the next. That suite links
  the HIP tier and has not been run at this HEAD.
- **No hot reconfiguration.** `--instruction`, `--max-length` and `--max-batch-tokens` are each
  read once when the runner is constructed (`src/provider.cpp`, threaded through `src/adapter.cpp`
  into the scoring runner) and held for the life of the process. Changing any of them means
  restarting the server. A request that carries its own instruction overrides the default for that
  request only — `frame::ResolveInstruction` picks the request's value when present.
- **Text only.** Image, audio and video parts return `RerankStatus::kUnsupportedInput` naming the part
  kind.
- **4B only.** Qwen3-Reranker-0.6B and Qwen3-Embedding are rejected by the probe, the latter despite
  sharing the dense config fields.
- **Windows unverified**, and the `gfx1151` kernels are the only device target.
- **No published artifact.** There is no Gufo release, package, or registry listing that contains
  this extension, so the install route is a source build. It is four commands and it works today:

  ```sh
  git clone --branch pr/qwen3-reranker-4b https://github.com/alextaujenis-ai/gufo gufo
  git clone https://github.com/alextaujenis-ai/qwen3-reranker-4b-gufo
  cmake -S gufo -B gufo/build \
    -DGUFO_EXTENSION_DIRS="$PWD/qwen3-reranker-4b-gufo" -DBUILD_TESTING=ON
  cmake --build gufo/build --target gufo
  ```

  `GUFO_EXTENSION_DIRS` is a semicolon-separated cache list (`cmake/GufoExtensionDiscovery.cmake:8`),
  so several extension roots go in one variable: `-DGUFO_EXTENSION_DIRS="$PWD/a;$PWD/b"`. Each entry
  needs to be an absolute path. `gufo extension list` then names `qwen3_reranker_4b`.

  Prove it, then serve:

  ```sh
  ctest -L cpu --test-dir gufo/build     # 9 GPU-free flavors
  ctest -L hip --test-dir gufo/build     # 3 device flavors, needs the gfx1151 GPU
  ./gufo/build/gufo serve rerank --model /path/to/qwen3-reranker-4b --host 127.0.0.1 --port "$PORT"
  ```

  `tokenizer` and `loader` exit 77 and report skipped when the checkpoint is not on the machine,
  and `runner_score` skips without the device, so a machine that never provisioned the model says so
  instead of reporting a green run it did not earn. Stock Gufo releases are not a shortcut: they
  fail at link. Full guide: [BUILD.md](../BUILD.md).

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

Maintained by the operator of the `gfx1151` host that runs this extension, as the user of record.
Version `0.1.0` in `extension.json` is the current version; the extension is going through the Gufo
extension registry process. Until it is listed, install is the source build above — four commands, no
artifact to wait for.

Supported host revisions, stated as a list rather than a promise:

| Host revision | Status |
|---|---|
| [`pr/qwen3-reranker-4b`](https://github.com/alextaujenis-ai/gufo/tree/pr/qwen3-reranker-4b) | **supported and measured** — built, served, and benched at 1/2/4/8 streams, plus 40 concurrency trials at `--max-connections` 2/3/4/8/16, with the forward serialized |
| a descendant of that branch | supported in principle, needs a rebuild and a re-run of the rank-order gate |
| stock v0.38.0 and every other stock release | **unsupported at any revision** — fails at link |

A bump to a stock release happens only if the row-key attention work is upstreamed into a tagged Gufo,
at which point that revision joins the table above.

## Obtaining help with weights

Weights are Apache-2.0, fetched separately, and never bundled. If `gufo model install` fails, check the
per-file sha256 in `models.lock.json` against the files on disk before suspecting the extension; the
probe then rejects a checkpoint whose `1_LogitScore/config.json` declares answer-token ids other than
9693 and 2152.
