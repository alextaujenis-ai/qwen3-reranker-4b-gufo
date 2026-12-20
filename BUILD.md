# Build

How to compile, test, and run this extension. The short version:

```sh
git clone https://github.com/gufo-org/gufo && cd gufo && git checkout v0.43.0
cmake -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo -DBUILD_TESTING=ON
cmake --build build
ctest -L cpu --test-dir build
python3 -m unittest discover -s tests/harness    # from the extension clone
```

## What you need

| | |
|---|---|
| Host source | A stock Gufo checkout — release `v0.43.0` is what this extension is built and certified against. No fork is needed: packed-document attention and five kernel launches are compiled into the extension. See [Support](docs/SUPPORT.md) |
| GPU | AMD `gfx1151`, Linux |
| Runtime | ROCm 10.1 with the HIP 7.16 runtime (`libamdhip64.so.7.16`) |
| Build | CMake 3.21 or newer (gufo's floor), `ninja` or `make`, a HIP-capable compiler on `PATH` |
| Weights | `Qwen/Qwen3-Reranker-4B` at the revision in `models.lock.json` — fetched, never bundled |
| Python | 3 only, standard library. The bench and test tools pull nothing from the network |

## 1. Get the host

```sh
git clone https://github.com/gufo-org/gufo gufo
git -C gufo checkout v0.43.0
```

A stock checkout is the host. Eight of the eleven launches this extension performs are compiled
into it (`src/hip/kernels/*.hip`, namespace `gufo::qwen3_reranker::hip`): the three attention
entry points that carry the packed-document row-key windows, and five kernel launches ported
verbatim from the host's own files at `v0.43.0` — `LaunchRMSNorm`, `LaunchBatchedRMSNorm`,
`LaunchBatchedResidualAdd`, `LaunchBatchedSwiGLUActivation`, `LaunchFloatToBfloat16`. The host
only has to supply the remaining three — `LaunchGEMV`, `LaunchHipblasGEMMBF16`,
`LaunchBatchedEmbeddingLookup` — taken from the public qwen kernel headers by the device TU
`src/hip/portable/launch_thunks.hip`, which re-exports each one in `gufo::qwen3_reranker::hip`.
After a build, the link proof shows that split (`-C` demangles; the patterns below are written
against demangled names):

```sh
# Run after the configure and build in section 2.
EXT_A=$(find build -name 'libgufo_qwen3_reranker_4b_hip.a' | head -1)
nm -C --undefined-only "$EXT_A" | grep -c 'gufo::hip::Launch'    # 3: the header-backed set only, none of them attention or ported
nm -C --defined-only "$EXT_A" | grep -c ' T .*qwen3_reranker::hip::Launch'   # 11: the 3 attention entry points + the 5 ported launches + the 3 header-backed forwarders
```

Gufo compiles extensions as static archives (`.a`), so the proof reads the archive with plain
`nm -C` — `-D` (dynamic symbols) has no meaning for a static library and prints nothing there. The
` T ` anchor keeps the second count on strong definitions: the two weak (`W`) `LaunchWmmaShape`
template instantiations are internal helpers, not entry points.

An undefined `gufo::hip::LaunchBatchedAttention`, `LaunchQwenWmmaAttention` or
`LaunchBatchedFusedQKNormRoPEKvWrite` means the extension is binding the host's attention kernels
again, which is the ODR hazard the extension namespace exists to prevent.

## 2. Configure and build

Configure from the Gufo checkout, pointing the extension dir at this repository's clone:

```sh
cd gufo
cmake -B build -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-4b-gufo -DBUILD_TESTING=ON
cmake --build build --target gufo
```

- `GUFO_EXTENSION_DIRS` is how gufo finds an extension tree. Pass an absolute path, and a
  comma-separated list to build several at once.
- `-DBUILD_TESTING=ON` is **not** optional. Gufo defaults it OFF
  (`CMakeLists.txt:20`) and the extension SDK disables every `test`-role target when it is off
  (`cmake/GufoExtension.cmake:110`), so a default configure leaves `ctest` with nothing to run —
  a green-looking empty result.
- Drop the HIP tier with `-DENGINE_ENABLE_HIP=OFF` if you only want to check the GPU-free half;
  the device tier and its three test flavors then compile out and the rest still builds.

## 3. Prove it is compiled in

```sh
./build/gufo extension list
./build/gufo diagnose --section extensions
```

Both name `qwen3_reranker_4b`. If the extension is missing from that list, the configure did not
see the directory — re-check step 2 before anything else.

The three options the extension declares (`--instruction`, `--max-length`, `--max-batch-tokens`)
appear on `gufo serve rerank --help` only when it is compiled in. An `unexpected argument` error
on one of them means you are running a provider-less binary.

## 4. Get the weights

Not in this repository and never redistributed here. Fetch `Qwen/Qwen3-Reranker-4B` at the
revision pinned in `models.lock.json`, then check the per-file sha256 in that file against what
landed on disk before starting the server. The checkpoint's `1_LogitScore/config.json` must
declare answer-token ids 9693 and 2152; anything else is rejected at the probe, not mis-scored.

## 5. Run it

```sh
export GUFO_HIPBLASLT_PLAN_CACHE=$PWD/plans/gfx1151-quantized-ladder.bin
export GUFO_DISPATCH_TELEMETRY=1
./build/gufo serve rerank --model /path/to/qwen3-reranker-4b --host 127.0.0.1 --port "$PORT"
```

`/ready` answers 200 when the checkpoint is loaded. The plan cache is optional — see
[`plans/README.md`](plans/README.md) for what it buys and what happens without it.

With telemetry on, start-up prints
`gufo.dispatch event=hipblaslt plan_cache instance=rerank_ext status=loaded records=25 shapes=5` and each
forward prints `gufo.dispatch event=attention route=wmma launches_fwd=36 layers=36 rows=256`. Leave it at
`0`, the shipped unit's default, and neither line appears.

`gufo serve rerank` accepts `-m/--model`, `--served-model-name`, `-i/--host`, `-p/--port`,
`--max-connections`, `--max-request-bytes`, `--log-level`, `-v/--verbose`, `--instruction`,
`--max-batch-tokens` and `--max-length`. Anything else returns `error: unexpected argument` naming the flag —
`--log-progress` among them, which the host has never accepted.

## 6. Test tiers

| Command | Needs | Covers |
|---|---|---|
| `ctest -L cpu --test-dir build` | nothing but the build | 10 flavors: config, length policy, pack plan, probe, provider registry, batch, frame, tokenizer, loader, plan database |
| `ctest -L hip --test-dir build` | the `gfx1151` GPU | 6 flavors: failure class, adapter, runner score, tuned GEMM, attention refusal, attention WMMA shape |
| `ctest -L qwen3-reranker-4b --test-dir build` | both | all 17 entries |
| `python3 -m unittest discover -s tests/harness` | python 3 | 121 self-tests over the three bench tools, no server, ~15 s |

Labels are set in `extension.cmake`; the 17 `ctest` names there — eleven from the CPU block (the
tokenizer flavor registers two entries, one of which may skip), six from the HIP block — are exactly
the 17 entries in `extension.json`, and a flavor added to one needs the other.

**Skip codes.** `tokenizer` and `loader` exit 77 (skip) when the checkpoint is absent, and `runner_score`,
`tuned_gemm` and `attention_wmma_shape` each exit 77 without the device and run serially when it is present
— a machine that never provisioned the model or the GPU reports skipped, not green. `frame` is deliberately *not* a skip: its fixture ships in
`tests/fixtures/`, so a missing fixture is a real failure rather than a green run over bytes that
were never compared. Override the fixture with `GUFO_RERANK_FRAME_FIXTURE=/path/to/file`.

## 7. Bench it

One cell, one command, stdlib client, no dependencies:

```sh
BASE=http://127.0.0.1:"$PORT" MODEL=qwen3-reranker-4b \
STREAMS=1 REPS=4 REPEATS=3 CELL=R1x OUT=/tmp/R1x.json \
python3 tools/rerank_stream_bench.py
```

`CORPUS` and `REFERENCE` default to the certified pair in `bench/`. Check that pair before any
measurement — it is offline and takes a second:

```sh
python3 tools/certify_reference.py verify
```

Method, denominators, the timer-placement trap that reads 0.8x, and what does not compare across
engines: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## 8. When it does not build

| Symptom | Cause |
|---|---|
| `ctest: No tests were found` | configured without `-DBUILD_TESTING=ON` |
| undefined symbols on `gufo::hip::Launch*` other than `LaunchGEMV`, `LaunchHipblasGEMMBF16`, `LaunchBatchedEmbeddingLookup` | the extension is binding a host kernel it defines itself — those three are the only host launches it takes, and the count is proven in section 1 |
| undefined symbols on `gufo::qwen3_reranker::hip::Launch*` | the HIP tier compiled out (`ENGINE_ENABLE_HIP=OFF`, or ROCm not on `PATH`), so `src/hip/kernels/*.hip` never built |
| `unexpected argument '--max-batch-tokens'` | the extension is not compiled into that binary — check step 3 |
| `gufo extension list` is empty | `GUFO_EXTENSION_DIRS` was not passed, or not as an absolute path |
| HIP tier missing but the GPU-free half built | `ENGINE_ENABLE_HIP=OFF`, or ROCm not on `PATH` |
