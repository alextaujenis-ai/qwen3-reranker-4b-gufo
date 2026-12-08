# Build

How to compile, test, and run this extension. The short version, if you want it in four lines:

```sh
cmake -S gufo -B gufo/build -DGUFO_EXTENSION_DIRS="$PWD/qwen3-reranker-4b-gufo" -DBUILD_TESTING=ON
cmake --build gufo/build
ctest -L cpu --test-dir gufo/build                   # 9 flavors, no GPU needed
python3 -m unittest discover -s tests/harness        # bench harness self-tests, stdlib only
```

## What you need

| | |
|---|---|
| Host source | Gufo from [`pr/qwen3-reranker-4b`](https://github.com/alextaujenis-ai/gufo/tree/pr/qwen3-reranker-4b) — see [Support](docs/SUPPORT.md) for what is supported and why stock releases fail |
| GPU | AMD `gfx1151`, Linux |
| Runtime | ROCm 10.1 |
| Build | CMake 3.21 or newer (gufo's floor), `ninja` or `make`, a HIP-capable compiler on `PATH` |
| Weights | `Qwen/Qwen3-Reranker-4B` at the revision in `models.lock.json` — fetched, never bundled |
| Python | 3 only, standard library. The bench and test tools pull nothing from the network |

## 1. Get the host

```sh
git clone --branch pr/qwen3-reranker-4b https://github.com/alextaujenis-ai/gufo gufo
```

A stock checkout does not work here: the packed-document row-key attention windows this extension
calls are extra defaulted parameters on gufo's `gufo::hip::Launch*` entry points, so the symbol
names differ and a stock host **fails at link time**. That failure is the safe direction — the
wrong-scores alternative is documented in [ASSUMPTIONS.md](docs/ASSUMPTIONS.md) A2.

## 2. Configure and build

Run these from the directory that holds both checkouts, so the paths resolve as written:

```sh
cmake -S gufo -B gufo/build -DGUFO_EXTENSION_DIRS="$PWD/qwen3-reranker-4b-gufo" -DBUILD_TESTING=ON
cmake --build gufo/build --target gufo
```

- `GUFO_EXTENSION_DIRS` is how gufo finds an extension tree, and it is a **semicolon-separated**
  cache list (`cmake/GufoExtensionDiscovery.cmake:8`): several roots go in one variable as
  `"$PWD/a;$PWD/b"`. Every entry is an absolute path; a relative or wrong directory does not error
  at configure, the extension is simply absent from `gufo extension list`.

- `GUFO_EXTENSION_DIRS` is how gufo finds an extension tree. Pass an absolute path, and a
  comma-separated list to build several at once.
- `-DBUILD_TESTING=ON` is **not** optional. Gufo defaults it OFF
  (`CMakeLists.txt:19`) and the extension SDK disables every `test`-role target when it is off
  (`cmake/GufoExtension.cmake:110`), so a default configure leaves `ctest` with nothing to run —
  a green-looking empty result.
- Drop the HIP tier with `-DENGINE_ENABLE_HIP=OFF` if you only want to check the GPU-free half;
  the device tier and its three test flavors then compile out and the rest still builds.

## 3. Prove it is compiled in

```sh
./gufo/build/gufo extension list
./gufo/build/gufo diagnose --section extensions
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
./gufo/build/gufo serve rerank --model /path/to/qwen3-reranker-4b --host 127.0.0.1 --port "$PORT"
```

`/ready` answers 200 when the checkpoint is loaded. The plan cache is optional — see
[`plans/README.md`](plans/README.md) for what it buys and what happens without it.

## 6. Test tiers

| Command | Needs | Covers |
|---|---|---|
| `ctest -L cpu --test-dir gufo/build` | nothing but the build | 9 flavors: config, length policy, pack plan, probe, provider registry, batch, frame, tokenizer, loader |
| `ctest -L hip --test-dir gufo/build` | the `gfx1151` GPU | 3 flavors: failure class, adapter, runner score |
| `ctest -L qwen3-reranker-4b --test-dir gufo/build` | both | all 12 |
| `python3 -m unittest discover -s tests/harness` | python 3 | 88 self-tests over the three bench tools, no server, ~15 s |

Labels are set in `extension.cmake`; the 12 `ctest` names there are exactly the 12 entries in
`extension.json`, and a flavor added to one needs the other.

**Skip codes.** `tokenizer` and `loader` exit 77 (skip) when the checkpoint is absent, and
`runner_score` exits 77 without the device — a machine that never provisioned the model reports
skipped, not green. `frame` is deliberately *not* a skip: its fixture ships in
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
| undefined symbols on `gufo::hip::Launch*` | host is not `pr/qwen3-reranker-4b`; a stock release lacks the row-key parameters |
| `unexpected argument '--max-batch-tokens'` | the extension is not compiled into that binary — check step 3 |
| `gufo extension list` is empty | `GUFO_EXTENSION_DIRS` was not passed, or not as an absolute path |
| HIP tier missing but the GPU-free half built | `ENGINE_ENABLE_HIP=OFF`, or ROCm not on `PATH` |
