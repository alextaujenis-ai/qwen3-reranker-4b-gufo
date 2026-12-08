# Third-party notices

The extension's own source is MIT, copyright (c) 2026 Alex Taujenis (see `LICENSE`). Code
derived from gufo carries gufo's notice below.

## gufo — MIT

| Field | Value |
|---|---|
| Project | gufo |
| Source | <https://github.com/gufo-org/gufo> |
| License | MIT |

Two kinds of dependency on gufo:

- **Link-time.** The extension compiles against gufo's extension contracts
  (`gufo_ext_runtime`, `gufo_ext_core`, `gufo_ext_hip`) and calls entry points exported by
  gufo's `gufo::qwen_family` target. No gufo source is copied for those.
- **Vendored declarations.** `src/hip/portable/ops.hpp` holds extern declarations of gufo's
  packed-attention, GEMM, norm-residual, and SwiGLU kernel entry points, taken verbatim from
  gufo at the revision of the supported host branch. They are declarations only — the
  definitions compile into gufo and the linker resolves them, so no kernel source is duplicated
  here. gufo's `gufo::hip::DeviceError` reaches this extension the same way, through the host's
  `<gufo/ext/experimental/hip_utils.hpp>`.

## Qwen3-Reranker-4B weights — Apache-2.0, not shipped

| Field | Value |
|---|---|
| Model | Qwen3-Reranker-4B |
| Source | Hugging Face `Qwen/Qwen3-Reranker-4B` |
| Revision | `22e683669bc0f0bd69640a1354a6d0aebcfeede5` |
| License | Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0> |
| Distribution | Not included in this repository or in any gufo package |

## hipBLASLt tuning plan database — generated artifact

`plans/gfx1151-quantized-ladder.bin` is a tuning cache this project generated on an AMD
`gfx1151` host and ships so a fresh install reaches the documented throughput instead of
re-tuning. It contains no third-party source. See `plans/README.md` for the load contract.

## Other

No other third-party dependencies.
