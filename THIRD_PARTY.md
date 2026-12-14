# Third-party notices

The extension's own source is MIT, copyright (c) 2026 Alex Taujenis (see `LICENSE`). Code
derived from gufo carries gufo's notice below.

## gufo — MIT

| Field | Value |
|---|---|
| Project | gufo |
| Source | <https://github.com/gufo-org/gufo> |
| License | MIT |


## Qwen3-Reranker-4B weights — Apache-2.0, not shipped

| Field | Value |
|---|---|
| Model | Qwen3-Reranker-4B |
| Source | Hugging Face `Qwen/Qwen3-Reranker-4B` |
| Revision | `22e683669bc0f0bd69640a1354a6d0aebcfeede5` |
| License | Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0> |
| Distribution | Not included in this repository or in any gufo package |

The revision above is the pin this build resolves and measures against; it is machine-readable in
`models.lock.json`, which lists every file the extension loads and its sha256.

## hipBLASLt tuning plan database — generated artifact

`plans/gfx1151-quantized-ladder.bin` is a tuning cache this project generated on an AMD
`gfx1151` host and ships so a fresh install reaches the documented throughput instead of
re-tuning. It contains no third-party source. See `plans/README.md` for the load contract.

## Other

No other third-party dependencies.
