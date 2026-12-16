# Third-party notices

The extension's own source is MIT, copyright (c) 2026 Alex Taujenis (see `LICENSE`). Code
derived from gufo carries gufo's notice below.

## gufo

| Field | Value |
|---|---|
| Project | gufo |
| Source | <https://github.com/gufo-org/gufo> |
| License | MIT |
| Port base | [`v0.42.0`](https://github.com/gufo-org/gufo/tree/4c07096a292d2ae55860fab8996bac94c3f8f513) — [`4c07096a`](https://github.com/gufo-org/gufo/commit/4c07096a292d2ae55860fab8996bac94c3f8f513), "chore(main): release 0.42.0 (#1963)" |

Every port under `src/hip/` is derived from that release. Each file's header names the upstream
path and region it was taken from; the last public commit to touch each upstream file at
`v0.42.0` is listed here so a reviewer can open the exact source:

| Upstream file at `v0.42.0` | Last public commit |
|---|---|
| `src/families/qwen/kernels/prefill_rope.hip` | [`6b6a6b04`](https://github.com/gufo-org/gufo/commit/6b6a6b04fab46f610d1725368cdd2db3e5b2c3ce) — feat(extensions): add source extension infrastructure and separate model execution (#911) |
| `src/families/qwen/kernels/attention_batched.hip` | [`7b3eb3bc`](https://github.com/gufo-org/gufo/commit/7b3eb3bc60d346344826d91621da81a7a8a3a01f) — refactor(qwen): take the batched attention scale from AttentionScale (#1949) |
| `src/families/qwen/kernels/attention_wmma.hip` | [`841b491c`](https://github.com/gufo-org/gufo/commit/841b491c6ece5dfb367be945a24309d5d987888c) — refactor(qwen): derive the WMMA attention scale from head_dim (#1921) |
| `src/families/qwen/kernels/hipblaslt_gemm.hip` | [`e66f4508`](https://github.com/gufo-org/gufo/commit/e66f4508b71d4b2776f094bf7e1afad3f1785ef2) — feat(hipblaslt): report the plan cache state at start-up (#1920) |
| `src/models/qwen/hip/prefill_chunk.cpp` | [`e1d83620`](https://github.com/gufo-org/gufo/commit/e1d83620dbee66f5edf57d6000e8318dda4461fa) — feat(text): serve per-request GGUF adapters on Qwen3.8 27B (#1536) |

Where a port diverges from upstream — a dropped parameter, a required packed-document argument, a
parameterized WMMA tile set — the divergence is the extension's own and is stated in the porting
header of the file that contains it.

### MIT permission notice

Verbatim from <https://github.com/gufo-org/gufo/blob/main/LICENSE> (blob
`a39b172b11fc6a6f34cd57d02f5f622491c0b4eb`, retrieved 2026-12-15):

```text
MIT License

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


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
