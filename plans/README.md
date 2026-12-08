# Tuning plan cache

`gfx1151-quantized-ladder.bin` is a hipBLASLt plan database: a cache of the GEMM algorithms
hipBLASLt picked for the matrix shapes this model actually runs, measured on an AMD `gfx1151`
GPU. Point the server at it and the first request is already fast; without it the server
resolves each shape on first use and runs slower until it has learned them.

| | |
|---|---|
| Contents | 25 plan records over 5 `(M, K)` shapes |
| Shapes | batch ladder 1664 / 3328 / 4992 / 6656 / 8205 |
| Device fingerprint | `gfx1151`, 20 compute units, wavefront 32 |
| Size | 49,207 bytes |
| sha256 | `b78b875f0924acb78b9e140b8b986ad6d2ecc9624426de9485a93fec806fbcb5` |
| Measured effect | **+11.5 %** served throughput at four streams: 2833.8 tok/s with this file loaded against 2541.6 tok/s on the same build with it moved aside, rank order unchanged, `gfx1151`, 2026-12-08 |

## Load it

One environment variable, read at start-up:

```sh
export GUFO_HIPBLASLT_PLAN_CACHE=/absolute/path/to/plans/gfx1151-quantized-ladder.bin
gufo serve rerank --model /path/to/qwen3-reranker-4b
```

Load-or-autotune, in order:

1. `GUFO_HIPBLASLT_PLAN_CACHE` names a readable file → the server loads it and serves from the
   cached plans.
2. The variable is unset → the server looks at its default tuning home, `/opt/gufo/tuning/plans.bin`.
3. Neither exists → the server logs `event=plan_cache missing`, resolves each shape on first use,
   and serves normally. Nothing fails; the cost is the tuning time and the slower plans.

A database recorded for a different GPU or a different shape set simply does not match, and the
server falls back the same way. The file is a cache, not a contract: deleting it never breaks a
serve, and re-tuning on a new device regenerates an equivalent one.

## Regenerate it

Run the tuning sweep on the host you are deploying to and replace the file, then update
`SHA256SUMS` beside it:

```sh
sha256sum gfx1151-quantized-ladder.bin > SHA256SUMS
```
