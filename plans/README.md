# Tuning plan cache

`gfx1151-quantized-ladder.bin` is a hipBLASLt plan database: a cache of the GEMM algorithms
hipBLASLt picked for the matrix shapes this model actually runs, measured on an AMD `gfx1151`
GPU. Point the server at it and the first request is already fast; without it the server
resolves each shape on first use and runs slower until it has learned them.

| | |
|---|---|
| Contents | 25 plan records over 5 `(M, K)` shapes |
| Shapes | batch ladder 1664 / 3328 / 4992 / 6656 / 8205 |
| Device fingerprint | `gfx1151`, wavefront 32 |
| Size | 49,207 bytes |
| sha256 | `b78b875f0924acb78b9e140b8b986ad6d2ecc9624426de9485a93fec806fbcb5` |
| Measured effect | +9.75 % served throughput over the same build with no plan cache, measured on `gfx1151` |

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
3. Neither exists → the server logs `event=hipblaslt plan_cache instance=rerank_ext
   status=not_found`, resolves each shape on first use, and serves normally. Nothing fails; the
   cost is the tuning time and the slower plans.

A database recorded for a different GPU or a different shape set simply does not match, and the
server falls back the same way. The file is a cache, not a contract: deleting it never breaks a
serve, and re-tuning on a new device regenerates an equivalent one.

## Prove it loaded

The extension route tags every line it writes `instance=rerank_ext` (the core's own
global `HipblasLtGemm` instance emits the same event names with `instance=global`; on a
reranker served by this extension there is no core instance, so the extension's lines are
the only ones). From the serving unit's journal:

```sh
journalctl -u gufo-rerank --since <deploy> | grep 'event=hipblaslt plan_cache instance=rerank_ext'
# expect: status=loaded records=25 shapes=5 path=/opt/gufo/tuning/plans.bin
journalctl -u gufo-rerank --since <deploy> | grep 'event=hipblaslt plan_source instance=rerank_ext'
# expect five lines, one per (m, k), each source=database
```

`status=not_found`, `invalid`, or `incompatible reason=...` (which prints the expected and
found device keys) means the route serves heuristic-resolved plans instead. A record the
library refuses at load prints `event=hipblaslt plan_seed instance=rerank_ext status=refused
m=... k=... reason=...` and that shape falls back to the heuristic. The periodic telemetry
line carries `heuristic_resolutions=` next to `database_replays=`: a nonzero
`heuristic_resolutions` means some admitted shape was not covered by the database (or its
record failed replay validation) — it is coverage information, not a load failure. Every
shape the database covers reports its provenance once, on the `plan_source` line
(`source=database | memo | heuristic`).

The "Measured effect" row in the table above is the single home for the database's
tok/s number; other documents link here instead of repeating their own figure.

## Regenerate it

Run the tuning sweep on the host you are deploying to and replace the file, then update
`SHA256SUMS` beside it:

```sh
sha256sum gfx1151-quantized-ladder.bin > SHA256SUMS
```
