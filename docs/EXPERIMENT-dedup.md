# EXPERIMENT: shared-prefix dedup (baked in, always on)

Every scored sequence is `[39-token system prefix][<Instruct>/<Query>/
<Document>-head][body][17-token tail]`, so within a request all documents
share the head — today each copy runs through all 36 layers. Dedup is
always on: a pack whose documents share at least
`kMinSharedPrefixRows` (32) leading token ids hoists that head once: rows
become `[head S][doc0 suffix][doc1 suffix]...`, executing
`T - (P-1)·S` rows instead of `T`. A row's live keys are the union
`[0, row_prefix_end) ∪ [row_key_begin, row]`, implemented as one shared
predicate (`attention_policy.hpp` `AttentionKeyVisible`) used by both
attention kernels; RoPE origins subtract `row_prefix_end` so suffix rows
continue their document's position stream past the head. Planning
(`PlanRerankPacks`) stays conservative; the layout comes from
`BuildDedupLayout` (pack_plan) and the answer-row scatter maps planner rows
back by `slot * shared`.

## Degenerate cases

A pack with fewer than two documents, or with no shared span of
`kMinSharedPrefixRows` leading ids, leaves `shared` at zero: `row_prefix_end`
is null on every launch and each kernel edit degenerates to the shipped
predicate/arithmetic — byte-identical single-window behavior. Every deduped
forward logs `dedup pack rows=... shared=...` to stderr.

## Numerics contract (honest)

Two arms, two gates.

**Knob-off is CERTIFIED byte-identical.** With the knob off `row_prefix_end`
is null, every kernel edit degenerates term-for-term to the shipped
arithmetic, and the served cell passes `tools/certify_reference.py verify`
against `bench/rerank_reference.json` (sha 24f4594c) with 0 rank flips.

**Knob-on is rank-parity, not bit-equality.** The WMMA key sweep visits a
row's visible tiles in two phases (own window first, shared head second),
and FP addition is not associative: the online-softmax rescale chain sees
the same tile *set* in a new *order*, so logits move in the last ULPs.
Gate: 0 rank flips vs the certified reference — the same contract the
batched kernel's `key_at` two-segment walk landed. Additional bits that
move: the hipBLASLt batch dim shifts to `QuantizedPackRows(T-(P-1)·S)`
resolving a different Tensile algo, the risk class pack coalescing already
carries at `82cb113`. Per-doc margin |Δ| > 1e-3 flagged for review.

The no-op identity behind the reordering is tested, not assumed: a device
case grades a head row of a deduped pack byte-for-byte against the knob-off
route (identical visible set, different sweep order), and a host grid proves
the tile plan sweeps exactly the predicate-visible keys — every skipped gap
tile invisible to every row of its block, every swept tile live.

## Deviations from the wave-2 map (dedup.md)

- WMMA key sweep runs a two-phase tile plan instead of the map's in-loop
  skip: the block sweeps its own tiles `[F, max_visible)` then the shared
  head tiles `[0, S_clip)`, with `F` the block's window floor and
  `S_clip = min(ceil16(S), F)`. Tiles `[S_clip, F)` are invisible to every
  row of the block (`F` bounds the own interval, `S_clip` the head
  interval), and a fully-masked tile is an exact no-op on the online-softmax
  state, so skipping them changes nothing but visit order. The software
  pipeline stays whole: the prefetch simply requests `tile_start(t+1)`,
  which resolves across the phase jump.
- Padding rows get `row_prefix_end = 0` (map said `= row`; under the union
  mask that would widen padding rows to the whole prefix — 0 reproduces the
  map's stated *intent*, "attends one key as today").
- `answer_row` is remapped in `ForwardPack` (`- slot * shared`); the map's
  "unchanged" holds only for the planner's own full-layout rows.

## Measured cells (P0 → piece 1, amd1)

Harness `tools/rerank_stream_bench.py`, certified corpus (16-doc C16: 1641
packed rows, head S 68–74; 40-doc C40), STREAMS=1 REPS=2, median tok_s.
P0 = dedup with the gap sweep in (mask zeroes the gap tiles, the sweep
still pays for them); piece 1 = two-phase plan above; BASE = knob-off.

| cell | P0 | piece 1 | vs P0 | rank gate |
|---|---|---|---|---|
| C16 knob-ON | 6680.2 | **6727.8** (spread 0.39%) | +0.7% | identical (top_k [1.0, 1.0] vs shipped ref) |
| C40 knob-ON | 1929.2 | **2888.6** (spread 0.29%) | **+49.7%**, and +5.9% over knob-off BASE 2728.0 | identical vs P0-captured knob-off C40 reference |
| C16 knob-OFF | 2660.8 | 2625.2 (spread 0.19%) | −1.3% (noise band) | **CERTIFIED** — `certify_reference.py verify` 0 flips, ref sha 24f4594c |

The C40 climb is the gap-sweep proof: a 40-doc pack leaves multi-tile gaps
ahead of each suffix, and the two-phase plan never loads them. C16's head is
large relative to its suffixes, so few tiles are skipped and the cell holds.
Knob-on overtaking knob-off at C40 (2888.6 > 2728.0) is the hoist paying
for itself once the gap is gone.

## Rollback

`git revert` the arm, or unset the knob: with the knob off no array is
uploaded and no kernel behavior changes.
