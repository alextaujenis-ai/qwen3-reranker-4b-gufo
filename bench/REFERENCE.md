# Certified rank reference

`rerank_reference.json` is the recorded truth the served bench gate compares against: one
capture of the certified engine scoring `rerank_corpus.json`, byte-for-byte. The bench client
loads it by default (`REFERENCE` unset → this file), so the rank axis is live without staging any
`/tmp` copy.

| axis | value |
|---|---|
| engine | `qwen3-reranker-4b-bf16` — a bf16 GGUF of Qwen3-Reranker-4B built by `llama.cpp` `convert_hf_to_gguf.py --outtype bf16` and served over `POST /v1/rerank` by `llama-server --rerank` (llama.cpp b13171); re-certify with `tools/certify_reference.py capture` against your own endpoint |
| capture | 2026-12-14T05:54Z, one capture, TTL 0, verified identical across three identical calls |
| corpus | 16 documents, query "how does two-stage retrieval with rerankers work?", `top_n` 10, byte-identical to the certified bench corpus |
| determinism | identical rank vector **and** scores across 3 identical calls (`determinism_identical_across_3_calls: true`) |
| corpus sha256 | `e2d50d47855f639ee75d033261c65c1e9eddaa51e19db4134ad4475326458ffb` |
| reference sha256 | `24f4594ce51489e1c653ee05d24ef032594813a737639391efa71a47a58189da` |

The reference ranks the top 10 of 16 documents; the client sorts the remaining 6 below them,
which is what a `top_n: 10` capture licenses. `instruction` is pinned in the record and the
client sends the same string, so a frame change on either side shows up as a rank failure
rather than a mystery.

## Check it (offline, no engine)

```sh
python3 tools/certify_reference.py verify \
  --expect-sha256 24f4594ce51489e1c653ee05d24ef032594813a737639391efa71a47a58189da
# {"verdict": "CERTIFIED", "corpus_sha256": "e2d50d47...", "reference_sha256": "24f4594c..."}
```

Run this before any bench wave, with the sha the test pins carry: bare `verify` checks
internal consistency only, `--expect-sha256` is what detects reference drift. It refuses a
corpus/reference sha mismatch, a missing column,
an id outside the corpus, a non-finite score, scores out of rank order, or a `top_n` that
disagrees with the corpus — each of which would otherwise produce a rank verdict that lies.

## Regenerate it (needs a live endpoint)

```sh
python3 tools/certify_reference.py capture --base http://127.0.0.1:8101 \
  --model qwen3-reranker-4b-bf16 --repeats 3 --out bench/rerank_reference.json
```

Capture sends the corpus `--repeats` times and **refuses** the capture unless every repeat
returns an identical rank vector and identical scores; a nondeterministic engine cannot anchor
a rank gate. The written record is re-verified before the command exits `CERTIFIED`.

## Open decision for the owner

Shipping the corpus and the capture inside this repo (so the harness has a default) is prepared
here, not decided: the operator's deploy path, which installs the same two files from its own
files tree, is unchanged and still authoritative on those hosts. If the owner would rather the data
live only there, drop `bench/` and pass `CORPUS`/`REFERENCE`
explicitly — and pass `REFERENCE=` (empty) when a wave deliberately measures throughput only,
which reports the rank axis as `null`, never as `false`.
