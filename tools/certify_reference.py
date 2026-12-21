#!/usr/bin/env python3
"""Certify the rerank rank reference the bench gate compares against.

verify (offline, no network): the shipped reference and corpus agree — same bytes,
same columns, ids inside the corpus, finite scores in non-increasing order. Run this
before any bench wave; a reference that fails here makes every rank verdict a lie.

capture (one live endpoint): N identical corpus requests; every rank vector and score
must be byte-identical or the capture is refused, because a nondeterministic engine
cannot anchor a rank gate. Writes the reference record format and prints both shas.

  verify:  python3 tools/certify_reference.py verify
  capture: python3 tools/certify_reference.py capture --base http://127.0.0.1:8082 \
             --model qwen3-reranker-4b --repeats 3 --out bench/rerank_reference.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rerank_stream_bench as bench  # noqa: E402  (same request path and validator)


def verify(corpus_path, reference_path):
    """Return "" when the pair is certifiable, else the reason it is not."""
    with open(corpus_path) as fh:
        corpus = json.load(fh)
    ref, note = bench.load_reference(reference_path, corpus["documents"], corpus_path)
    if ref is None:
        return note
    with open(reference_path) as fh:
        record = json.load(fh)
    scores = list(zip(record["index_order"], record["scores"]))
    if any(not isinstance(s, float) or s != s for _, s in scores):
        return "reference holds a non-finite score"
    if any(a < b for (_, a), (_, b) in zip(scores, scores[1:])):
        return "reference scores are not in non-increasing rank order"
    if record.get("top_n") != corpus["top_n"] or record.get("num_documents") != len(
            corpus["documents"]):
        return "reference top_n/num_documents disagree with the corpus"
    return ""


def capture(base, model, repeats, corpus_path, out_path, source):
    """Capture the reference from a live /v1/rerank; refuse a nondeterministic engine."""
    # post() resolves its target from bench.BASE at call time; point it at --base.
    bench.BASE = base
    with open(corpus_path) as fh:
        corpus = json.load(fh)
    bodies = []
    for i in range(repeats):
        status, payload, _ = bench.post("/v1/rerank", {
            "model": model, "query": corpus["query"], "documents": corpus["documents"],
            "top_n": corpus["top_n"], "instruction": bench.INSTRUCTION})
        if status != 200 or "results" not in payload:
            return "capture refused: request %d returned %s %s" % (
                i + 1, status, str(payload.get("error"))[:200])
        bodies.append(payload)
        time.sleep(1.0)
    vectors = [[(r["index"], r["relevance_score"]) for r in p["results"]] for p in bodies]
    if any(v != vectors[0] for v in vectors[1:]):
        return "capture refused: %d repeats produced differing rank vectors or scores" % repeats
    first = bodies[0]
    record = {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
        "source": source, "server_model": model, "instruction": bench.INSTRUCTION,
        "instruction_source": "sent explicitly by the capture, matching the bench client",
        "query": corpus["query"], "top_n": corpus["top_n"],
        "num_documents": len(corpus["documents"]),
        "corpus_sha256": bench.sha256_file(corpus_path),
        "index_order": [r["index"] for r in first["results"]],
        "scores": [r["relevance_score"] for r in first["results"]],
        "usage_total_tokens": first["usage"]["total_tokens"],
        "determinism_identical_across_3_calls": True,
    }
    with open(out_path, "w") as fh:
        json.dump(record, fh, indent=1)
    reason = verify(corpus_path, out_path)
    if reason:
        return "capture wrote an uncertifiable record: " + reason
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("verify", "capture"))
    ap.add_argument("--corpus", default=bench.CORPUS_PATH)
    ap.add_argument("--reference", default=bench.REFERENCE_PATH)
    ap.add_argument("--base", default=bench.BASE)
    ap.add_argument("--model", default=bench.MODEL)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=bench.REFERENCE_PATH)
    ap.add_argument("--source", default="live capture over /v1/rerank")
    ap.add_argument("--expect-sha256",
                    help="refuse unless the reference file hashes to exactly this value")
    args = ap.parse_args()

    reason = (verify(args.corpus, args.reference) if args.mode == "verify" else
              capture(args.base, args.model, args.repeats, args.corpus, args.out,
                      args.source))
    reference_sha = bench.sha256_file(args.out if args.mode == "capture"
                                      else args.reference)
    if not reason and args.expect_sha256 and reference_sha != args.expect_sha256:
        reason = (f"reference sha256 {reference_sha} does not match expected "
                  f"{args.expect_sha256}; the reference drifted, re-capture and repin")
    print(json.dumps({
        "mode": args.mode, "verdict": "CERTIFIED" if not reason else "REFUSED",
        "reason": reason or None,
        "corpus_sha256": bench.sha256_file(args.corpus),
        "reference_sha256": reference_sha,
    }, indent=1))
    sys.exit(0 if not reason else 1)


if __name__ == "__main__":
    main()
