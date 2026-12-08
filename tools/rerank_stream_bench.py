#!/usr/bin/env python3
"""Rerank stream bench — same discipline as the operator's deploy-tree rerank client.

S concurrent streams x REPS measured requests (1 warmup per stream, excluded), one
corpus request as the unit of work, coprime cursor offsets (sid*7919+rep), token counts
ONLY from the server's usage.total_tokens. Adds REPEATS independent cell runs so the
median and spread of the cell are reported, not one sample.

The rank axis is tri-state by contract: true, false, or null. Null means the axis
was not measurable (no reference installed, corpus/reference sha mismatch, no
successful responses) and the summary must never render it as false — a false read
as an engine defect is worse than an honest gap. Same contract on the hipBLASLt
fast path: `green`, `red`, or `unmeasured`.

env: STREAMS REPS CELL OUT [REPEATS BASE MODEL CORPUS REFERENCE COUNTERS FLAGS]
"""
import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("BASE", "http://127.0.0.1:8082")
MODEL = os.environ.get("MODEL", "qwen3-reranker-4b")
INSTRUCTION = ("Given a web search query, retrieve relevant passages that answer "
               "the query")
STREAMS = int(os.environ.get("STREAMS", "0"))
REPS = int(os.environ.get("REPS", "0"))
REPEATS = int(os.environ.get("REPEATS", "3"))
CELL = os.environ.get("CELL", "")
OUT = os.environ.get("OUT", "")
TIMEOUT = int(os.environ.get("TIMEOUT", "180"))
CLAMP = 1e-15
FLAGS = json.loads(os.environ.get("FLAGS", "{}"))


def _data_path(env_name, filename):
    """The env override (set-but-empty means 'deliberately disabled'), else the copy
    shipped in this repo, else the box path."""
    override = os.environ.get(env_name)
    if override is not None:
        return override
    shipped = os.path.join(REPO, "bench", filename)
    return shipped if os.path.exists(shipped) else "/tmp/%s" % filename


CORPUS_PATH = _data_path("CORPUS", "rerank_corpus.json")
REFERENCE_PATH = _data_path("REFERENCE", "rerank_reference.json")
COUNTERS_PATH = os.environ.get("COUNTERS", "")


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_reference(path, docs, corpus_path):
    """Return (reference, note); a None reference means the rank axis is unmeasured.

    The reference is one live capture of the certified engine over the same corpus
    bytes (bench/REFERENCE.md), so a corpus the reference was not captured against
    cannot produce a rank verdict — it produces a note naming both shas.
    """
    if not path:
        return None, ("no reference installed (REFERENCE unset or empty; the certified "
                      "copy lives in bench/rerank_reference.json)")
    if not os.path.exists(path):
        return None, "reference file not found: %s" % path
    with open(path) as fh:
        ref = json.load(fh)
    missing = [k for k in ("index_order", "scores", "corpus_sha256") if k not in ref]
    if missing:
        return None, "reference file missing columns: %s" % ",".join(missing)
    want, got = ref["corpus_sha256"], sha256_file(corpus_path)
    if want != got:
        return None, ("reference was captured against a different corpus "
                      "(reference corpus sha %s, served corpus %s)" % (want[:12], got[:12]))
    by_doc = dict(zip(ref["index_order"], ref["scores"]))
    if not by_doc:
        return None, "reference scores no documents"
    if not set(by_doc) <= set(range(len(docs))):
        return None, "reference document ids fall outside the corpus"
    return {"by_doc": by_doc, "k": ref.get("top_n", len(by_doc))}, ""


COUNTER_KEYS = ("dispatches", "resolutions", "shape_reuses", "cache_hits")


def parse_plan_counters(text):
    """Last value of each hipBLASLt plan counter in a server log excerpt.

    The server logs `plan telemetry dispatches=N rows=.. m=.. k=.. resolutions=..
    shape_reuses=.. cache_hits=..` every 252 dispatches (one forward), so the last
    line is the cumulative snapshot. A key absent from the text is None: the
    dispatch line only exists if the hipBLASLt path ran.
    """
    found = {}
    for key in COUNTER_KEYS:
        hits = re.findall(r"\b%s=(\d+)" % key, text)
        found[key] = int(hits[-1]) if hits else None
    return found


def read_plan_counters(path):
    """Return (counters, note); a None counter set means no log was available at all."""
    if not path:
        return None, "COUNTERS env unset"
    try:
        with open(path, errors="replace") as fh:
            return parse_plan_counters(fh.read()), ""
    except OSError as exc:
        return None, "COUNTERS=%s unreadable: %s" % (path, exc)


def evaluate_fast_path(counters, forwards_ok):
    """green / red / unmeasured for the hipBLASLt fast path.

    RED is the shape that cost a wave: forwards completed while the binary logged no
    hipBLASLt dispatch at all, i.e. the fast path is not in the build and GEMM fell
    through to the slow reference path.
    """
    if counters is None:
        return ("unmeasured", "no plan-counter log (COUNTERS unset or unreadable), so the "
                              "hipBLASLt fast path is unverified - capture with "
                              "journalctl -u <reranker-unit> | grep hipblaslt")
    if forwards_ok == 0:
        return "unmeasured", "no completed forwards in this cell to judge"
    if not counters.get("dispatches"):
        return ("red", "%d forwards completed but the log holds zero hipBLASLt "
                       "dispatches - the fast path is not in this binary" % forwards_ok)
    return "green", ""


def combine_rank(verdicts):
    """Fold per-cell rank verdicts: a real false wins, otherwise null stays null."""
    if any(v is False for v in verdicts):
        return False
    if not verdicts or any(v is None for v in verdicts):
        return None
    return True


def combine_fast_path(statuses):
    if "red" in statuses:
        return "red"
    return "green" if statuses and all(s == "green" for s in statuses) else "unmeasured"


def summarize(cells):
    toks = [c["tok_s"] for c in cells if c["measured"]]
    notes = [c.get("rank_axis_note") for c in cells if c.get("rank_axis_note")]
    counters = [c["plan_counters"] for c in cells if c.get("plan_counters")]
    # Every counter key survives the fold, None included: an absent `dispatches` is the
    # evidence that the fast path never ran, so dropping it would hide the finding.
    merged = {key: max((snap[key] for snap in counters if snap.get(key) is not None),
                       default=None) for key in COUNTER_KEYS} if counters else None
    return {
        "cell": cells[0]["cell"] if cells else None,
        "repeats": len(cells),
        "measured_repeats": len(toks),
        "median_tok_s": round(statistics.median(toks), 1) if toks else None,
        "min_tok_s": min(toks) if toks else None,
        "max_tok_s": max(toks) if toks else None,
        "spread_pct": round((max(toks) - min(toks)) / statistics.median(toks) * 100, 2)
        if toks else None,
        "median_docs_s": round(statistics.median([c["docs_s"] for c in cells]), 2)
        if toks else None,
        "rank_order_identical": combine_rank([c["rank_order_identical"] for c in cells]),
        "top_k_agreement": [c["top_k_agreement"] for c in cells],
        "rank_axis_note": "" if not notes else notes[0],
        "plan_counters": merged or None,
        "fast_path": combine_fast_path([c["fast_path"] for c in cells]),
        "fast_path_note": next((c["fast_path_note"] for c in cells
                                if c["fast_path"] != "green"), ""),
        "repeats_detail": cells,
    }


try:
    CORPUS = json.load(open(CORPUS_PATH))
except (OSError, ValueError) as exc:
    sys.exit("corpus unreadable at %r (%s) - point CORPUS at a corpus file or ship "
             "bench/rerank_corpus.json" % (CORPUS_PATH, exc))
QUERY, DOCS, TOP_N = CORPUS["query"], CORPUS["documents"], CORPUS["top_n"]
REF, REF_NOTE = load_reference(REFERENCE_PATH, DOCS, CORPUS_PATH)


def require_config():
    """Fail at start, loudly, when the cell is not fully specified."""
    missing = [name for name, value in (("STREAMS", STREAMS), ("REPS", REPS),
                                        ("CELL", CELL), ("OUT", OUT)) if not value]
    if missing:
        sys.exit("missing required env: %s" % " ".join(missing))


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, json.loads(resp.read()), time.monotonic() - t0
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode(errors="replace")[:300]}, time.monotonic() - t0
    except Exception as exc:            # any no-answer is a measured outcome
        return 0, {"error": "%s: %s" % (type(exc).__name__, exc)}, time.monotonic() - t0


def request(rotation):
    n = len(DOCS)
    docs = [DOCS[(i + rotation) % n] for i in range(n)]
    return post("/v1/rerank", {"model": MODEL, "query": QUERY, "documents": docs,
                               "top_n": TOP_N, "instruction": INSTRUCTION})


def expected_order(rotation):
    n = len(DOCS)
    input_order = [(i + rotation) % n for i in range(n)]
    return sorted(input_order, key=lambda d: -REF["by_doc"].get(d, float("-inf")))[:TOP_N]


def logit(p):
    p = min(max(p, CLAMP), 1.0 - CLAMP)
    return math.log(p / (1.0 - p))


def stream(sid):
    out = []
    for rep in range(REPS):
        rot = (sid * 7919 + rep) % len(DOCS)
        status, payload, secs = request(rot)
        out.append((rot, status, payload, secs))
    return out


def warm(sid):
    # Runs outside the timed region. Warming inside it charged each stream's warmup
    # to wall_s while its tokens stayed out of the numerator, understating every
    # cell by (reps+1)/reps.
    request((sid * 7919) % len(DOCS))


def one_cell():
    with concurrent.futures.ThreadPoolExecutor(max_workers=STREAMS) as pool:
        list(pool.map(warm, range(STREAMS)))
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=STREAMS) as pool:
        rows = sum(pool.map(stream, range(STREAMS)), [])
    wall = time.monotonic() - t0
    ok = [(r, p, s) for r, st, p, s in rows if st == 200 and "usage" in p]
    tokens = sum(p["usage"]["total_tokens"] for _, p, _ in ok)
    lat = sorted(s for _, _, s in ok)
    gate = {"rank_order_identical": None, "top_k_agreement": None,
            "max_logit_gap_delta": None,
            "rank_axis_note": REF_NOTE or "no successful responses in this cell"}
    counters, counters_note = read_plan_counters(COUNTERS_PATH)
    fast_path, fast_path_note = evaluate_fast_path(counters, len(ok))
    if REF is not None and ok:
        gate["rank_axis_note"] = ""
        want_all, agree, deltas = True, [], []
        for rot, p, _ in ok:
            # response `index` is an INPUT position; map back to the corpus doc it holds
            got = [((x["index"] + rot) % len(DOCS), x["relevance_score"])
                   for x in p["results"]]
            want = expected_order(rot)
            want_all = want_all and [d for d, _ in got] == want
            gd = dict(got)
            agree.append(len(set(gd) & set(want)) / float(TOP_N))
            deltas += [abs(logit(gd[d]) - logit(REF["by_doc"][d])) for d in set(gd) & set(want)]
        gate = {"rank_order_identical": bool(want_all),
                "top_k_agreement": round(sum(agree) / len(agree), 6),
                "max_logit_gap_delta": round(max(deltas), 6) if deltas else None}
    cell = {
        "cell": CELL, "model": MODEL, "base": BASE, "flags": FLAGS,
        "streams": STREAMS, "reps_per_stream": REPS, "expected_requests": STREAMS * REPS,
        "ok_requests": len(ok), "measured": len(ok) == STREAMS * REPS,
        "wall_s": round(wall, 3),
        "tok_s": round(tokens / wall, 1) if wall > 0 else None,
        "docs_s": round(len(ok) * len(DOCS) / wall, 2),
        "req_per_s": round(len(ok) / wall, 3),
        "tokens_total": tokens,
        "p50_ms": round(statistics.median(lat) * 1000, 1) if lat else None,
        "p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))] * 1000, 1) if lat else None,
        "max_ms": round(lat[-1] * 1000, 1) if lat else None,
        "errors": sorted({str(p.get("error"))[:120] for _, st, p, _ in rows if st != 200}),
        "plan_counters": counters,
        "fast_path": fast_path,
        "fast_path_note": fast_path_note or counters_note,
        **gate,
    }
    return cell


def main():
    require_config()
    cells = []
    for _ in range(REPEATS):
        cells.append(one_cell())
        time.sleep(1.0)
    summary = summarize(cells)
    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "repeats_detail"}))


if __name__ == "__main__":
    main()
