#!/usr/bin/env python3
"""Shape sweep — the second instrument: the pack row-count continuum.

The certified harness (`rerank_stream_bench.py`) reposts one 16-document corpus
forever, so every request carries the same 1641 rows and the hipBLASLt plan
cache is nailed on shape one. That instrument cannot see the axis the 128-row
ladder (`src/pack_plan.hpp:32 kRerankPackShapeStep`) and a generic plan DB exist
to serve. This one sweeps document counts, measures the row count each arm
actually dispatches, and times **first sight**: the first request that presents
a shape the server process has never resolved a plan for.

Three doors:

  shapes   offline table of docs -> rows -> padded shape, and whether the pinned
           plan DB covers it. No server, no GPU.
  run      sweep one endpoint, one cell per shape, JSON out. Verifies the arm
           against the server's own startup log before it times anything.
  compare  padded-vs-unpadded rank-order agreement between two `run` JSONs.

Arm verification is the point of the `run` door, not a nicety: `GUFO_HIPBLASLT_
PLAN_CACHE=""` loads the default plan cache anyway (`hipblaslt_gemm.hip:588-593`
resolves env-else-default, and `event=plan_cache disabled` is unreachable for
this server), so an arm that merely *believes* it disabled the DB prints a
number that belongs to a different arm. A cell whose log contradicts its arm is
VOID: no numbers, exit 2.

Rows come from the server, never from an assumption: `rows=` on the telemetry
line is the dispatched GEMM batch, and `usage.total_tokens` is the real row
count (one row per token). The ladder step is a copy of the C++ constant, pinned
by a test against `src/pack_plan.hpp`; the constant itself is the source.

env/flags: --base --model --corpus --docs --requests --warmup --out --arm
           --server-log --expect-plan-cache --rows-per-doc
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Ladder step and row ceiling. Single source: kRerankPackShapeStep and
#: kRerankPackMaxRows in src/pack_plan.hpp (test-pinned; do not fork a decision).
SHAPE_STEP = 128
PACK_MAX_ROWS = 16384

#: Batches in the pinned tuned DB (W4 owns this set; 8205 escaped the ladder and
#: is in the DB as its real row count).
DB_BATCHES = (1664, 3328, 4992, 6656, 8205)

#: Certified corpus row density: 1641 rows over 16 documents. Offline prediction
#: only — `run` measures rows from the server and ignores this.
ROWS_PER_DOC = 1641 / 16.0

INSTRUCTION = ("Given a web search query, retrieve relevant passages that answer "
               "the query")
TIMEOUT = int(os.environ.get("TIMEOUT", "300"))

TELEMETRY_KEYS = ("dispatches", "rows", "m", "k", "resolutions", "shape_reuses",
                  "cache_hits", "refusals")


def quantized_pack_rows(rows, limit, step=SHAPE_STEP, max_rows=PACK_MAX_ROWS):
    """Python replica of QuantizedPackRows (src/pack_plan.cpp:18-28).

    Rows rounded up to the ladder, or the real rows when the ladder would cross
    the row budget — the fused-forward budget is a ceiling, so 8205 stays 8205.
    """
    if rows == 0:
        return 0
    ceiling = limit if limit < max_rows else max_rows
    rounded = ((rows + step - 1) // step) * step
    return rows if rounded > ceiling else rounded


def docs_for(corpus_docs, n):
    """First n documents in corpus order; above the corpus size the same bytes
    cycle, because the certified corpus holds 16 documents and the sweep needs
    24 and 40 to reach the upper rungs."""
    if not corpus_docs:
        return []
    return [corpus_docs[i % len(corpus_docs)] for i in range(n)]


def parse_plan_cache_event(text):
    """The last `event=plan_cache ...` startup line, or None when the log has none.

    States are the server's own (hipblaslt_plan_database.cpp:355-399): `loaded`,
    `missing`, `disabled`, `rejected`. For this server `disabled` is unreachable
    — env-empty resolves to the default path — so a no-DB arm must see `missing`.
    """
    hits = re.findall(r"event=plan_cache\s+(\w+)(.*)", text)
    if not hits:
        return None
    state, rest = hits[-1]
    event = {"state": state}
    for key in ("path", "status", "hint", "file_key", "box_key"):
        found = re.search(r"\b%s=(\"[^\"]*\"|\S+)" % key, rest)
        if found:
            event[key] = found.group(1).strip('"')
    records = re.search(r"\brecords=(\d+)", rest)
    if records:
        event["records"] = int(records.group(1))
    return event


def verify_arm(expected, event):
    """(ok, note): does the server's own startup log support the arm being run?"""
    if event is None:
        return False, ("requested arm=%s but the server log holds no event=plan_cache "
                       "line, so the arm is unverifiable" % expected)
    if event["state"] != expected:
        return False, ("requested arm=%s but the server logged %s (%s)"
                       % (expected, event["state"], event.get("path", "no path")))
    if expected == "loaded" and not event.get("records"):
        return False, ("requested arm=loaded but the log reports no records "
                       "(%s), so no tuned plan can be served" % event.get("path"))
    return True, ""


def parse_telemetry(text):
    """Cumulative hipBLASLt counters from a server-log excerpt.

    The server logs `plan telemetry dispatches=N rows=R m=M k=K resolutions=..
    shape_reuses=.. cache_hits=.. refusals=..` every 252 dispatches, one forward
    (hipblaslt_gemm.hip:751), so the last line is the cumulative snapshot and
    `rows_seen` is every batch it dispatched since start. A key that never
    appears is None: absence is the evidence that the fast path never ran.
    """
    got = {}
    for key in TELEMETRY_KEYS:
        hits = re.findall(r"\b%s=(\d+)" % key, text)
        got[key] = int(hits[-1]) if hits else None
    got["rows_seen"] = [int(v) for v in re.findall(r"\brows=(\d+)", text)]
    hits = re.findall(r'"planCacheHit":(true|false)', text)
    got["plan_cache_hit_last"] = hits[-1] == "true" if hits else None
    got["dispatch_batches"] = [int(v) for v in
                               re.findall(r'"batchSize":(\d+)', text)]
    return got


def first_sight(samples):
    """Cold-shape cost, isolated from steady-state latency.

    A request that moved the `resolutions` counter paid a Tensile algorithm
    search — that is the penalty the ladder and a covering plan DB exist to
    remove — so the first such request is the first-sight sample and the
    requests after it are the warm baseline. Every number is None when it was
    not measured; an unmeasured penalty is never reported as 0 ms.
    """
    ok = [s for s in samples if s["ok"]]
    cold = next((i for i, s in enumerate(ok) if s["resolutions_delta"] > 0), None)
    warm = ok[cold + 1:] if cold is not None else ok[1:] if ok else []
    warm_med = round(statistics.median([s["ms"] for s in warm]), 1) if warm else None
    first_ms = round(ok[cold]["ms"], 1) if cold is not None else (
        round(ok[0]["ms"], 1) if ok else None)
    penalty = (round(first_ms - warm_med, 1)
               if cold is not None and warm_med is not None else None)
    return {
        "first_sight_ms": first_ms,
        "warm_median_ms": warm_med,
        "first_sight_penalty_ms": penalty,
        "paid_plan_resolution": cold is not None,
    }


def rank_agreement(padded_order, unpadded_order):
    """Tri-state rank verdict: True, False, or None when a side is missing.

    Justification for comparing build-vs-build instead of against the pinned
    reference: padding appends rows after the real ones, and `answer_row` plus
    the scatter stay on the real rows (src/hip/runner.cpp:480-484), so a padded
    row cannot reach a score. Agreement is therefore a property of the two
    builds on the same bytes, and needs no new capture.
    """
    if not padded_order or not unpadded_order:
        return None
    return list(padded_order) == list(unpadded_order)


def compare_runs(a, b):
    """Per-shape rank agreement between two `run` JSONs, folded to one verdict."""
    shapes_a = a.get("shapes") or {}
    shapes_b = b.get("shapes") or {}
    keys = sorted(set(shapes_a) | set(shapes_b), key=lambda k: int(k))
    per_shape = {key: rank_agreement(shapes_a.get(key, {}).get("rank_vector"),
                                     shapes_b.get(key, {}).get("rank_vector"))
                 for key in keys}
    verdicts = list(per_shape.values())
    if any(v is False for v in verdicts):
        overall = False
    elif not verdicts or any(v is None for v in verdicts):
        overall = None
    else:
        overall = True
    return {
        "arms": [a.get("arm"), b.get("arm")],
        "agreement_by_shape": per_shape,
        "shapes_compared": sum(1 for v in verdicts if v is not None),
        "shapes_unmeasured": sum(1 for v in verdicts if v is None),
        "all_agree": overall,
    }


def read_log(path):
    """Server-log excerpt; None when there is no log to verify an arm against."""
    if not path:
        return None
    try:
        with open(path, errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def post(base, body):
    req = urllib.request.Request(base + "/v1/rerank", data=json.dumps(body).encode(),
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


def sample_shape(base, model, query, docs, top_n, requests, server_log):
    """One cell: `requests` requests at one document count, rows measured per request.

    Counter deltas come from the server log before and after each request, so a
    request that triggered a plan resolution is identifiable rather than being
    averaged into the steady state.
    """
    samples = []
    for _ in range(requests):
        before = parse_telemetry(read_log(server_log) or "")
        status, payload, secs = post(base, {"model": model, "query": query,
                                           "documents": docs, "top_n": top_n,
                                           "instruction": INSTRUCTION})
        after = parse_telemetry(read_log(server_log) or "")
        ok = status == 200 and "usage" in payload
        before_res = before["resolutions"] or 0
        after_res = after["resolutions"] or 0
        samples.append({
            "ok": ok,
            "ms": round(secs * 1000, 1),
            "tokens": payload.get("usage", {}).get("total_tokens", 0) if ok else 0,
            "resolutions_delta": after_res - before_res,
            "dispatched_rows": after["rows"],
            "status": status,
            "error": None if ok else str(payload.get("error"))[:200],
            "rank_vector": [r["index"] for r in payload["results"]] if ok else None,
        })
    return samples


def summarize_cell(docs_n, docs, samples, server_log):
    ok = [s for s in samples if s["ok"]]
    tokens = sum(s["tokens"] for s in ok)
    seconds = sum(s["ms"] for s in ok) / 1000.0
    dispatched = [s["dispatched_rows"] for s in ok if s["dispatched_rows"]]
    # Rows are measured, never assumed: the telemetry `rows=` is the dispatched
    # (possibly padded) batch; usage.total_tokens is the real row count.
    measured = dispatched[-1] if dispatched else (ok[-1]["tokens"] if ok else None)
    real_rows = ok[-1]["tokens"] if ok else None
    return {
        "docs": docs_n,
        "measured_rows": measured,
        "rows_source": "telemetry rows=" if dispatched else "usage.total_tokens",
        "real_rows": real_rows,
        "padded_rows": quantized_pack_rows(real_rows, PACK_MAX_ROWS)
        if real_rows else None,
        "in_pinned_db": measured in DB_BATCHES if measured else None,
        "requests": len(samples),
        "ok_requests": len(ok),
        "median_tok_s": round(tokens / seconds, 1) if seconds > 0 else None,
        "min_tok_s": round(min(s["tokens"] / (s["ms"] / 1000.0) for s in ok), 1)
        if ok else None,
        "max_tok_s": round(max(s["tokens"] / (s["ms"] / 1000.0) for s in ok), 1)
        if ok else None,
        "spread_pct": round((max(s["ms"] for s in ok) - min(s["ms"] for s in ok))
                            / statistics.median([s["ms"] for s in ok]) * 100, 1)
        if ok else None,
        "rank_vector": ok[-1]["rank_vector"] if ok else None,
        "errors": sorted({s["error"] for s in samples if s["error"]}),
        **first_sight(samples),
    }


def cmd_shapes(args):
    corpus = json.load(open(args.corpus))
    table = []
    for n in parse_docs(args.docs):
        est = int(round(n * args.rows_per_doc))
        padded = quantized_pack_rows(est, PACK_MAX_ROWS)
        rounded_up = ((est + SHAPE_STEP - 1) // SHAPE_STEP) * SHAPE_STEP
        table.append({"docs": n, "predicted_rows": est, "padded_rows": padded,
                      "escaped_ladder": rounded_up > PACK_MAX_ROWS,
                      "in_pinned_db": padded in DB_BATCHES,
                      "first_sight_candidate": padded not in DB_BATCHES})
    json.dump({"step": SHAPE_STEP, "ceiling": PACK_MAX_ROWS,
               "pinned_db_batches": list(DB_BATCHES), "shapes": table},
              sys.stdout, indent=1)
    print()
    return 0


def parse_docs(text):
    return sorted({int(v) for v in text.split(",") if v.strip()})


def void_cell(out_path, out, note):
    """Write the voided cell and return the exit code that says so: an arm that
    cannot be verified produces no numbers, never a number from another arm."""
    out.update({"arm_contradiction": True, "arm_note": note, "shapes": {}})
    json.dump(out, open(out_path, "w"), indent=1)
    print(note, file=sys.stderr)
    return 2


def cmd_run(args):
    missing = [flag for flag, value in (("--base", args.base), ("--out", args.out))
               if not value]
    if missing:
        sys.exit("run requires %s" % " ".join(missing))
    corpus = json.load(open(args.corpus))
    out = {"arm": args.arm, "base": args.base, "model": args.model,
           "corpus_sha256": hashlib.sha256(open(args.corpus, "rb").read()).hexdigest()}
    if args.expect_plan_cache:
        log = read_log(args.server_log)
        if log is None:
            note = ("arm=%s unverifiable: --server-log %s is unreadable or unset, so "
                    "no event=plan_cache line could be read"
                    % (args.expect_plan_cache, args.server_log or "(unset)"))
            sys.exit(void_cell(args.out, out, note))
        ok, note = verify_arm(args.expect_plan_cache, parse_plan_cache_event(log))
        out["plan_cache_event"] = parse_plan_cache_event(log)
        if not ok:
            sys.exit(void_cell(args.out, out, note))
        out["arm_contradiction"] = False
        out["arm_note"] = ""
    else:
        out["arm_contradiction"] = False
        out["arm_note"] = "no --expect-plan-cache given: the arm is unverified"
    shapes = {}
    for n in parse_docs(args.docs):
        docs = docs_for(corpus["documents"], n)
        samples = sample_shape(args.base, args.model, corpus["query"], docs,
                               corpus["top_n"], args.requests, args.server_log)
        cell = summarize_cell(n, docs, samples, args.server_log)
        cell["warmup_requests"] = args.warmup
        if args.warmup:
            cell["first_sight_ms"] = None
            cell["first_sight_penalty_ms"] = None
            cell["first_sight_note"] = ("%d warmup request(s) ran first, so no request "
                                        "presented an unseen shape" % args.warmup)
        # Keyed on the request's real rows, not the dispatched batch: a padded arm
        # and an unpadded arm dispatch different batches for the same request, and
        # `compare` exists to line those two builds up against each other.
        key = str(cell["real_rows"] or cell["measured_rows"])
        shapes[key] = cell
    out["shapes"] = shapes
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "shapes"}))
    return 0


def cmd_compare(args):
    with open(args.a) as fh:
        a = json.load(fh)
    with open(args.b) as fh:
        b = json.load(fh)
    result = compare_runs(a, b)
    json.dump(result, sys.stdout, indent=1)
    print()
    return 1 if result["all_agree"] is False else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bench_shape_sweep.py")
    sub = parser.add_subparsers(dest="command", required=True)

    shapes = sub.add_parser("shapes", help="offline docs -> rows -> ladder table")
    shapes.add_argument("--corpus", default=os.path.join(REPO, "bench",
                                                         "rerank_corpus.json"))
    shapes.add_argument("--docs", default="1,2,3,8,16,24,32,40,48,64,80")
    shapes.add_argument("--rows-per-doc", type=float, default=ROWS_PER_DOC)
    shapes.set_defaults(func=cmd_shapes)

    run = sub.add_parser("run", help="sweep one endpoint")
    run.add_argument("--base", default="")
    run.add_argument("--model", default="qwen3-reranker-4b")
    run.add_argument("--corpus", default=os.path.join(REPO, "bench",
                                                     "rerank_corpus.json"))
    run.add_argument("--docs", default="16")
    run.add_argument("--requests", type=int, default=5)
    run.add_argument("--warmup", type=int, default=0,
                     help="warm up before timing; voids the first-sight number")
    run.add_argument("--out", default="")
    run.add_argument("--arm", default="")
    run.add_argument("--server-log", default="",
                     help="server log (or journalctl excerpt) for arm verification")
    run.add_argument("--expect-plan-cache", default="",
                     choices=["", "loaded", "missing", "rejected", "disabled"],
                     help="the state the server's own startup line must show for this "
                          "arm. A no-DB arm is `missing` (the plans.bin moved away), "
                          "never `disabled`: hipblaslt_gemm.hip:588-593 resolves the "
                          "path as env-value-else-default, so `disabled` is unreachable "
                          "on this server and is accepted only for builds that can log "
                          "it. Omitting the flag leaves the arm unverified.")
    run.set_defaults(func=cmd_run)

    compare = sub.add_parser("compare", help="rank agreement between two run JSONs")
    compare.add_argument("a")
    compare.add_argument("b")
    compare.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
