#!/usr/bin/env python3
"""Gate an engine's served scores against the fp32 golden set.

Engine scores (sigmoid outputs) are mapped back to margins with the logit so
the comparison is linear and tail-safe. Reports mean/p99/max |delta margin|,
rank flips under the gap rule (a flip is allowed only inside a band where the
fp32 margins differ by less than --gap), Spearman rho, and top-1.

The numerics tolerances apply to the decision zone only: documents whose
fp32 |margin| is within --band. Past it a served score carries so few
significant digits that the margin it implies is uncertain by more than any
absolute tolerance, so those documents are reported separately under
saturated_delta_* and stay out of mean/p99/max and the verdict. Use
--band 999 for the absolute gate over every document. The scale-free checks
(gap rule, Spearman, top-1) always run over every document, and every output
stamps docs_in_band / docs_saturated so a narrowed gate is visible.

  python3 tools/compare_ref.py --goldens goldens/rerank_corpus_fp32.json \
    --engine scores.json --label gufo-4b --gap 0.15

scores.json is [[index, score], ...] — the shape tools/collect scores emit.
"""
import argparse, json, math, sys


def logit(p):
    p = min(max(p, 1e-15), 1 - 1e-15)
    return math.log(p / (1.0 - p))


def spearman(a, b):
    n = len(a)
    d2 = sum((a[i] - b[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def rank(vals):
    return {k: r for r, (k, _v) in enumerate(sorted(vals.items(), key=lambda kv: -kv[1]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--label", default="engine")
    ap.add_argument("--gap", type=float, default=0.15)
    ap.add_argument("--frame", default="margin_chat_frame")
    ap.add_argument("--band", type=float, default=7.0,
                    help="tolerances apply to docs with golden |margin| <= band")
    a = ap.parse_args()

    g = json.load(open(a.goldens))
    gm = {r["index"]: r[a.frame] for r in g["results"]}
    scores = json.load(open(a.engine))
    if scores and isinstance(scores[0], list) and isinstance(scores[0][0], list):
        scores = scores[0]
    em = {int(i): logit(float(s)) for i, s in scores}
    docs = sorted(set(gm) & set(em))
    if len(docs) != len(gm) or len(docs) != len(em):
        raise SystemExit(f"index coverage: goldens {len(gm)} engine {len(em)} "
                         f"intersect {len(docs)}")
    gated = [d for d in docs if abs(gm[d]) <= a.band]
    sat_deltas = sorted(abs(em[d] - gm[d]) for d in docs if abs(gm[d]) > a.band)
    deltas = sorted(abs(em[d] - gm[d]) for d in gated)
    flips = []
    for i, x in enumerate(docs):
        for y in docs[i + 1:]:
            if (gm[x] > gm[y]) != (em[x] > em[y]) and abs(gm[x] - gm[y]) >= a.gap:
                flips.append((x, y, round(abs(gm[x] - gm[y]), 4)))
    n = len(docs)
    rk_e, rk_g = rank({d: em[d] for d in docs}), rank({d: gm[d] for d in docs})
    rho = spearman([rk_e[d] for d in docs], [rk_g[d] for d in docs])
    top1 = max(em, key=em.get) == max(gm, key=gm.get)
    ng = len(gated)
    p99 = deltas[min(ng - 1, int(round(0.99 * (ng - 1))))] if ng else float("nan")
    mean = sum(deltas) / ng if ng else float("nan")
    passed = (ng > 0 and deltas[-1] <= 0.15 and mean <= 0.030 and p99 <= 0.10
              and not flips and top1)
    print(json.dumps({
        "label": a.label, "docs": n, "frame": a.frame, "band": a.band,
        "docs_in_band": ng, "docs_saturated": n - ng,
        "margin_delta_mean": round(mean, 4),
        "margin_delta_p99": round(p99, 4),
        "margin_delta_max": round(deltas[-1], 4) if ng else None,
        "saturated_delta_mean": round(sum(sat_deltas) / len(sat_deltas), 4) if sat_deltas else None,
        "saturated_delta_max": round(sat_deltas[-1], 4) if sat_deltas else None,
        "gap_rule_flips": len(flips), "flips_detail": flips,
        "spearman": round(rho, 4), "top1_equal": top1,
        "tolerances": {"hard_max": 0.15, "mean": 0.030, "p99": 0.10, "gap_band": a.gap},
        "verdict": "PASS" if passed else "FAIL",
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
