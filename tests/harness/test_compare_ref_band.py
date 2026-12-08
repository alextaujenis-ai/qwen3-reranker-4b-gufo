#!/usr/bin/env python3
"""Tests for the decision-band gate in tools/compare_ref.py.

The certified rerank corpus is saturated: 10 of 16 fp32 goldens sit past
|margin| = 7, where a served score like 3e-06 carries one significant digit
and the margin it implies is uncertain by hundreds of basis points. An
absolute margin tolerance over those docs gates the capture's precision, not
the engine's numerics, so the tolerances apply inside the decision band
(golden |margin| <= --band) and the saturated docs are reported separately.

Scale-free checks never band: the gap rule, Spearman, and top-1 run on every
doc, so dropping the saturated tail cannot hide a ranking defect.

Run: python3 -m unittest discover -s tests/harness -t . -v
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "compare_ref.py")

GOLDEN_MARGINS = {0: -13.19, 1: -4.60, 2: 6.68, 3: 0.81, 4: -7.17, 5: -4.42}
BAND = 7.0


def sigmoid(m):
    return 1.0 / (1.0 + math.exp(-m))


def write_json(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f)


def run_gate(goldens, engine, extra=()):
    with tempfile.TemporaryDirectory() as d:
        gp = os.path.join(d, "g.json")
        ep = os.path.join(d, "e.json")
        write_json(gp, {"results": [{"index": i, "margin_chat_frame": m,
                                    "margin_hf_canonical": m} for i, m in goldens.items()]})
        write_json(ep, [[i, s] for i, s in sorted(engine.items())])
        proc = subprocess.run(
            [sys.executable, TOOL, "--goldens", gp, "--engine", ep,
             "--label", "tst", "--band", str(BAND)] + list(extra),
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(proc.stderr.strip() or proc.stdout.strip())
        return json.loads(proc.stdout)


def engine_from(margins):
    return {i: sigmoid(m) for i, m in margins.items()}


class TestBandGate(unittest.TestCase):
    def test_perfect_engine_passes(self):
        v = run_gate(GOLDEN_MARGINS, engine_from(GOLDEN_MARGINS))
        self.assertEqual(v["verdict"], "PASS")
        self.assertEqual(v["docs"], len(GOLDEN_MARGINS))

    def test_saturated_docs_excluded_from_verdict(self):
        # Exact inside the band, badly off outside it: PASS, and the tail is
        # reported rather than counted.
        served = dict(GOLDEN_MARGINS)
        served[0] = GOLDEN_MARGINS[0] + 2.0     # |golden| 13.19 -> saturated
        served[4] = GOLDEN_MARGINS[4] - 1.2     # |golden|  7.17 -> saturated
        v = run_gate(GOLDEN_MARGINS, engine_from(served))
        self.assertEqual(v["verdict"], "PASS")
        self.assertEqual(v["docs_in_band"], 4)
        self.assertEqual(v["docs_saturated"], 2)
        self.assertAlmostEqual(v["margin_delta_max"], 0.0, places=9)
        self.assertGreater(v["saturated_delta_max"], 1.0)

    def test_in_band_breach_fails(self):
        served = dict(GOLDEN_MARGINS)
        served[1] = GOLDEN_MARGINS[1] + 0.20    # inside the band, over hard max
        v = run_gate(GOLDEN_MARGINS, engine_from(served))
        self.assertEqual(v["verdict"], "FAIL")
        self.assertGreater(v["margin_delta_max"], 0.15)

    def test_in_band_mean_breach_fails(self):
        served = dict(GOLDEN_MARGINS)
        for i in (1, 2, 3, 5):                  # each under hard max, mean over
            served[i] = GOLDEN_MARGINS[i] + 0.10
        v = run_gate(GOLDEN_MARGINS, engine_from(served))
        self.assertEqual(v["verdict"], "FAIL")
        self.assertLessEqual(v["margin_delta_max"], 0.15)
        self.assertGreater(v["margin_delta_mean"], 0.030)

    def test_band_999_is_the_absolute_gate(self):
        served = dict(GOLDEN_MARGINS)
        served[0] = GOLDEN_MARGINS[0] + 2.0
        loose = run_gate(GOLDEN_MARGINS, engine_from(served))
        strict = run_gate(GOLDEN_MARGINS, engine_from(served), ["--band", "999"])
        self.assertEqual(loose["verdict"], "PASS")
        self.assertEqual(strict["verdict"], "FAIL")
        self.assertEqual(strict["docs_in_band"], len(GOLDEN_MARGINS))

    def test_gap_rule_flip_outside_band_still_fails(self):
        # A wide-margin pair of saturated docs inverted by the engine is a rank
        # defect even when the in-band numerics are exact.
        served = engine_from(GOLDEN_MARGINS)
        served[0], served[4] = served[4], served[0]
        v = run_gate(GOLDEN_MARGINS, served)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertEqual(v["margin_delta_max"], 0.0)
        self.assertEqual(v["gap_rule_flips"], 1)

    def test_repeated_run_shape_is_accepted(self):
        # Collect sometimes emits one entry per measured run; the first run gates.
        served = engine_from(GOLDEN_MARGINS)
        with tempfile.TemporaryDirectory() as d:
            gp = os.path.join(d, "g.json")
            ep = os.path.join(d, "e.json")
            write_json(gp, {"results": [{"index": i, "margin_chat_frame": m}
                                        for i, m in GOLDEN_MARGINS.items()]})
            run = [[i, s] for i, s in sorted(served.items())]
            write_json(ep, [run, run])
            proc = subprocess.run([sys.executable, TOOL, "--goldens", gp, "--engine", ep,
                                   "--label", "tst", "--band", str(BAND)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["verdict"], "PASS")

    def test_partial_engine_reply_is_refused(self):
        served = engine_from(GOLDEN_MARGINS)
        served.pop(2)
        with self.assertRaises(AssertionError) as ctx:
            run_gate(GOLDEN_MARGINS, served)
        self.assertIn("index coverage", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
