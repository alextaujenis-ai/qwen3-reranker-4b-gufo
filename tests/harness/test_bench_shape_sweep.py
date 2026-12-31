#!/usr/bin/env python3
"""Tests for the shape-sweep instrument (the second bench).

The certified harness reposts one corpus forever, so its pack row count never
changes and the plan cache is nailed on shape one. This instrument sweeps the
row-count continuum and measures what that harness structurally cannot: the
first-sight penalty of a shape a server process has never resolved a plan for.

Nothing here needs a GPU: the server is a stub HTTP server and the server log is
a file we write. The gate this protects: a cell whose server log contradicts the
arm it claims is VOID, never a number - the W4 wave lost three cells to
`GUFO_HIPBLASLT_PLAN_CACHE=""` loading the default plan cache anyway.

Run: python3 -m unittest discover -s tests/harness -t . -v
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import bench_shape_sweep as sweep  # noqa: E402  (import must not run the sweep)

CORPUS_PATH = os.path.join(REPO, "bench", "rerank_corpus.json")
with open(CORPUS_PATH) as _fh:
    CORPUS = json.load(_fh)

LOADED_LOG = ("[info] hipblaslt: event=plan_cache loaded "
              "path=/opt/gufo/tuning/plans.bin records=25 workspace_mib=64\n")
MISSING_LOG = ('[warning] hipblaslt: event=plan_cache missing path=/x/plans.bin '
               'hint="run: tune-plan-cache.sh --out /x/plans.bin"\n')
DISABLED_LOG = ('[warning] hipblaslt: event=plan_cache disabled hint="run: '
                'tune-plan-cache.sh --out /opt/gufo/tuning/plans.bin"\n')
REJECTED_LOG = ('[warning] hipblaslt: event=plan_cache rejected path=/x/plans.bin '
                'status=incompatible error="box key mismatch" file_key=a box_key=b\n')


def telemetry(dispatches, rows, resolutions, cache_hits, plan_cache_hit=True,
              shape_reuses=0, refusals=0, m=1024, k=2560):
    return ("[info] hipblaslt: plan telemetry dispatches=%d rows=%d m=%d k=%d "
            "resolutions=%d shape_reuses=%d cache_hits=%d refusals=%d\n"
            % (dispatches, rows, m, k, resolutions, shape_reuses, cache_hits, refusals))


def write(path, text):
    with open(path, "w") as fh:
        fh.write(text)
    return path


class QuantizedPackRows(unittest.TestCase):
    """Python replica of QuantizedPackRows (src/pack_plan.cpp:18-28)."""

    def test_rounds_up_a_step(self):
        self.assertEqual(sweep.quantized_pack_rows(1641, 8192), 1664)

    def test_exact_rung_is_unchanged(self):
        self.assertEqual(sweep.quantized_pack_rows(1664, 8192), 1664)

    def test_escaping_rows_above_ceiling_stay_real(self):
        # 8205 -> 8320 > 8192, so the real row count is returned: R8x is
        # unpadded in BOTH arms and is the ladder's control cell.
        self.assertEqual(sweep.quantized_pack_rows(8205, 8192), 8205)

    def test_zero_rows_is_not_a_forward(self):
        self.assertEqual(sweep.quantized_pack_rows(0, 8192), 0)

    def test_tighter_limit_makes_it_escape(self):
        self.assertEqual(sweep.quantized_pack_rows(8000, 8001), 8000)

    def test_a_limit_sitting_on_the_rung_rounds_to_it(self):
        # Ceiling 8064 is a rung, so the pack fits it: the C++ escapes only when
        # the rounded count is strictly above the ceiling (pack_plan.cpp:27).
        self.assertEqual(sweep.quantized_pack_rows(8000, 8064), 8064)

    def test_idempotent_and_monotonic(self):
        for rows in (1, 127, 128, 129, 1000, 8192):
            once = sweep.quantized_pack_rows(rows, 8192)
            self.assertEqual(sweep.quantized_pack_rows(once, 8192), once)
        self.assertLessEqual(sweep.quantized_pack_rows(129, 8192),
                             sweep.quantized_pack_rows(130, 8192))

    def test_step_is_pinned_to_the_compile_time_constant(self):
        """One source of the step: kRerankPackShapeStep in the extension header."""
        hpp = os.path.join(REPO, "src", "pack_plan.hpp")
        with open(hpp) as fh:
            text = fh.read()
        self.assertIn("kRerankPackShapeStep = %d" % sweep.SHAPE_STEP, text)
        self.assertIn("kRerankPackMaxRows = %d" % sweep.PACK_MAX_ROWS, text)

    def test_pinned_db_batches_are_the_step128_ladder(self):
        # W4 owns this set; the assertion catches a silent drift between the DB
        # that ships and the shapes this sweep believes it covers.
        self.assertEqual(sweep.DB_BATCHES, (1664, 3328, 4992, 6656, 8205))
        self.assertEqual([sweep.quantized_pack_rows(b, 8192)
                          for b in (1641, 3282, 4923, 6564)],
                         [1664, 3328, 4992, 6656])


class DocsFor(unittest.TestCase):
    def test_truncates_in_order_below_corpus_size(self):
        self.assertEqual(sweep.docs_for(CORPUS["documents"], 3),
                         CORPUS["documents"][:3])

    def test_cycles_the_same_bytes_above_corpus_size(self):
        docs = sweep.docs_for(CORPUS["documents"], 24)
        self.assertEqual(len(docs), 24)
        self.assertEqual(docs[:16], CORPUS["documents"])
        self.assertEqual(docs[16:], CORPUS["documents"][:8])

    def test_zero_documents(self):
        self.assertEqual(sweep.docs_for(CORPUS["documents"], 0), [])


class ParsePlanCacheEvent(unittest.TestCase):
    def test_loaded_carries_the_record_count(self):
        event = sweep.parse_plan_cache_event(LOADED_LOG)
        self.assertEqual(event["state"], "loaded")
        self.assertEqual(event["records"], 25)
        self.assertEqual(event["path"], "/opt/gufo/tuning/plans.bin")

    def test_missing(self):
        self.assertEqual(sweep.parse_plan_cache_event(MISSING_LOG)["state"], "missing")

    def test_disabled(self):
        self.assertEqual(sweep.parse_plan_cache_event(DISABLED_LOG)["state"], "disabled")

    def test_rejected_is_its_own_state_not_missing(self):
        event = sweep.parse_plan_cache_event(REJECTED_LOG)
        self.assertEqual(event["state"], "rejected")
        self.assertEqual(event["status"], "incompatible")

    def test_last_startup_line_wins(self):
        event = sweep.parse_plan_cache_event(MISSING_LOG + LOADED_LOG)
        self.assertEqual(event["state"], "loaded")

    def test_absent_line_is_none(self):
        self.assertIsNone(sweep.parse_plan_cache_event("[info] serving :8080\n"))


class VerifyArm(unittest.TestCase):
    def test_matching_arm_is_ok(self):
        ok, note = sweep.verify_arm("loaded", sweep.parse_plan_cache_event(LOADED_LOG))
        self.assertTrue(ok)
        self.assertEqual(note, "")

    def test_empty_cache_env_that_loaded_the_default_is_caught(self):
        """The W4 failure class: GUFO_HIPBLASLT_PLAN_CACHE="" requested as
        'no DB', and the server logged a load of the default path."""
        ok, note = sweep.verify_arm("missing", sweep.parse_plan_cache_event(LOADED_LOG))
        self.assertFalse(ok)
        self.assertIn("requested arm=missing", note)
        self.assertIn("server logged loaded", note)

    def test_rejected_log_never_passes_a_loaded_arm(self):
        ok, _ = sweep.verify_arm("loaded", sweep.parse_plan_cache_event(REJECTED_LOG))
        self.assertFalse(ok)

    def test_no_event_line_is_not_verification(self):
        ok, note = sweep.verify_arm("loaded", sweep.parse_plan_cache_event(""))
        self.assertFalse(ok)
        self.assertIn("no event=plan_cache line", note)


class ParseTelemetry(unittest.TestCase):
    def test_counters_are_the_last_cumulative_snapshot(self):
        text = telemetry(252, 16, 5, 240) + telemetry(504, 24, 6, 495)
        got = sweep.parse_telemetry(text)
        self.assertEqual(got["dispatches"], 504)
        self.assertEqual(got["rows"], 24)
        self.assertEqual(got["resolutions"], 6)
        self.assertEqual(got["cache_hits"], 495)

    def test_rows_seen_lists_every_dispatched_shape(self):
        got = sweep.parse_telemetry(telemetry(252, 1664, 1, 251) +
                                    telemetry(504, 2560, 2, 500))
        self.assertEqual(got["rows_seen"], [1664, 2560])

    def test_missing_keys_are_none_not_zero(self):
        got = sweep.parse_telemetry("[info] nothing here\n")
        self.assertIsNone(got["dispatches"])
        self.assertIsNone(got["rows"])

    def test_plan_cache_hit_flag_parsed(self):
        line = ('{"event":"dispatch","kind":"hipblaslt","batchSize":1664,'
                '"planCacheHit":false,"planSource":"heuristics"}\n')
        got = sweep.parse_telemetry(line)
        self.assertIs(got["plan_cache_hit_last"], False)
        self.assertEqual(got["dispatch_batches"], [1664])


class FirstSight(unittest.TestCase):
    def test_resolution_during_the_first_request_is_the_penalty(self):
        samples = [
            {"ms": 4200.0, "ok": True, "resolutions_delta": 5, "tokens": 1641},
            {"ms": 620.0, "ok": True, "resolutions_delta": 0, "tokens": 1641},
            {"ms": 610.0, "ok": True, "resolutions_delta": 0, "tokens": 1641},
        ]
        got = sweep.first_sight(samples)
        self.assertEqual(got["first_sight_ms"], 4200.0)
        self.assertEqual(got["warm_median_ms"], 615.0)
        self.assertEqual(got["first_sight_penalty_ms"], 3585.0)
        self.assertTrue(got["paid_plan_resolution"])

    def test_no_resolution_means_no_measured_penalty(self):
        samples = [{"ms": 600.0, "ok": True, "resolutions_delta": 0, "tokens": 100},
                   {"ms": 605.0, "ok": True, "resolutions_delta": 0, "tokens": 100}]
        got = sweep.first_sight(samples)
        self.assertIsNone(got["first_sight_penalty_ms"])
        self.assertFalse(got["paid_plan_resolution"])

    def test_a_single_sample_cannot_separate_cold_from_warm(self):
        got = sweep.first_sight([{"ms": 900.0, "ok": True, "resolutions_delta": 1,
                                  "tokens": 100}])
        self.assertEqual(got["first_sight_ms"], 900.0)
        self.assertIsNone(got["warm_median_ms"])
        self.assertIsNone(got["first_sight_penalty_ms"])

    def test_nothing_measured_is_all_none_never_zero(self):
        got = sweep.first_sight([{"ms": 12.0, "ok": False, "resolutions_delta": 0,
                                  "tokens": 0}])
        self.assertIsNone(got["first_sight_ms"])
        self.assertIsNone(got["warm_median_ms"])


class RankComparator(unittest.TestCase):
    def test_same_order_is_true(self):
        self.assertIs(sweep.rank_agreement([3, 1, 0], [3, 1, 0]), True)

    def test_different_order_is_false(self):
        self.assertIs(sweep.rank_agreement([3, 1, 0], [1, 3, 0]), False)

    def test_missing_side_is_null_not_false(self):
        self.assertIsNone(sweep.rank_agreement([3, 1], None))

    def test_compare_reports_per_shape_and_folds(self):
        a = {"shapes": {"1664": {"rank_vector": [0, 1, 2]},
                        "2560": {"rank_vector": [0, 1, 2]}}}
        b = {"shapes": {"1664": {"rank_vector": [0, 1, 2]},
                        "2560": {"rank_vector": [2, 1, 0]}}}
        out = sweep.compare_runs(a, b)
        self.assertIs(out["agreement_by_shape"]["1664"], True)
        self.assertIs(out["agreement_by_shape"]["2560"], False)
        self.assertIs(out["all_agree"], False)

    def test_fold_is_null_when_no_shape_is_comparable(self):
        out = sweep.compare_runs({"shapes": {}}, {"shapes": {}})
        self.assertIsNone(out["all_agree"])


# ---------------------------------------------------------------- stub server

RERANK_SCORES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05,
                 0.04, 0.03, 0.02, 0.015, 0.01, 0.005]


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = len(body["documents"])
        with open(self.server.state_path) as fh:
            state = json.load(fh)
        state["requests"].append({"n": n, "docs": body["documents"]})
        write(self.server.state_path, json.dumps(state))
        results = [{"index": i, "relevance_score": RERANK_SCORES[i % len(RERANK_SCORES)]}
                   for i in range(n)][:body.get("top_n", n)]
        payload = {"results": results, "usage": {"total_tokens": 103 * n}}
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def stub_server():
    state = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    write(state.name, json.dumps({"requests": []}))
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    httpd.state_path = state.name
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, state.name


class CommandLine(unittest.TestCase):
    """Feature rung: the CLI is the only door into the instrument."""

    def run_cli(self, *argv):
        env = dict(os.environ)
        proc = subprocess.run([sys.executable, os.path.join(REPO, "tools",
                                                            "bench_shape_sweep.py")]
                              + list(argv), capture_output=True, text=True,
                              env=env, timeout=120)
        return proc

    def test_shapes_lists_padded_and_off_rung_cells(self):
        proc = self.run_cli("shapes", "--corpus", CORPUS_PATH,
                            "--docs", "16,24,80,159,160")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(proc.stdout)
        by_docs = {r["docs"]: r for r in rows["shapes"]}
        self.assertEqual(by_docs[16]["padded_rows"], 1664)
        self.assertTrue(by_docs[16]["in_pinned_db"])
        self.assertEqual(by_docs[24]["padded_rows"], 2560)
        self.assertFalse(by_docs[24]["in_pinned_db"])
        # 8205 rows rounds to the 8320 rung and stays on the ladder; at the
        # 16384 ceiling, docs=159 (16307 rows) lands exactly on the top rung
        # and docs=160 (16410 rows, rounding to 16512 past the ceiling) is
        # the off-rung control cell.
        self.assertEqual(by_docs[80]["padded_rows"], 8320)
        self.assertFalse(by_docs[80]["escaped_ladder"])
        self.assertEqual(by_docs[159]["padded_rows"], 16384)
        self.assertFalse(by_docs[159]["escaped_ladder"])
        self.assertEqual(by_docs[160]["padded_rows"], 16410)
        self.assertTrue(by_docs[160]["escaped_ladder"])

    def test_run_records_measured_rows_and_rank_vector(self):
        httpd, state_path = stub_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                log = write(os.path.join(tmp, "srv.log"), LOADED_LOG +
                            telemetry(252, 206, 1, 251))
                out = os.path.join(tmp, "out.json")
                proc = self.run_cli("run", "--base", "http://127.0.0.1:%d" %
                                    httpd.server_address[1], "--docs", "2",
                                    "--requests", "2", "--server-log", log,
                                    "--expect-plan-cache", "loaded", "--arm",
                                    "ladder", "--out", out)
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                got = json.load(open(out))
                self.assertEqual(got["arm"], "ladder")
                cell = got["shapes"]["206"]
                self.assertEqual(cell["requests"], 2)
                self.assertEqual(cell["measured_rows"], 206)
                self.assertEqual(cell["padded_rows"], 256)
                self.assertIsNotNone(cell["median_tok_s"])
                self.assertEqual(cell["rank_vector"], [0, 1])
                self.assertIsNone(cell["first_sight_penalty_ms"])
                served = json.load(open(state_path))["requests"]
                self.assertEqual([r["n"] for r in served], [2, 2])
        finally:
            httpd.shutdown()

    def test_run_fails_the_cell_when_the_log_contradicts_the_arm(self):
        httpd, _ = stub_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                log = write(os.path.join(tmp, "srv.log"), LOADED_LOG)
                out = os.path.join(tmp, "out.json")
                proc = self.run_cli("run", "--base", "http://127.0.0.1:%d" %
                                    httpd.server_address[1], "--docs", "2",
                                    "--requests", "1", "--server-log", log,
                                    "--expect-plan-cache", "missing", "--arm",
                                    "no-db", "--out", out)
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                got = json.load(open(out))
                self.assertTrue(got["arm_contradiction"])
                self.assertIn("requested arm=missing", got["arm_note"])
                self.assertEqual(got["shapes"], {})
        finally:
            httpd.shutdown()

    def test_run_without_a_log_is_an_unverified_arm_not_a_pass(self):
        httpd, _ = stub_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "out.json")
                proc = self.run_cli("run", "--base", "http://127.0.0.1:%d" %
                                    httpd.server_address[1], "--docs", "2",
                                    "--requests", "1", "--expect-plan-cache",
                                    "loaded", "--out", out)
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                self.assertIn("unreadable", json.load(open(out))["arm_note"])
        finally:
            httpd.shutdown()

    def test_compare_reads_two_run_jsons_through_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.json")
            b = os.path.join(tmp, "b.json")
            write(a, json.dumps({"arm": "ladder", "shapes": {"1664": {"rank_vector": [1, 0]}}}))
            write(b, json.dumps({"arm": "no-db", "shapes": {"1664": {"rank_vector": [1, 0]}}}))
            proc = self.run_cli("compare", a, b)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            got = json.loads(proc.stdout)
            self.assertIs(got["all_agree"], True)

    def test_compare_agrees_across_arms_that_dispatch_different_batches(self):
        """A padded arm dispatches 1664 where an unpadded arm dispatches 1641 for the
        same request; they must still be comparable, or the whole point of the
        comparator is lost."""
        with tempfile.TemporaryDirectory() as tmp:
            log_a = write(os.path.join(tmp, "a.log"), LOADED_LOG +
                          telemetry(252, 1664, 1, 251))
            log_b = write(os.path.join(tmp, "b.log"), MISSING_LOG +
                          telemetry(252, 1648, 9, 0))
            httpd, _ = stub_server()
            outs = []
            try:
                for log, arm, expect in ((log_a, "ladder", "loaded"),
                                         (log_b, "no-db", "missing")):
                    out = os.path.join(tmp, arm + ".json")
                    outs.append(out)
                    proc = self.run_cli("run", "--base",
                                        "http://127.0.0.1:%d" % httpd.server_address[1],
                                        "--docs", "16", "--requests", "1",
                                        "--server-log", log,
                                        "--expect-plan-cache", expect,
                                        "--arm", arm, "--out", out)
                    self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                    cell = json.load(open(out))["shapes"]["1648"]
                    self.assertEqual(cell["real_rows"], 1648)
                    self.assertEqual(cell["measured_rows"],
                                     1664 if arm == "ladder" else 1648)
            finally:
                httpd.shutdown()
            proc = self.run_cli("compare", outs[0], outs[1])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            got = json.loads(proc.stdout)
            self.assertIs(got["all_agree"], True)
            self.assertEqual(got["shapes_compared"], 1)

    def test_help_says_why_disabled_is_not_the_no_db_arm(self):
        """`disabled` is unreachable on this server, so the help text has to say so
        or the next reader 'fixes' the omission and re-runs a bogus arm."""
        proc = self.run_cli("run", "--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("unreachable", proc.stdout)
        self.assertIn("never `disabled`", proc.stdout)

    def test_missing_required_flags_fail_at_start(self):
        proc = self.run_cli("run")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--base", proc.stderr + proc.stdout)


if __name__ == "__main__":
    unittest.main()
