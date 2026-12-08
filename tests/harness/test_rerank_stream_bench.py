#!/usr/bin/env python3
"""Tests for the served rerank bench instrument.

The gate this protects: an axis the server could not be measured on must report
null, never false. A `rank_order_identical: false` has been read as an engine
defect for waves when the truth was "no reference installed".

Run: python3 -m unittest discover -s tests/harness -t . -v
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
BENCH = os.path.join(REPO, "tools", "rerank_stream_bench.py")
import rerank_stream_bench as bench  # noqa: E402  (import must not run the bench)

CORPUS_PATH = os.path.join(REPO, "bench", "rerank_corpus.json")
REFERENCE_PATH = os.path.join(REPO, "bench", "rerank_reference.json")
with open(CORPUS_PATH) as _fh:
    _CORPUS = json.load(_fh)
with open(REFERENCE_PATH) as _fh:
    _REFERENCE = json.load(_fh)
DOC_SCORE = dict(zip([_CORPUS["documents"][i] for i in _REFERENCE["index_order"]],
                     _REFERENCE["scores"]))
UNKNOWN_SCORE = float("-inf")
TELEMETRY_LINE = ("[info] hipblaslt: plan telemetry dispatches=252 rows=16 m=1024 "
                  "k=2560 resolutions=5 shape_reuses=0 cache_hits=247")


def write(path, text):
    with open(path, "w") as fh:
        fh.write(text)
    return path


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


class CombineRank(unittest.TestCase):
    def test_all_yes_is_true(self):
        self.assertIs(bench.combine_rank([True, True, True]), True)

    def test_one_no_is_false(self):
        self.assertIs(bench.combine_rank([True, False, True]), False)

    def test_unmeasured_stays_unmeasured(self):
        self.assertIsNone(bench.combine_rank([None, None, None]))

    def test_no_beats_unmeasured(self):
        self.assertIs(bench.combine_rank([True, None, False]), False)

    def test_nothing_ran_is_unmeasured(self):
        self.assertIsNone(bench.combine_rank([]))


class Summarize(unittest.TestCase):
    def setUp(self):
        self.cells = [
            {"cell": "C", "measured": True, "tok_s": 100.0, "docs_s": 1.0,
             "rank_order_identical": None, "top_k_agreement": None,
             "rank_axis_note": "no reference installed (REFERENCE env unset)",
             "plan_counters": None, "fast_path": "unmeasured",
             "fast_path_note": "COUNTERS env unset"}
            for _ in range(3)
        ]

    def test_unmeasured_never_collapses_to_false(self):
        self.assertIsNone(bench.summarize(self.cells)["rank_order_identical"])

    def test_note_says_why(self):
        self.assertIn("no reference", bench.summarize(self.cells)["rank_axis_note"])

    def test_measured_yes_propagates(self):
        for cell in self.cells:
            cell["rank_order_identical"] = True
        self.assertIs(bench.summarize(self.cells)["rank_order_identical"], True)

    def test_fast_path_red_wins(self):
        self.cells[1]["fast_path"] = "red"
        self.assertEqual(bench.summarize(self.cells)["fast_path"], "red")

    def test_plan_counters_report_highest_snapshot(self):
        for i, cell in enumerate(self.cells):
            cell["plan_counters"] = {"dispatches": 252 * (i + 1), "resolutions": 5,
                                     "shape_reuses": 0, "cache_hits": 247}
        self.assertEqual(bench.summarize(self.cells)["plan_counters"]["dispatches"], 756)


class LoadReference(unittest.TestCase):
    def setUp(self):
        self.docs = read_json(CORPUS_PATH)["documents"]
        self.ref = read_json(REFERENCE_PATH)

    def test_happy_path_returns_reference(self):
        ref, note = bench.load_reference(REFERENCE_PATH, self.docs, CORPUS_PATH)
        self.assertEqual(note, "")
        self.assertEqual(len(ref["by_doc"]), self.ref["top_n"])

    def test_unset_path_is_unmeasured(self):
        ref, note = bench.load_reference("", self.docs, CORPUS_PATH)
        self.assertIsNone(ref)
        self.assertIn("no reference", note)

    def test_missing_file_is_unmeasured(self):
        ref, note = bench.load_reference("/tmp/nope-absent.json", self.docs, CORPUS_PATH)
        self.assertIsNone(ref)
        self.assertIn("not found", note)

    def test_corpus_sha_mismatch_is_unmeasured(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        stale = dict(self.ref, corpus_sha256="0" * 64)
        path = write(os.path.join(tmp, "ref.json"), json.dumps(stale))
        ref, note = bench.load_reference(path, self.docs, CORPUS_PATH)
        self.assertIsNone(ref)
        self.assertIn("corpus sha", note)

    def test_missing_columns_is_unmeasured(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = write(os.path.join(tmp, "ref.json"), json.dumps({"scores": [0.1]}))
        ref, note = bench.load_reference(path, self.docs, CORPUS_PATH)
        self.assertIsNone(ref)
        self.assertIn("missing", note)

    def test_reference_outside_corpus_positions_is_unmeasured(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        corpus_path = write(os.path.join(tmp, "corpus.json"),
                            json.dumps({"query": "q", "top_n": 2, "documents": ["a", "b"]}))
        bogus = dict(self.ref, corpus_sha256=bench.sha256_file(corpus_path),
                     index_order=[7, 9], scores=[0.9, 0.1], top_n=2)
        path = write(os.path.join(tmp, "ref.json"), json.dumps(bogus))
        ref, note = bench.load_reference(path, ["a", "b"], corpus_path)
        self.assertIsNone(ref)
        self.assertIn("outside the corpus", note)


class PlanCounters(unittest.TestCase):
    def test_parses_the_telemetry_line(self):
        counters = bench.parse_plan_counters(TELEMETRY_LINE)
        self.assertEqual(counters["dispatches"], 252)
        self.assertEqual(counters["resolutions"], 5)
        self.assertEqual(counters["cache_hits"], 247)

    def test_last_line_wins(self):
        counters = bench.parse_plan_counters(TELEMETRY_LINE + "\n" + TELEMETRY_LINE.replace(
            "dispatches=252", "dispatches=504"))
        self.assertEqual(counters["dispatches"], 504)

    def test_log_without_dispatch_line_reports_none_dispatches(self):
        counters = bench.parse_plan_counters("[info] hipblaslt: tensile heuristic rows=16")
        self.assertIsNone(counters["dispatches"])

    def test_fast_path_green_when_dispatches_logged(self):
        status, _ = bench.evaluate_fast_path(
            bench.parse_plan_counters(TELEMETRY_LINE), forwards_ok=4)
        self.assertEqual(status, "green")

    def test_fast_path_red_when_forwards_complete_without_dispatches(self):
        status, note = bench.evaluate_fast_path(
            bench.parse_plan_counters("[info] hipblaslt: tensile heuristic rows=16"),
            forwards_ok=4)
        self.assertEqual(status, "red")
        self.assertIn("fast path", note)

    def test_fast_path_unmeasured_without_a_log(self):
        status, note = bench.evaluate_fast_path(None, forwards_ok=4)
        self.assertEqual(status, "unmeasured")
        self.assertIn("COUNTERS", note)

    def test_fast_path_unmeasured_without_forwards(self):
        counters = bench.parse_plan_counters("[info] hipblaslt: tensile heuristic rows=16")
        self.assertEqual(bench.evaluate_fast_path(counters, forwards_ok=0)[0], "unmeasured")


class CertifyReference(unittest.TestCase):
    """The pre-wave gate on the reference itself, through its own CLI door."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def run_tool(self, *argv):
        proc = subprocess.run([sys.executable,
                               os.path.join(REPO, "tools", "certify_reference.py")] + list(argv),
                              capture_output=True, text=True, timeout=120)
        return proc

    def test_verify_certifies_the_shipped_pair(self):
        proc = self.run_tool("verify")
        report = json.loads(proc.stdout)
        self.assertEqual((proc.returncode, report["verdict"]), (0, "CERTIFIED"))
        self.assertEqual(report["reference_sha256"],
                         "8fde0c4d0637333b42be557db4e58534ed23a7bfdedfeedf9e1c2efcc5282891")

    def test_verify_accepts_the_expected_sha(self):
        proc = self.run_tool("verify", "--expect-sha256",
                             "8fde0c4d0637333b42be557db4e58534ed23a7bfdedfeedf9e1c2efcc5282891")
        report = json.loads(proc.stdout)
        self.assertEqual((proc.returncode, report["verdict"]), (0, "CERTIFIED"))

    def test_verify_refuses_a_reference_that_misses_the_expected_sha(self):
        proc = self.run_tool("verify", "--expect-sha256", "0" * 64)
        report = json.loads(proc.stdout)
        self.assertEqual((proc.returncode, report["verdict"]), (1, "REFUSED"))
        self.assertIn("expected", report["reason"])

    def test_verify_refuses_a_non_monotonic_reference(self):
        ref = read_json(REFERENCE_PATH)
        path = write(os.path.join(self.tmp, "shuffled.json"),
                     json.dumps(dict(ref, scores=[0.1, 0.9] + ref["scores"][2:])))
        proc = self.run_tool("verify", "--reference", path)
        report = json.loads(proc.stdout)
        self.assertEqual((proc.returncode, report["verdict"]), (1, "REFUSED"))
        self.assertIn("non-increasing", report["reason"])

    def test_verify_refuses_a_reference_sized_for_another_corpus(self):
        ref = read_json(REFERENCE_PATH)
        path = write(os.path.join(self.tmp, "sized.json"),
                     json.dumps(dict(ref, num_documents=12)))
        report = json.loads(self.run_tool("verify", "--reference", path).stdout)
        self.assertEqual(report["verdict"], "REFUSED")
        self.assertIn("num_documents", report["reason"])

    def test_capture_writes_a_certifiable_record(self):
        out = os.path.join(self.tmp, "captured.json")
        env = dict(os.environ, BASE=mock_base(), CORPUS=CORPUS_PATH,
                   STREAMS="1", REPS="1", CELL="CAPTURE", OUT=out)
        proc = subprocess.run([sys.executable, os.path.join(REPO, "tools",
                                                            "certify_reference.py"),
                               "capture", "--model", "qwen3-reranker-4b", "--repeats", "3",
                               "--out", out], env=env, capture_output=True, text=True,
                              timeout=120)
        report = json.loads(proc.stdout)
        self.assertEqual((proc.returncode, report["verdict"]), (0, "CERTIFIED"), proc.stderr)
        self.assertEqual(report["corpus_sha256"], read_json(REFERENCE_PATH)["corpus_sha256"])


class MockServer(BaseHTTPRequestHandler):
    """Transport-level stand-in for the gufo /v1/rerank route.

    Scores are looked up by document TEXT in the certified reference, so the ranking the
    client parses is the ranking the reference expects whatever rotation the client applied
    — this tests the client's aggregation, not the engine. BENCHMARK_SCRAMBLE=1 serves the
    reverse order instead.
    """

    def do_POST(self):  # noqa: N802 (http.server naming)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ref = read_json(REFERENCE_PATH)
        docs = body["documents"]
        ranked = sorted(range(len(docs)),
                        key=lambda pos: -DOC_SCORE.get(docs[pos], UNKNOWN_SCORE))
        if os.environ.get("BENCHMARK_SCRAMBLE") == "1":
            ranked.reverse()
        top = ranked[: body["top_n"]]
        payload = {"results": [{"index": i, "relevance_score": 0.5} for i in top],
                   "usage": {"total_tokens": ref["usage_total_tokens"]}}
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def run_cell(tmp, **overrides):
    """Execute the tool through its real door (a subprocess with env) and read the JSON."""
    # REFERENCE/COUNTERS default to "" = deliberately disabled, so a test that wants
    # them passes a path and a test that does not is not relying on an ambient file.
    env = dict(os.environ, STREAMS="2", REPS="2", REPEATS="1", CELL="MOCK",
               CORPUS=CORPUS_PATH, REFERENCE="", COUNTERS="",
               BASE=mock_base(), MODEL="qwen3-reranker-4b", TIMEOUT="10")
    env.update(overrides)
    out = os.path.join(tmp, "cell.json")
    env["OUT"] = out
    proc = subprocess.run([sys.executable, BENCH], env=env, capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, "bench exited %d: %s" % (proc.returncode, proc.stderr)
    with open(out) as fh:
        return json.load(fh), proc.stdout


_SERVER = None


def mock_base():
    """One daemon-threaded mock per test process, on whatever port the OS gives us."""
    global _SERVER
    if _SERVER is None:
        _SERVER = HTTPServer(("127.0.0.1", 0), MockServer)
        threading.Thread(target=_SERVER.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % _SERVER.server_address[1]


class FeatureRung(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_no_reference_reports_null_not_false(self):
        summary, _ = run_cell(self.tmp)
        self.assertIsNone(summary["rank_order_identical"])
        self.assertEqual(summary["top_k_agreement"], [None])
        self.assertIn("no reference", summary["rank_axis_note"])

    def test_installed_reference_reports_true(self):
        summary, _ = run_cell(self.tmp, REFERENCE=REFERENCE_PATH)
        self.assertIs(summary["rank_order_identical"], True)
        self.assertEqual(summary["top_k_agreement"], [1.0])

    def test_scrambled_engine_reports_false(self):
        os.environ["BENCHMARK_SCRAMBLE"] = "1"
        self.addCleanup(os.environ.pop, "BENCHMARK_SCRAMBLE")
        summary, _ = run_cell(self.tmp, REFERENCE=REFERENCE_PATH)
        self.assertIs(summary["rank_order_identical"], False)

    def test_stale_reference_reports_null_not_false(self):
        stale_path = os.path.join(self.tmp, "stale.json")
        write(stale_path, json.dumps(dict(read_json(REFERENCE_PATH),
                                          corpus_sha256="1" * 64)))
        summary, _ = run_cell(self.tmp, REFERENCE=stale_path)
        self.assertIsNone(summary["rank_order_identical"])
        self.assertIn("corpus sha", summary["rank_axis_note"])

    def test_fast_path_green_from_a_real_log(self):
        log = write(os.path.join(self.tmp, "journal.log"), TELEMETRY_LINE + "\n")
        summary, _ = run_cell(self.tmp, COUNTERS=log)
        self.assertEqual(summary["fast_path"], "green")
        self.assertEqual(summary["plan_counters"]["dispatches"], 252)

    def test_fast_path_red_when_the_log_has_no_dispatches(self):
        log = write(os.path.join(self.tmp, "quiet.log"),
                    "[info] hipblaslt: tensile heuristic rows=16 m=1024 k=2560\n")
        summary, _ = run_cell(self.tmp, COUNTERS=log)
        self.assertEqual(summary["fast_path"], "red")
        self.assertIn("fast path", summary["fast_path_note"])
        self.assertIsNone(summary["plan_counters"]["dispatches"])

    def test_fast_path_unmeasured_without_a_log(self):
        summary, _ = run_cell(self.tmp)
        self.assertEqual(summary["fast_path"], "unmeasured")

    def test_summary_line_is_printed(self):
        _, stdout = run_cell(self.tmp)
        self.assertIn('"rank_order_identical": null', stdout)


if __name__ == "__main__":
    unittest.main()
