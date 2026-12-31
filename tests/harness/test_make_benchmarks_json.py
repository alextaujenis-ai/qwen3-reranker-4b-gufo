#!/usr/bin/env python3
"""Tests for tools/make_benchmarks_json.py: raw cert cells -> docs/benchmarks.json.

Raw cells follow schema v060-raw-cell/1 (frozen in the generator docstring and
acknowledged by the cert-playbook lane on the channel). The generator validates
every cell, assembles the gufo-benchmarks/2 document, and gates it through the
pinned upstream validator (wave1/upstream-validator) via registry.py
--gufo-dir, offline.

Values here are test fixtures only — mock data lives in tests/, never in the
shipped file. Run: python3 -m unittest discover -s tests/harness
"""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "make_benchmarks_json.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import viz_common  # noqa: E402

REV40 = "c4233ac27d8b900cc17b463567a9c1f146a1e072"
HOST_FIELDS = {
    "cpuModel": "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S",
    "gpuArchitecture": "gfx1151",
    "gpuName": "AMD Radeon 8060S Graphics",
    "memoryTotalBytes": 132569010176,
    "rocmVersion": "10.1.0",
    "osName": "Linux",
    "kernelRelease": "7.0.0-44-generic",
    "platform": "Strix Halo",
}


def cell(engine, suite, params, metrics, run_id, host_id, version, **extra):
    record = {"schema": "v060-raw-cell/1", "engine": engine, "suite": suite,
              "params": params, "metrics": metrics,
              "run": {"id": run_id, "engine": engine, "version": version,
                      "date": "2026-12-30", "host": host_id},
              "host": {"id": host_id, "fields": dict(HOST_FIELDS)}}
    if engine == "gufo":
        record["run"]["extension"] = {"name": "qwen3_reranker_4b",
                                      "version": "0.6.0", "revision": REV40}
    record.update(extra)
    return record


def requests_cell(engine, host_id, version, documents, concurrency, tok_s, wall_s):
    return cell(engine, "requests", {"documents": documents, "concurrency": concurrency},
                {"wall_s": {"value": wall_s, "digits": 4},
                 "input_tok_s": {"value": tok_s, "digits": 1}},
                f"{engine}-2026-12-30-req", host_id, version)


def full_cell_set():
    """One complete cert matrix: requests 2x2 grid both engines, length sweep
    2 rungs both engines, loading both, one mem_peak per engine (single
     memory metric - no workload axis), plus the parity record."""
    cells = []
    grid = {(16, 1): (7583.5, 0.2128), (16, 8): (8458.7, 1.4924),
            (40, 1): (2949.7, 14.497), (40, 8): (3449.6, 39.8)}
    for (documents, concurrency), (tok_s, wall_s) in grid.items():
        cells.append(requests_cell("gufo", "strix-halo-a", REV40, documents, concurrency, tok_s, wall_s))
        cells.append(requests_cell("llama.cpp", "strix-halo-b", "b13368-7b923e60",
                                   documents, concurrency, tok_s / 7, wall_s * 7))
    for tokens, tok_s in ((2048, 7583.5), (131072, 488.4)):
        cells.append(cell("gufo", "requests-length", {"input_tokens": tokens},
                          {"wall_s": {"value": 0.3, "digits": 4},
                           "input_tok_s": {"value": tok_s, "digits": 1}},
                          "gufo-2026-12-30-len", "strix-halo-a", REV40))
        cells.append(cell("llama.cpp", "requests-length", {"input_tokens": tokens},
                          {"wall_s": {"value": 2.1, "digits": 4},
                           "input_tok_s": {"value": 1105, "digits": 1}},
                          "llama.cpp-2026-12-30-len", "strix-halo-b", "b13368-7b923e60"))
    for engine, host_id, version, seconds in (("gufo", "strix-halo-a", REV40, 14.3),
                                              ("llama.cpp", "strix-halo-b", "b13368-7b923e60", 105.0)):
        cells.append(cell(engine, "loading", {"model_variant": "default"},
                          {"load_ready_s": {"value": seconds, "digits": 1}},
                          f"{engine}-2026-12-30-load", host_id, version))
    for engine, host_id, version in (("gufo", "strix-halo-a", REV40),
                                      ("llama.cpp", "strix-halo-b", "b13368-7b923e60")):
        peak = 13742415872 if engine == "gufo" else 10393796608
        cells.append(cell(engine, "memory", {},
                          {"peak_device_memory_bytes": {"value": peak}},
                          f"{engine}-2026-12-31-mem", host_id, version))
    cells.append({"schema": "v060-raw-cell/1", "kind": "parity", "date": "2026-12-30",
                  "spearman": 1.0, "rank_flips": 0, "agreement_pct": 100,
                  "margin_mean": 0.0106, "margin_p99": 0.0293})
    return cells


def write_cells(directory, cells):
    for index, record in enumerate(cells):
        name = record.get("kind") or f"{record['engine']}-{record['suite']}-{index}"
        name = (f"{index:02d}-{re.sub(r'[^A-Za-z0-9._-]', '_', str(name))}.json")
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            json.dump(record, handle)


def run_tool(args):
    return subprocess.run([sys.executable, TOOL, *args],
                          capture_output=True, text=True)


class GenerateFromFullMatrix(unittest.TestCase):
    """The whole grid in -> a complete, well-shaped document out."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.raw = os.path.join(cls.tmp.name, "cells")
        os.makedirs(cls.raw)
        write_cells(cls.raw, full_cell_set())
        cls.out = os.path.join(cls.tmp.name, "benchmarks.json")
        result = run_tool(["--raw-dir", cls.raw, "--out", cls.out])
        assert result.returncode == 0, result.stderr
        with open(cls.out, encoding="utf-8") as handle:
            cls.doc = json.load(handle)

    def test_document_shape(self):
        self.assertEqual(self.doc["schema"], "gufo-benchmarks/2")
        self.assertEqual(sorted(self.doc),
                         ["engines", "hosts", "model", "runs", "schema", "suites"])
        self.assertNotIn("sources", self.doc["model"])
        self.assertNotIn("highlights", self.doc["model"])

    def test_suite_order_axes_and_compare(self):
        suites = {s["id"]: s for s in self.doc["suites"]}
        self.assertEqual([s["id"] for s in self.doc["suites"]],
                         ["requests", "requests-length", "loading", "memory"])
        self.assertEqual(suites["requests"]["axes"], ["documents", "concurrency"])
        self.assertEqual(suites["requests-length"]["axes"], ["input_tokens"])
        self.assertEqual(suites["loading"]["axes"], ["model_variant"])
        self.assertEqual(suites["memory"]["axes"], [])
        for suite in self.doc["suites"]:
            self.assertEqual(suite["compare"], "llama.cpp")

    def test_runs_deduped_and_extension_verbatim(self):
        runs = self.doc["runs"]
        self.assertEqual(len([r for r in runs if r.startswith("gufo-")]), 4)
        for run in runs.values():
            if run["engine"] == "gufo":
                self.assertEqual(run["extension"], {"name": "qwen3_reranker_4b",
                                                    "version": "0.6.0", "revision": REV40})
            else:
                self.assertNotIn("extension", run)
        llama = [r for r in runs.values() if r["engine"] == "llama.cpp"]
        self.assertTrue(all(r["version"] == "b13368-7b923e60" for r in llama))

    def test_hosts_both_strix_halo(self):
        self.assertEqual(sorted(self.doc["hosts"]), ["strix-halo-a", "strix-halo-b"])
        self.assertTrue(all(h["platform"] == "Strix Halo"
                            for h in self.doc["hosts"].values()))

    def test_results_cover_the_grid(self):
        suites = {s["id"]: s for s in self.doc["suites"]}
        self.assertEqual(len(suites["requests"]["results"]), 8)
        self.assertEqual(len(suites["requests-length"]["results"]), 4)
        canonical = [r for r in suites["requests"]["results"]
                     if r["engine"] == "gufo" and r["params"] == {"documents": 40, "concurrency": 1}]
        self.assertEqual(canonical[0]["metrics"]["input_tok_s"]["value"], 2949.7)
        for suite in self.doc["suites"]:
            for result in suite["results"]:
                self.assertEqual(set(result["params"]), set(suite["axes"]))
                if result["status"] == "measured":
                    self.assertEqual(set(result["metrics"]), set(suite["metrics"]))

    def test_parity_facts_land_in_model_notes(self):
        notes = "\n".join(self.doc["model"]["notes"])
        parity = viz_common.parse_parity(self.doc["model"]["notes"])
        self.assertEqual(parity["spearman"], "1.0")
        self.assertEqual(parity["rank_flips"], "0")
        self.assertEqual(parity["margin_mean"], "0.0106")
        self.assertEqual(parity["margin_p99"], "0.0293")
        self.assertIn("Golden parity", notes)

    def test_generation_is_idempotent(self):
        with open(self.out, encoding="utf-8") as handle:
            first = handle.read()
        self.assertEqual(run_tool(["--raw-dir", self.raw, "--out", self.out]).returncode, 0)
        with open(self.out, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), first)


class SidecarArtifactsSkipped(unittest.TestCase):
    """The cert harvest ships the whole cells dir: stamped cells plus
    .client.json and .spec.json sidecars that carry no schema. The generator
    must ignore the sidecars, not choke on them."""

    def test_sidecars_are_skipped_not_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = os.path.join(tmp.name, "cells")
        os.makedirs(raw)
        write_cells(raw, full_cell_set())
        with open(os.path.join(raw, "00-req.client.json"), "w") as handle:
            json.dump({"median_tok_s": 2734.0, "measured_repeats": 3}, handle)
        with open(os.path.join(raw, "00-req.spec.json"), "w") as handle:
            json.dump({"engine": "llama.cpp", "suite": "requests"}, handle)
        out = os.path.join(tmp.name, "benchmarks.json")
        result = run_tool(["--raw-dir", raw, "--out", out])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(os.path.exists(out))


class SchemaIdWhitelist(unittest.TestCase):
    """Only schema v060-raw-cell/1 ingests. Any other JSON in the raw dir is a
    sidecar (build.json, manifests): skipped with a printed notice, never
    silently, and never ingested as a cell."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = os.path.join(self.tmp.name, "cells")
        os.makedirs(self.raw)
        self.out = os.path.join(self.tmp.name, "benchmarks.json")

    def test_foreign_and_missing_schema_sidecars_skip_with_notice(self):
        write_cells(self.raw, full_cell_set())
        with open(os.path.join(self.raw, "build.json"), "w") as handle:
            json.dump({"measured": True, "binary_sha256": "f3298c94294bc152"}, handle)
        with open(os.path.join(self.raw, "manifest.json"), "w") as handle:
            json.dump({"schema": "v060-run-manifest/1", "session": "cert-x"}, handle)
        result = run_tool(["--raw-dir", self.raw, "--out", self.out])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(os.path.exists(self.out))
        self.assertIn("skip build.json", result.stderr)
        self.assertIn("skip manifest.json", result.stderr)

    def test_foreign_schema_parity_is_skipped_not_ingested(self):
        cells = full_cell_set()
        odd = dict(cells[-1])  # the parity record, but with a foreign schema id
        odd["schema"] = "v060-parity/1"
        cells[-1] = odd
        write_cells(self.raw, cells)
        result = run_tool(["--raw-dir", self.raw, "--out", self.out])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with open(self.out, encoding="utf-8") as handle:
            doc = json.load(handle)
        self.assertNotIn("notes", doc["model"])
        self.assertIn("skip", result.stderr)


class RankAxisCarried(unittest.TestCase):
    """The harness gates each requests cell against the captured reference
    (rank_order_identical + top_k_agreement, owner F-12). The assembled
    document must surface that axis on the engine's requests run, tri-state
    like the harness: populated when measured, named unmeasured when null."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = os.path.join(self.tmp.name, "cells")
        os.makedirs(self.raw)
        self.out = os.path.join(self.tmp.name, "benchmarks.json")

    def generate(self, rank, agree):
        cells = full_cell_set()
        for record in cells:
            if record.get("suite") == "requests":
                record["diagnostics"] = {"measured": True,
                                         "rank_order_identical": rank,
                                         "top_k_agreement": agree}
        write_cells(self.raw, cells)
        result = run_tool(["--raw-dir", self.raw, "--out", self.out])
        assert result.returncode == 0, result.stdout + result.stderr
        with open(self.out, encoding="utf-8") as handle:
            doc = json.load(handle)
        return "\n".join(doc["runs"]["gufo-2026-12-30-req"].get("notes", []))

    def test_populated_rank_axis_lands_in_the_requests_run_notes(self):
        notes = self.generate(True, [1.0, 1.0])
        self.assertIn("rank axis", notes)
        self.assertIn("rank_order_identical=true", notes)
        self.assertIn("top_k_agreement=1.0", notes)

    def test_null_rank_axis_is_reported_unmeasured(self):
        notes = self.generate(None, None)
        self.assertIn("rank axis", notes)
        self.assertIn("unmeasured", notes)


class KnockOneValueOut(unittest.TestCase):
    """Each test invalidates exactly one field of the happy fixture and the
    generator refuses the batch naming the offending file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = os.path.join(self.tmp.name, "cells")
        os.makedirs(self.raw)
        self.out = os.path.join(self.tmp.name, "benchmarks.json")

    def generate(self, mutate):
        cells = full_cell_set()
        mutate(cells)
        write_cells(self.raw, cells)
        return run_tool(["--raw-dir", self.raw, "--out", self.out])

    def assert_refused(self, result, needle):
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(needle, result.stderr)

    def test_unknown_suite(self):
        result = self.generate(lambda c: c[0].update(suite="vibes"))
        self.assert_refused(result, "unknown suite")

    def test_illegal_metric_key(self):
        def mutate(cells):
            cells[0]["metrics"]["tok_s"] = {"value": 1.0}
        result = self.generate(mutate)
        self.assert_refused(result, "tok_s")

    def test_params_must_equal_axes(self):
        def mutate(cells):
            cells[0]["params"]["input_tokens"] = 2048
        result = self.generate(mutate)
        self.assert_refused(result, "params")

    def test_subject_run_needs_extension_block(self):
        def mutate(cells):
            cells[0]["run"].pop("extension")
        result = self.generate(mutate)
        self.assert_refused(result, "extension")

    def test_revision_must_be_full_sha(self):
        def mutate(cells):
            cells[0]["run"]["extension"]["revision"] = "c4233ac"
        result = self.generate(mutate)
        self.assert_refused(result, "revision")

    def test_reference_run_must_not_carry_extension(self):
        def mutate(cells):
            cells[1]["run"]["extension"] = {"name": "qwen3_reranker_4b",
                                            "version": "0.6.0", "revision": REV40}
        result = self.generate(mutate)
        self.assert_refused(result, "extension")

    def test_conflicting_run_records(self):
        def mutate(cells):
            cells[1]["run"]["version"] = "b99999-abcdef01"
        result = self.generate(mutate)
        self.assert_refused(result, "conflicting")

    def test_duplicate_engine_params_platform_row(self):
        def mutate(cells):
            cells.append(copy.deepcopy(cells[0]))
        result = self.generate(mutate)
        self.assert_refused(result, "duplicate")

    def test_host_platform_must_be_strix_halo(self):
        def mutate(cells):
            cells[0]["host"]["fields"]["platform"] = "Gorgon Halo"
        result = self.generate(mutate)
        self.assert_refused(result, "platform")

    def test_reference_only_file_is_refused(self):
        def mutate(cells):
            cells[:] = [c for c in cells if c.get("engine") != "gufo"]
        result = self.generate(mutate)
        self.assert_refused(result, "subject")

    def test_missing_parity_fields_refused(self):
        def mutate(cells):
            cells[-1].pop("margin_p99")
        result = self.generate(mutate)
        self.assert_refused(result, "parity")


class DiagnosticCellsRefused(unittest.TestCase):
    """Smoke/diagnostic checkpoints carry top-level "diagnostic": true. A cert
    assembly pointed at a smoke session dir must refuse loudly, naming every
    offending file, and write nothing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = os.path.join(self.tmp.name, "cells")
        os.makedirs(self.raw)
        self.out = os.path.join(self.tmp.name, "benchmarks.json")

    def test_diagnostic_cell_refuses_the_batch_naming_the_file(self):
        cells = full_cell_set()
        cells[0]["diagnostic"] = True
        write_cells(self.raw, cells)
        result = run_tool(["--raw-dir", self.raw, "--out", self.out])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("diagnostic", result.stderr)
        self.assertIn("00-gufo-requests-0.json", result.stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_every_diagnostic_file_is_listed_in_the_refusal(self):
        cells = full_cell_set()
        cells[0]["diagnostic"] = True
        cells[1]["diagnostic"] = True
        write_cells(self.raw, cells)
        result = run_tool(["--raw-dir", self.raw, "--out", self.out])
        self.assertEqual(result.returncode, 1)
        self.assertIn("00-gufo-requests-0.json", result.stderr)
        self.assertIn("01-llama.cpp-requests-1.json", result.stderr)


class ValidatorGatesTheWrittenFile(unittest.TestCase):
    """--validate must gate the file that lands on disk: a document the pinned
    validator refuses leaves no output behind (write temp, validate, move)."""

    def test_failed_validation_writes_no_output(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = os.path.join(tmp.name, "cells")
        os.makedirs(raw)
        # A grid without the memory suite generates cleanly but the validator
        # requires it: the refusal must happen before anything is written.
        write_cells(raw, [c for c in full_cell_set() if c.get("suite") != "memory"])
        out = os.path.join(tmp.name, "benchmarks.json")
        result = run_tool(["--raw-dir", raw, "--out", out, "--validate"])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertFalse(os.path.exists(out), "validator-refused document was written anyway")


class ValidatorGate(unittest.TestCase):
    """The pinned upstream validator runs on the generated file, offline, and
    the gate's exit code is the build's exit code."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.raw = os.path.join(cls.tmp.name, "cells")
        os.makedirs(cls.raw)
        write_cells(cls.raw, full_cell_set())
        cls.out = os.path.join(cls.tmp.name, "benchmarks.json")

    def test_generate_with_validate_passes(self):
        result = run_tool(["--raw-dir", self.raw, "--out", self.out, "--validate"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_check_only_fails_on_a_broken_document(self):
        self.assertEqual(run_tool(["--raw-dir", self.raw, "--out", self.out]).returncode, 0)
        with open(self.out, encoding="utf-8") as handle:
            doc = json.load(handle)
        del doc["suites"][3]  # drop the required memory suite
        with open(self.out, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        result = run_tool(["validate", self.out])
        self.assertEqual(result.returncode, 1)
        self.assertIn("memory", result.stdout + result.stderr)


class MemorySingleMetric(unittest.TestCase):
    """ONE memory metric per engine (owner decision): the arena is pack-capped
    and workload-independent, so the matrix collects a single mem_peak cell.
    Frozen legacy workload cells (mem_d16/mem_d40 harvests) collapse to their
    max - presentation-side collapse of existing honest data."""

    def generate(self, cells, validate=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = os.path.join(tmp.name, "cells")
        os.makedirs(raw)
        write_cells(raw, cells)
        out = os.path.join(tmp.name, "benchmarks.json")
        args = ["--raw-dir", raw, "--out", out] + (["--validate"] if validate else [])
        result = run_tool(args)
        doc = None
        if result.returncode == 0:
            with open(out, encoding="utf-8") as handle:
                doc = json.load(handle)
        return result, doc

    def memory_suite(self, doc):
        return next(s for s in doc["suites"] if s["id"] == "memory")

    def test_legacy_workload_cells_collapse_to_max(self):
        cells = full_cell_set()
        cells = [c for c in cells if c.get("suite") != "memory"]
        for engine, host_id, version in (("gufo", "strix-halo-a", REV40),
                                          ("llama.cpp", "strix-halo-b", "b13368-7b923e60")):
            low, high = (10995116277, 13742415872) if engine == "gufo" else (10393796608, 11000000000)
            cells.append(cell(engine, "memory", {"workload": "16 documents"},
                              {"peak_device_memory_bytes": {"value": low}},
                              f"{engine}-2026-12-30-mem", host_id, version))
            cells.append(cell(engine, "memory", {"workload": "40 documents"},
                              {"peak_device_memory_bytes": {"value": high}},
                              f"{engine}-2026-12-30-mem", host_id, version))
        result, doc = self.generate(cells, validate=True)
        assert result.returncode == 0, result.stderr
        suite = self.memory_suite(doc)
        self.assertEqual(suite["axes"], [])
        self.assertEqual(len(suite["results"]), 2)
        by_engine = {r["engine"]: r for r in suite["results"]}
        self.assertEqual(by_engine["gufo"]["params"], {})
        self.assertEqual(by_engine["gufo"]["metrics"]["peak_device_memory_bytes"]["value"],
                         13742415872)   # the max, not the first-seen
        self.assertEqual(by_engine["llama.cpp"]["metrics"]["peak_device_memory_bytes"]["value"],
                         11000000000)
        self.assertIn("PASS", result.stdout)   # validator gate ran on the collapsed shape

    def test_single_mem_peak_cell_passes(self):
        cells = full_cell_set()
        result, doc = self.generate(cells)
        assert result.returncode == 0, result.stderr
        suite = self.memory_suite(doc)
        self.assertEqual(len(suite["results"]), 2)
        self.assertTrue(all(r["params"] == {} for r in suite["results"]))

    def test_memory_cell_rejects_other_params(self):
        cells = [c for c in full_cell_set() if c.get("suite") != "memory"]
        cells.append(cell("gufo", "memory", {"documents": 16},
                          {"peak_device_memory_bytes": {"value": 1}},
                          "gufo-2026-12-31-mem", "strix-halo-a", REV40))
        result, _doc = self.generate(cells)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("params keys must equal", result.stderr)


if __name__ == "__main__":
    unittest.main()
