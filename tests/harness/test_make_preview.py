#!/usr/bin/env python3
"""Tests for tools/make_preview.py: benchmarks.json -> generated preview.

The generator injects a DATA blob (the approved r14 shape) into a COPY of
the byte-stable template; the template file itself must never change. The
parity test is the charter's: every value visible in the generated preview
equals the value in the json — chart points, hero slots, sparkline, table
cells (pre-formatted), and Gain cells recomputed from their neighbours.

Run: python3 -m unittest discover -s tests/harness
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GENERATOR = os.path.join(ROOT, "tools", "make_benchmarks_json.py")
PREVIEWER = os.path.join(ROOT, "tools", "make_preview.py")
TEMPLATE = os.environ.get(
    "VIZ_PREVIEW_TEMPLATE", "/app/build/reports/v060-bench-viz/preview.html")
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_common  # noqa: E402
from test_make_benchmarks_json import full_cell_set, write_cells  # noqa: E402

BLOB = re.compile(r"/\*DATA\*/\nconst DATA = (.*?);\n/\*END-DATA\*/", re.S)


def run(tool, *args):
    return subprocess.run([sys.executable, tool, *args],
                          capture_output=True, text=True)


class GeneratedPreviewMatchesJson(unittest.TestCase):
    """Fixture matrix -> benchmarks.json -> preview; every visible number
    traces back to the json it was generated from."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        raw = os.path.join(cls.tmp.name, "cells")
        os.makedirs(raw)
        write_cells(raw, full_cell_set())
        cls.benchmarks = os.path.join(cls.tmp.name, "benchmarks.json")
        result = run(GENERATOR, "--raw-dir", raw, "--out", cls.benchmarks)
        assert result.returncode == 0, result.stderr
        with open(cls.benchmarks, encoding="utf-8") as handle:
            cls.doc = json.load(handle)
        cls.template_bytes = open(TEMPLATE, "rb").read()
        cls.out = os.path.join(cls.tmp.name, "preview-generated.html")
        result = run(PREVIEWER, "--benchmarks", cls.benchmarks,
                     "--template", TEMPLATE, "--out", cls.out)
        assert result.returncode == 0, result.stderr
        with open(cls.out, encoding="utf-8") as handle:
            cls.html = handle.read()
        cls.data = json.loads(BLOB.search(cls.html).group(1))

    def result(self, suite_id, engine, **params):
        suite = next(s for s in self.doc["suites"] if s["id"] == suite_id)
        row = next(r for r in suite["results"]
                   if r["engine"] == engine and r["params"] == params)
        return row

    def test_template_is_untouched(self):
        self.assertEqual(open(TEMPLATE, "rb").read(), self.template_bytes)

    def test_generated_blob_reparses(self):
        self.assertEqual(list(self.data),
                         ["version", "hero", "pills", "sections", "title",
                          "subtitle", "meta", "identity"])

    def test_hero_throughput_and_spark_equal_json(self):
        box = self.data["hero"]["boxes"][0]
        row = self.result("requests", "gufo", documents=16, concurrency=8)
        self.assertEqual(box["headline"],
                         viz_common.fmt(row["metrics"]["input_tok_s"]["value"]))
        suite = next(s for s in self.doc["suites"] if s["id"] == "requests")
        expected = [(r["params"]["concurrency"], r["metrics"]["input_tok_s"]["value"])
                    for r in suite["results"]
                    if r["engine"] == "gufo" and r["params"]["documents"] == 16]
        expected.sort()
        self.assertEqual(self.data["hero"]["boxes"][0]["spark"]["labels"],
                         [str(c) for c, _ in expected])
        self.assertEqual(box["spark"]["data"], [v for _, v in expected])

    def test_hero_parity_boxes_equal_json_notes(self):
        parity = viz_common.parse_parity(self.doc["model"]["notes"])
        boxes = self.data["hero"]["boxes"]
        self.assertEqual(boxes[1]["headline"], parity["agreement_pct"] + "%")
        self.assertEqual(boxes[1]["sub"], "rank flips: " + parity["rank_flips"])
        self.assertEqual(boxes[2]["headline"], parity["spearman"])
        self.assertEqual(boxes[3]["headline"], parity["margin_mean"])
        self.assertEqual(boxes[3]["detail"], "p99 margin: " + parity["margin_p99"])

    def test_every_chart_point_equals_a_json_value(self):
        for section in self.data["sections"]:
            for chart in charts_of(section):
                for series in chart["series"]:
                    engine = "gufo" if series["label"] == "Gufo" else "llama.cpp"
                    for label, value in zip(chart["labels"], series["data"]):
                        row = self.result(chart_suite(section["id"]), engine,
                                          **chart_params(section["id"], chart, label))
                        raw = row["metrics"][metric_of(section["id"])]["value"]
                        if metric_of(section["id"]) == "peak_device_memory_bytes":
                            raw = round(raw / 2**30, 2)
                        self.assertEqual(value, raw)

    def test_every_table_cell_equals_the_json_or_its_gain(self):
        for section in self.data["sections"]:
            tables = [section["table"]] if "table" in section else section["tables"]
            lower = section["id"] in ("loading", "memory")
            for table, chart in zip(tables, charts_of(section)):
                for row_cells in table["rows"]:
                    params = chart_params(section["id"], chart, chart_label(
                        section["id"], row_cells["cells"][0]))
                    values = []
                    for series in chart["series"]:
                        engine = "gufo" if series["label"] == "Gufo" else "llama.cpp"
                        row = self.result(chart_suite(section["id"]), engine, **params)
                        raw = row["metrics"][metric_of(section["id"])]["value"]
                        values.append(round(raw / 2**30, 2)
                                      if metric_of(section["id"]) ==
                                      "peak_device_memory_bytes" else raw)
                    self.assertEqual(row_cells["cells"][1], viz_common.fmt(values[0]))
                    self.assertEqual(row_cells["cells"][2], viz_common.fmt(values[1]))
                    self.assertEqual(row_cells["cells"][3],
                                     viz_common.gain(values[0], values[1], lower))

    def test_meta_and_identity_trace_to_json(self):
        self.assertIn("Strix Halo", self.data["meta"])
        self.assertIn("measured", self.data["meta"])
        identity = {row["dt"]: row["dd"] for row in self.data["identity"]}
        self.assertEqual(identity["Platform"], "Strix Halo")
        run = self.doc["runs"]["gufo-2026-12-30-req"]
        self.assertIn(run["extension"]["revision"][:7], identity["Gufo"])
        self.assertIn("0.6.0", identity["Gufo"])


def charts_of(section):
    return ([section["chart"]] if "chart" in section else []) \
        + section.get("charts", [])


def chart_suite(section_id):
    return {"single": "requests-length", "concurrent": "requests",
            "loading": "loading", "memory": "memory"}[section_id]


def metric_of(section_id):
    return {"single": "input_tok_s", "concurrent": "input_tok_s",
            "loading": "load_ready_s",
            "memory": "peak_device_memory_bytes"}[section_id]


def chart_label(section_id, row_label):
    """Table row labels may extend the chart rung label (memory rows carry
    the long workload spelling); the chart label is its prefix."""
    return row_label.split(":")[0] if section_id == "memory" else row_label


def chart_params(section_id, chart, label):
    if section_id == "single":
        return {"input_tokens": int(label.replace(",", "")) * 16}
    if section_id == "concurrent":
        return {"documents": int(chart["id"][len("docs"):]),
                "concurrency": int(label)}
    if section_id == "loading":
        return {"model_variant": "default"}
    return {"workload": "16 documents" if label == "Web search"
            else "40 documents"}


if __name__ == "__main__":
    unittest.main()
