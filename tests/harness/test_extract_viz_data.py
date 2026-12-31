#!/usr/bin/env python3
"""Tests for tools/extract_viz_data.py: lift the r14 DATA blob to durable JSON.

The approved dashboard (/app/build/reports/v060-bench-viz/preview.html,
md5 8e9d7a54a3a9446c5e7a19d33a672f77) carries its canonical data inline
between /*DATA*/ and /*END-DATA*/ markers; the newest on-disk json (r12)
has drifted from it. This extractor snapshots the inline blob as
viz-data-r14.json, the reference contract for mapping-matrix.md and the
make_preview parity tests. Override the template path with
VIZ_PREVIEW_TEMPLATE when pointing at a copied tree.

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
TOOL = os.path.join(ROOT, "tools", "extract_viz_data.py")
TEMPLATE = os.environ.get(
    "VIZ_PREVIEW_TEMPLATE", "/app/build/reports/v060-bench-viz/preview.html")
MARKER = re.compile(r"/\*DATA\*/\nconst DATA = (.*?);\n/\*END-DATA\*/", re.S)


def run_tool(*args):
    return subprocess.run([sys.executable, TOOL, *args],
                          capture_output=True, text=True)


def inline_blob(path=TEMPLATE):
    with open(path, encoding="utf-8") as handle:
        match = MARKER.search(handle.read())
    assert match, "approved template lost its /*DATA*/ markers"
    return match.group(1)


class ExtractDataBlob(unittest.TestCase):
    """Everything good in the template -> the tool extracts it whole."""

    def setUp(self):
        self.assertTrue(os.path.exists(TEMPLATE),
                        f"approved preview template missing: {TEMPLATE}")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "viz-data-r14.json")
        result = run_tool("--template", TEMPLATE, "--out", self.out)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(self.out, encoding="utf-8") as handle:
            self.data = json.load(handle)

    def test_extracted_json_equals_the_inline_blob(self):
        self.assertEqual(self.data, json.loads(inline_blob()))

    def test_round_trip_is_byte_identical(self):
        """Re-serializing the extracted data reproduces the blob bytes exactly,
        so the JSON file carries the whole inline state, nothing reformatted."""
        dumped = json.dumps(self.data, indent=2, ensure_ascii=False)
        self.assertEqual(dumped, inline_blob())

    def test_version_is_the_r14_inline_state(self):
        self.assertIn("r14", self.data["version"])

    def test_contract_pins_from_map_preview(self):
        """The structural facts map-preview.md inventoried, pinned here so a
        silently changed template reddens this suite."""
        self.assertEqual([s["id"] for s in self.data["sections"]],
                         ["single", "concurrent", "loading", "memory"])
        box0 = self.data["hero"]["boxes"][0]
        self.assertEqual(box0["headline"], "8,458.7")
        self.assertEqual(box0["spark"]["labels"], ["1", "2", "4", "6", "8"])
        self.assertEqual(box0["spark"]["data"],
                         [7583.5, 7636.5, 8205.8, 8330.0, 8458.7])
        chart_values = set()
        for section in self.data["sections"]:
            charts = ([section["chart"]] if "chart" in section else []) \
                + section.get("charts", [])
            for chart in charts:
                for series in chart["series"]:
                    chart_values.update(series["data"])
        self.assertEqual(len(chart_values), 36)   # 38 minus the two memory
        # workload values the single-metric collapse removed (owner decision,
        # wave 6: one peak bar replaces the two-workload memory chart)
        self.assertEqual(self.data["hero"]["boxes"][3]["detail"],
                         "p99 margin: 0.0293")


class MissingTemplateFails(unittest.TestCase):
    def test_missing_template_exits_nonzero_with_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_tool("--template", os.path.join(tmp, "absent.html"),
                              "--out", os.path.join(tmp, "out.json"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("absent.html", result.stderr)


class TemplateWithoutMarkersFails(unittest.TestCase):
    def test_unmarked_template_exits_nonzero_with_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            bare = os.path.join(tmp, "bare.html")
            with open(bare, "w", encoding="utf-8") as handle:
                handle.write("<html>no data here</html>")
            result = run_tool("--template", bare,
                              "--out", os.path.join(tmp, "out.json"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("DATA", result.stderr)


if __name__ == "__main__":
    unittest.main()
