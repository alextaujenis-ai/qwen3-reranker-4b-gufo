#!/usr/bin/env python3
"""Render the approved dashboard from benchmarks.json.

Injects a DATA blob (the r14 shape of the approved template) between the
/*DATA*/ markers of a COPY of preview.html; the template file is never
written to. Every number in the output traces to a json value: charts and
table cells from suite results, hero throughput from the web-search
concurrency cell, parity boxes from model.notes, gains derived with
viz_common.gain. A missing cell the dashboard needs is a hard error naming
the cell — the page never renders a blank where data is expected.

Usage:
    make_preview.py --benchmarks FILE [--template PATH] --out FILE
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viz_common import DATA_MARKERS, fmt, gain, parse_parity

SUBJECT = "gufo"
REFERENCE = "llama.cpp"
SUBJECT_COLOR = "#e8891c"
REFERENCE_COLOR = "#6a9bcc"
WORKLOAD_CHART = {"16 documents": "Web search", "40 documents": "RAG query"}
WORKLOAD_ROW = {"16 documents": "Web search: 16 docs x ~128 tok/doc",
                "40 documents": "RAG query: 40 docs x ~1k tok/doc"}


class MissingData(Exception):
    pass


def series(label, color, values, dashed=False):
    item = {"key": label.lower().replace(".", ""), "label": label,
            "color": color}
    if dashed:
        item["dashed"] = True
    item["data"] = values
    return item


class Preview:
    def __init__(self, doc):
        self.doc = doc
        self.suite = {s["id"]: s for s in doc["suites"]}

    def values(self, suite_id, metric, pick):
        """{key: value} over measured results of one engine, sorted by key."""
        suite = self.suite.get(suite_id)
        if suite is None:
            raise MissingData(f"suite {suite_id!r} is not in benchmarks.json")
        found = {}
        for result in suite["results"]:
            if result["status"] != "measured":
                continue
            key = pick(result["params"])
            if key is not None:
                found[(result["engine"], key)] = result["metrics"][metric]["value"]
        return found

    def pair(self, suite_id, metric, pick, keys, where):
        """(subject_values, reference_values) aligned to keys."""
        found = self.values(suite_id, metric, pick)
        out = []
        for engine in (SUBJECT, REFERENCE):
            row = []
            for key in keys:
                if (engine, key) not in found:
                    raise MissingData(
                        f"{where}: no measured {engine} {metric} at {key}")
                row.append(found[(engine, key)])
            out.append(row)
        return out

    def throughput_chart(self, chart_id, title, x_title, y_title, labels,
                         gufo, llama, dashed=True, bar=False, tip_unit=None):
        chart = {"id": chart_id, "type": "bar" if bar else "line",
                 "title": title, "xTitle": x_title, "yTitle": y_title,
                 "labels": labels,
                 "series": [series("Gufo", SUBJECT_COLOR, gufo),
                            series("llama.cpp", REFERENCE_COLOR, llama, dashed)]}
        if tip_unit:
            chart["tipUnit"] = tip_unit
        return chart

    def table(self, columns, caption_head, caption_sub, labels, gufo, llama,
              lower_is_better=False):
        rows = [{"cells": [label, fmt(g), fmt(l), gain(g, l, lower_is_better)]}
                for label, g, l in zip(labels, gufo, llama)]
        return {"columns": columns, "rows": rows,
                "caption": {"head": caption_head, "sub": caption_sub}}

    def single_section(self):
        found = self.values("requests-length", "input_tok_s",
                            lambda p: p["input_tokens"])
        rungs = sorted({key for _engine, key in found})
        labels = [str(rung // 16) for rung in rungs]
        gufo, llama = self.pair(
            "requests-length", "input_tok_s", lambda p: p["input_tokens"], rungs,
            "single section")
        return {
            "id": "single", "title": "Single request",
            "chart": self.throughput_chart(
                "tokens-per-row", "Input throughput - 16 documents, single request",
                "Document length (tokens)", "Input throughput (tok/s)",
                labels, gufo, llama),
            "note": ("Measured single-request length sweep: 16 documents at "
                     "128..8192 tokens per document (input_tokens is the "
                     "per-request total after tokenization, 16 x the document "
                     "length). Rerank scores each document independently, so "
                     "throughput is near doc-count independent at a fixed "
                     "document length. Assumptions: fixed 16 documents, "
                     "concurrency 1, Strix Halo."),
            "table": self.table(
                ["Document length (tokens)", "Gufo prefill (tok/s)",
                 "llama.cpp prefill (tok/s)", "Gain"],
                "Single request", "Fixed 16 documents · length sweep",
                [f"{int(label):,}" for label in labels], gufo, llama)}

    def concurrent_section(self):
        charts, tables = [], []
        specs = [(16, "16 documents @ ~128 tok/doc (web search)",
                  "Web search · 16 documents @ ~128 tok/doc · concurrency sweep"),
                 (40, "40 documents @ ~1k tok/doc (RAG query)",
                  "RAG query · 40 documents @ ~1k tok/doc · concurrency sweep")]
        for documents, title_tail, caption_sub in specs:
            found = self.values("requests", "input_tok_s",
                                lambda p, d=documents: p["concurrency"]
                                if p["documents"] == d else None)
            concurrencies = sorted({key for _engine, key in found})
            labels = [str(concurrency) for concurrency in concurrencies]
            gufo, llama = self.pair(
                "requests", "input_tok_s",
                lambda p, d=documents: p["concurrency"]
                if p["documents"] == d else None,
                concurrencies, f"concurrent section documents={documents}")
            charts.append(self.throughput_chart(
                f"docs{documents}", f"Input throughput - {title_tail}",
                "Concurrent requests", "Input throughput (tok/s)",
                labels, gufo, llama))
            tables.append(self.table(
                ["Concurrent requests", "Gufo (tok/s)", "llama.cpp (tok/s)", "Gain"],
                "Concurrent requests", caption_sub, labels, gufo, llama))
        return {"id": "concurrent", "title": "Concurrent requests",
                "charts": charts, "tables": tables}

    def loading_section(self):
        variants = list(self.doc["model"]["variants"])
        found = self.values("loading", "load_ready_s", lambda p: p["model_variant"])
        keys = [key for key in variants if (SUBJECT, key) in found]
        if not keys:
            raise MissingData("loading section: no measured variant")
        labels = [self.doc["model"]["variants"][key]["label"] for key in keys]
        gufo, llama = self.pair("loading", "load_ready_s",
                                lambda p: p["model_variant"], keys, "loading section")
        chart = self.throughput_chart("load-bars", "Ready by variant", "Variant",
                                      "Ready (s)", labels, gufo, llama,
                                      dashed=False, bar=True, tip_unit="s")
        return {"id": "loading", "title": "Loading time", "chart": chart,
                "table": self.table(
                    ["Variant", "Gufo (s)", "llama.cpp (s)", "Gain"],
                    "Loading time",
                    "Seconds until the engine is ready to receive input from a cold start",
                    labels, gufo, llama, lower_is_better=True)}

    def memory_section(self):
        workloads = [key for key in WORKLOAD_CHART
                     if (SUBJECT, key) in self.values(
                         "memory", "peak_device_memory_bytes",
                         lambda p: p["workload"])]
        if not workloads:
            raise MissingData("memory section: no measured workload")
        found = self.values("memory", "peak_device_memory_bytes",
                            lambda p: p["workload"])
        gufo_bytes, llama_bytes = self.pair(
            "memory", "peak_device_memory_bytes", lambda p: p["workload"],
            workloads, "memory section")
        gufo = [round(value / 2**30, 2) for value in gufo_bytes]
        llama = [round(value / 2**30, 2) for value in llama_bytes]
        chart = self.throughput_chart(
            "memory-bars", "Peak device memory by workload", "Workload", "GiB",
            [WORKLOAD_CHART[key] for key in workloads], gufo, llama,
            dashed=False, bar=True, tip_unit="GiB")
        return {"id": "memory", "title": "Memory occupation", "chart": chart,
                "table": self.table(
                    ["Workload", "Gufo (GiB)", "llama.cpp (GiB)", "Gain"],
                    "Memory occupation",
                    "Web search and RAG query workloads · single request · lower is better",
                    [WORKLOAD_ROW[key] for key in workloads], gufo, llama,
                    lower_is_better=True)}

    def hero(self):
        found = self.values("requests", "input_tok_s",
                            lambda p: p["concurrency"] if p["documents"] == 16 else None)
        concurrencies = sorted({key for _engine, key in found})
        headline_concurrency = concurrencies[-1]
        headline = found[(SUBJECT, headline_concurrency)]
        spark_values = [found[(SUBJECT, concurrency)] for concurrency in concurrencies]
        parity = parse_parity(self.doc["model"].get("notes", []))
        return {"boxes": [
            {"title": "Input throughput", "headline": fmt(headline),
             "unit": "tok/s", "sub": f"concurrency: {headline_concurrency}",
             "spark": {"labels": [str(c) for c in concurrencies],
                       "data": spark_values},
             "detail": "16-doc web search · ~128 tok/doc"},
            {"title": "Rank fidelity", "headline": parity["agreement_pct"] + "%",
             "sub": "rank flips: " + parity["rank_flips"]},
            {"title": "Spearman", "headline": parity["spearman"],
             "detail": "rank parity vs fp32 golden"},
            {"title": "Margin mean", "headline": parity["margin_mean"],
             "detail": "p99 margin: " + parity["margin_p99"]}]}

    def subject_run(self):
        for run in self.doc["runs"].values():
            if run["engine"] == SUBJECT and "extension" in run:
                return run
        raise MissingData("no subject run with an extension block")

    def data(self):
        run = self.subject_run()
        extension, host = run["extension"], self.doc["hosts"][run["host"]]
        date = max(r["date"] for r in self.doc["runs"].values()
                   if r["engine"] == SUBJECT)
        long_date = datetime.date.fromisoformat(date)
        memory_gib = host.get("memoryTotalBytes", 0) // 2**30
        host_bits = [f"{host.get('gpuName', 'GPU')} ({host.get('gpuArchitecture')})",
                     host.get("cpuModel", "CPU")]
        if memory_gib:
            host_bits.append(f"{memory_gib} GiB {host.get('memoryType', 'RAM')}")
        if host.get("rocmVersion"):
            host_bits.append(f"ROCm {host['rocmVersion']}")
        host_bits.append(f"{host.get('osName', 'Linux')} {host.get('kernelRelease', '')}".rstrip())
        return {
            "version": f"v0.6.0 generated from benchmarks.json (measured {date})",
            "hero": self.hero(),
            "pills": ["Single request", "Concurrent requests",
                      "Loading time", "Memory occupation"],
            "sections": [self.single_section(), self.concurrent_section(),
                         self.loading_section(), self.memory_section()],
            "title": "Qwen3-Reranker-4B",
            "subtitle": ("Qwen3-Reranker-4B served by gufo serve rerank through "
                         "the qwen3_reranker_4b extension on AMD Strix Halo "
                         "(gfx1151), scored off the yes/no rows of the "
                         "language-model head with shared-prefix dedup always on."),
            "meta": (f"Reranking · {self.doc['model']['format']} · "
                     f"{host['platform']} · measured "
                     f"{long_date:%B} {long_date.day}, {long_date.year}"),
            "identity": [
                {"dt": "Gufo", "dd": (f"{extension['name']} {extension['version']} "
                                      f"({extension['revision'][:7]}) · measured {date} · "
                                      f"Gufo {run['version'][:8]}")},
                {"dt": "Platform", "dd": host["platform"]},
                {"dt": "Host", "dd": " · ".join(host_bits)}]}


def render(benchmarks_path, template_path, out_path):
    with open(benchmarks_path, encoding="utf-8") as handle:
        doc = json.load(handle)
    data = Preview(doc).data()
    template = Path(template_path).read_text(encoding="utf-8")
    blob = "const DATA = " + json.dumps(data, indent=2, ensure_ascii=False) + ";"
    generated, count = DATA_MARKERS.subn(
        lambda m: m.group(1) + blob + m.group(3), template, count=1)
    if count != 1:
        raise MissingData(f"{template_path}: DATA markers not found")
    Path(out_path).write_text(generated, encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmarks", required=True)
    parser.add_argument("--template",
                        default="/app/build/reports/v060-bench-viz/preview.html")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        data = render(args.benchmarks, args.template, args.out)
    except (MissingData, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}: {data['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
