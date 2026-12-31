#!/usr/bin/env python3
"""Assemble docs/benchmarks.json from raw cert cells, validator-gated.

RAW CELL SCHEMA v060-raw-cell/1 (FROZEN — the cert playbook lane writes one
JSON file per cell into --raw-dir; the generator refuses anything else):

  cell = {
    "schema": "v060-raw-cell/1",
    "engine": "gufo" | "llama.cpp",
    "suite": "requests" | "requests-length" | "loading" | "memory",
    "params": { <exactly the suite axes, see SUITES below> },
    "metrics": { <exactly the suite metrics>:
                 {"value": number, "sd"?: number, "n"?: int, "digits"?: int} },
    "run": { "id": str, "engine": str, "version": str,   # gufo: full 40-hex host commit; llama: "b13368-7b923e60"
             "date": "YYYY-MM-DD", "host": str,
             "dirty"?: bool, "build"?: str, "command"?: [str], "notes"?: [str],
             "extension"?: {"name": "qwen3_reranker_4b", "version": "0.6.0",
                            "revision": "<40-hex>"} },   # subject only
    "host": { "id": str, "fields": { <host fingerprint scalars, incl
              "gpuArchitecture": "gfx1151", "platform": "Strix Halo"> } },
    "diagnostics"?: { <anything: p50_ms, peak_power_w, rank_order_identical,
                       top_k_agreement, ...> }  # the rank gate on requests cells
                                               # surfaces in run notes; rest ignored
    "notes"?: [str],                                           # appended to run notes
    "diagnostic"?: true          # smoke/diagnostic stamp: such a cell refuses the batch
  }

  parity = {"schema": "v060-raw-cell/1", "kind": "parity", "date": str,
            "spearman": num, "rank_flips": int, "agreement_pct": num,
            "margin_mean": num, "margin_p99": num}

Discriminator: "kind" == "parity", else a cell (must carry "suite"). Only this
schema id ingests: any other (or absent) schema in the raw dir prints a skip
notice and stays out, so build/manifest sidecars can share the directory.
Cells sharing a run.id must agree on every run field; cells sharing a
host.id must agree on every host field (idempotent re-runs, conflicts
refused). Output is deterministic: cells sorted by file name, results by
(params, engine). The --validate gate (and the `validate FILE` subcommand)
runs the pinned upstream validator from
build/reports/v060-bench-viz/wave1/upstream-validator through the registry
CLI offline (--gufo-dir); non-zero validator exit fails the build.

Usage:
    make_benchmarks_json.py --raw-dir DIR --out FILE [--validate]
    make_benchmarks_json.py validate FILE
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viz_common import fold_peaks, parity_notes

SCHEMA = "v060-raw-cell/1"
EXTENSION_NAME = "qwen3_reranker_4b"
EXTENSION_VERSION = "0.6.0"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
REGISTRY_PY = os.environ.get("VIZ_REGISTRY_PY", "/app/amd/gufo-extension/tools/registry.py")
VALIDATOR_DIR = os.environ.get("VIZ_VALIDATOR_DIR",
                               "/app/build/reports/v060-bench-viz/wave1/upstream-validator")

SUITES = {
    "requests": {
        "title": "Served request",
        "description": ("Median request latency (wall_s) and aggregate input "
                        "throughput (input_tok_s, usage.total_tokens over wall) "
                        "for the web-search (16 documents x ~128 tok) and RAG "
                        "(40 documents x ~1k tok) corpora across the concurrency "
                        "sweep, measured medians of the cert repeats."),
        "axes": ["documents", "concurrency"],
        "metrics": ["wall_s", "input_tok_s"],
        "display": {"units": {"input_tok_s": "ktok/s"}},
    },
    "requests-length": {
        "title": "Input throughput by input length",
        "description": ("Single-request input throughput across the document-length "
                        "sweep: 16 documents at 128..8192 tokens per document; the "
                        "input_tokens axis is the per-request total after "
                        "tokenization (16 x the per-document length)."),
        "axes": ["input_tokens"],
        "metrics": ["wall_s", "input_tok_s"],
        "display": {"units": {"input_tok_s": "ktok/s"}},
    },
    "loading": {
        "title": "Loading time",
        "description": ("Server launch to first HTTP 200 on /health, cold page "
                        "cache, exec-to-health, for the BF16 variant."),
        "axes": ["model_variant"],
        "metrics": ["load_ready_s"],
        "display": {},
    },
    "memory": {
        "title": "Memory occupation",
        "description": ("Peak device (GTT) memory per engine: the max sample over "
                        "the whole cert run window. The arena is pack-capped, so "
                        "the plateau is workload-independent - one honest number."),
        "axes": [],
        "metrics": ["peak_device_memory_bytes"],
        "display": {},
    },
}

MODEL = {
    "id": "qwen3-reranker-4b",
    "name": "Qwen3-Reranker-4B",
    "short": "Reranker 4B",
    "category": "reranker",
    "class": "companion",
    "summary": ("Qwen3-Reranker-4B served by `gufo serve rerank` through the "
                "qwen3_reranker_4b extension on AMD Strix Halo (gfx1151), scored "
                "off the `yes`/`no` rows of the language-model head with "
                "shared-prefix dedup always on."),
    "format": "Official BF16 safetensors",
    "variants": {"default": {"label": "BF16",
                             "description": ("Official BF16 safetensors; hipBLASLt "
                                             "plans warmed from the tuned plan database.")}},
}

ENGINES = {
    "gufo": {"name": "Gufo", "role": "subject"},
    "llama.cpp": {"name": "llama.cpp", "role": "reference",
                  "homepage": "https://github.com/ggml-org/llama.cpp"},
}

RUN_KEYS = {"id", "engine", "version", "date", "host", "dirty", "build", "command",
            "notes", "extension"}


class CellError(Exception):
    def __init__(self, filename, message):
        super().__init__(f"{filename}: {message}")


def check_cell(record, filename):
    if record.get("schema") != SCHEMA:
        raise CellError(filename, f"schema must be {SCHEMA!r}")
    suite_id = record.get("suite")
    spec = SUITES.get(suite_id)
    if spec is None:
        raise CellError(filename, f"unknown suite {suite_id!r}; "
                            f"choose {'|'.join(SUITES)}")
    engine = record.get("engine")
    if engine not in ENGINES:
        raise CellError(filename, f"unknown engine {engine!r}")
    if set(record.get("params", {})) != set(spec["axes"]) and not (
            suite_id == "memory" and set(record.get("params", {})) == {"workload"}):
        # the workload carve-out admits frozen legacy mem cells; they fold to
        # the single peak at build (viz_common.fold_peaks)
        raise CellError(filename, f"params keys must equal the {suite_id} axes "
                            f"{spec['axes']}, got {sorted(record.get('params', {}))}")
    metrics = record.get("metrics", {})
    if set(metrics) != set(spec["metrics"]):
        raise CellError(filename, f"metrics keys must equal {spec['metrics']}, "
                            f"got {sorted(metrics)}")
    run = record.get("run", {})
    if not isinstance(run, dict) or set(run) - RUN_KEYS or "id" not in run:
        raise CellError(filename, f"run must carry id and only keys from {sorted(RUN_KEYS)}")
    if run.get("engine") != engine:
        raise CellError(filename, "run.engine disagrees with the cell engine")
    if engine == "gufo":
        extension = run.get("extension")
        if not isinstance(extension, dict):
            raise CellError(filename, "a subject run carries extension "
                            "{name, version, revision}")
        if extension.get("name") != EXTENSION_NAME or extension.get("version") != EXTENSION_VERSION:
            raise CellError(filename, f"extension must name {EXTENSION_NAME} "
                                f"{EXTENSION_VERSION}")
        if not REVISION_RE.match(str(extension.get("revision", ""))):
            raise CellError(filename, "extension.revision must be the full "
                                "40-character measured commit")
    elif "extension" in run:
        raise CellError(filename, "a reference run carries no extension block")
    host = record.get("host", {})
    fields = host.get("fields", {}) if isinstance(host, dict) else {}
    if not host.get("id") or not isinstance(fields, dict) or not fields:
        raise CellError(filename, "host must carry id and fields")
    if fields.get("gpuArchitecture") != "gfx1151":
        raise CellError(filename, "host.fields.gpuArchitecture must be gfx1151")
    if fields.get("platform") != "Strix Halo":
        raise CellError(filename, f"host.fields.platform must be 'Strix Halo', "
                            f"got {fields.get('platform')!r}")


def check_parity(record, filename):
    required = {"date", "spearman", "rank_flips", "agreement_pct",
                "margin_mean", "margin_p99"}
    missing = required - set(record)
    if missing:
        raise CellError(filename, f"parity record missing {sorted(missing)}")


def merge(target, incoming, filename, what, key):
    if key in target and target[key] != incoming:
        raise CellError(filename, f"conflicting {what} records for id {key!r}: "
                            f"{sorted(set(target[key]) ^ set(incoming)) or 'field values differ'}")
    if key not in target:
        target[key] = incoming


def load_cells(raw_dir):
    cells, parity_records, runs, hosts = [], [], {}, {}
    diagnostic_files = []
    for path in sorted(Path(raw_dir).iterdir()):
        if path.suffix != ".json":
            continue
        if path.name.endswith((".client.json", ".spec.json")):
            continue  # cert harvest sidecars: harness client output and stamp specs
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise CellError(path.name, str(error))
        found_schema = record.get("schema") if isinstance(record, dict) else None
        if found_schema != SCHEMA:
            # Whitelist by schema id: only raw cells (and parity records, which
            # carry it too) ingest. Anything else is a sidecar - skipped loudly.
            print(f"skip {path.name}: schema {found_schema!r} is not {SCHEMA!r}",
                  file=sys.stderr)
            continue
        if record.get("diagnostic"):
            diagnostic_files.append(path.name)
            continue
        if record.get("kind") == "parity":
            check_parity(record, path.name)
            parity_records.append(record)
            continue
        check_cell(record, path.name)
        cells.append((path.name, record))
        run = dict(record["run"])
        run.pop("id")
        run.setdefault("notes", [])
        run["notes"] = list(run["notes"]) + list(record.get("notes", []))
        merge(runs, run, path.name, "run", record["run"]["id"])
        merge(hosts, record["host"]["fields"], path.name, "host", record["host"]["id"])
    if diagnostic_files:
        raise CellError("<batch>", "diagnostic cells cannot enter a cert assembly: "
                        + ", ".join(diagnostic_files))
    return cells, parity_records, runs, hosts


def rank_axis_notes(cells, runs):
    """Surface the harness rank gate (owner F-12: rank_order_identical +
    top_k_agreement) on each engine's requests run. Tri-state like the
    harness: a verdict when every cell measured one, 'unmeasured' when not."""
    by_run = {}
    for _name, record in cells:
        if record["suite"] == "requests":
            by_run.setdefault(record["run"]["id"], []).append(
                record.get("diagnostics") or {})
    for run_id, diags in sorted(by_run.items()):
        verdicts = [d.get("rank_order_identical") for d in diags]
        agreements = [a for d in diags for a in
                      (d["top_k_agreement"] if isinstance(d.get("top_k_agreement"), list)
                       else [d["top_k_agreement"]] if d.get("top_k_agreement") is not None
                       else [])]
        if verdicts and all(v is not None for v in verdicts):
            note = ("rank axis: rank_order_identical="
                    + ("true" if all(verdicts) else "false")
                    + (f", top_k_agreement={round(sum(agreements) / len(agreements), 6)}"
                       if agreements else "")
                    + f" ({len(diags)} requests cells vs the captured reference)")
        else:
            note = (f"rank axis: unmeasured ({len(diags)} requests cells; no rank "
                    f"verdict for these corpus bytes - reference unset or sha-mismatched)")
        runs[run_id].setdefault("notes", []).append(note)


def build_document(cells, parity_records, runs, hosts):
    rank_axis_notes(cells, runs)
    for run_id, run in runs.items():
        if not run["notes"]:
            run.pop("notes")
    suites = []
    seen_rows = {}
    for suite_id, spec in SUITES.items():
        pairs = [(name, record) for name, record in cells if record["suite"] == suite_id]
        if suite_id == "memory":
            # ONE memory metric per engine (owner decision): mem_peak cells arrive
            # already single; frozen legacy workload harvests collapse here to
            # their max - presentation-side fold of existing honest data, the
            # raw cells on disk stay untouched.
            names = {(record["engine"],
                     record["metrics"]["peak_device_memory_bytes"]["value"]): name
                     for name, record in pairs}
            pairs = [(names[(record["engine"],
                             record["metrics"]["peak_device_memory_bytes"]["value"])],
                     record)
                     for record in fold_peaks([record for _name, record in pairs])]
        results = []
        for name, record in pairs:
            row_key = (record["engine"], json.dumps(record["params"], sort_keys=True))
            if row_key in seen_rows:
                raise CellError(name, f"duplicate result for engine {record['engine']} "
                                f"at params {record['params']}")
            seen_rows[row_key] = True
            result = {"engine": record["engine"], "params": record["params"],
                      "status": "measured", "metrics": record["metrics"],
                      "run": record["run"]["id"]}
            results.append(result)
        if not results:
            continue
        order = {axis: index for index, axis in enumerate(spec["axes"])}
        results.sort(key=lambda r: (tuple(str(r["params"][axis]) for axis in order),
                                    r["engine"]))
        suite = {"id": suite_id, "title": spec["title"],
                 "description": spec["description"], "fixed": {},
                 "axes": spec["axes"], "metrics": spec["metrics"],
                 "compare": "llama.cpp", "results": results}
        if spec["display"]:
            suite["display"] = spec["display"]
        suites.append(suite)
    if not any(r["engine"] == "gufo" for s in suites for r in s["results"]):
        raise CellError("<batch>", "no measured subject (gufo) result; a file of "
                        "reference numbers measures nothing of the extension")
    model = dict(MODEL)
    if parity_records:
        model["notes"] = parity_notes(parity_records[-1])
    return {"schema": "gufo-benchmarks/2", "model": model, "hosts": hosts,
            "engines": ENGINES, "runs": runs, "suites": suites}


def validate(path):
    """The pinned upstream validator, offline; True on PASS."""
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp)
        (fixture / "tools/gufo/benchmarks").mkdir(parents=True)
        (fixture / "schemas").mkdir()
        shutil.copy(Path(VALIDATOR_DIR) / "core.py", fixture / "tools/gufo/benchmarks/core.py")
        shutil.copy(Path(VALIDATOR_DIR) / "benchmark-metrics.json",
                    fixture / "schemas/benchmark-metrics.json")
        result = subprocess.run(
            [sys.executable, REGISTRY_PY, "benchmarks", str(path),
             EXTENSION_NAME, EXTENSION_VERSION, "--gufo-dir", str(fixture)],
            capture_output=True, text=True)
        print(result.stdout, end="")
        print(result.stderr, file=sys.stderr, end="")
        return result.returncode == 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["validate"],
                        help="validate FILE only (no generation)")
    parser.add_argument("file", nargs="?", help="FILE for the validate command")
    parser.add_argument("--raw-dir", help="directory of raw cell JSONs")
    parser.add_argument("--out", help="benchmarks.json to write")
    parser.add_argument("--validate", action="store_true",
                        help="gate the generated file through the pinned validator")
    args = parser.parse_args(argv)
    if args.command == "validate":
        if not args.file:
            parser.error("validate needs FILE")
        return 0 if validate(args.file) else 1
    if not (args.raw_dir and args.out):
        parser.error("generation needs --raw-dir and --out")
    try:
        cells, parity_records, runs, hosts = load_cells(args.raw_dir)
        document = build_document(cells, parity_records, runs, hosts)
    except CellError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    # Write, gate, then move: a validator-refused document never lands at --out.
    out_path = Path(args.out)
    staged = out_path.with_name(out_path.name + ".staged")
    staged.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    try:
        if args.validate and not validate(staged):
            return 1
        os.replace(staged, out_path)
    finally:
        staged.unlink(missing_ok=True)
    rows = sum(len(s["results"]) for s in document["suites"])
    print(f"wrote {args.out}: {len(cells)} cells, {rows} results, "
          f"{len(runs)} runs, {len(hosts)} hosts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
