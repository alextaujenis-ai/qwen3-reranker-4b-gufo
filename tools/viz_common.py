#!/usr/bin/env python3
"""Shared vocabulary for the v0.6.0 bench pipeline: number formatting, gain
math, the parity-note format, and the preview DATA markers.

One home per concept: make_benchmarks_json.py writes the parity notes with
parity_notes(); make_preview.py reads them back with parse_parity() and
renders table cells with fmt() and the Gain column with gain(). The rules
reproduce the approved r14 dashboard byte-for-byte (map-preview.md §5):
pre-formatted cell strings keep the literal decimals of the stored value
(1105 -> "1,105", 105.0 -> "105.0"), gains are signed one-decimal percents
with subject/reference for higher-is-better and reference/subject for lower.
"""
import re

DATA_MARKERS = re.compile(r"(/\*DATA\*/\n)(const DATA = .*?;)(\n/\*END-DATA\*/)", re.S)

PARITY_SPEARMAN = re.compile(
    r"Spearman (\d+(?:\.\d+)?), rank flips (\d+) \((\d+)% rank agreement\)")
PARITY_MARGIN = re.compile(r"mean (\d+(?:\.\d+)?), p99 (\d+(?:\.\d+)?)")


def fmt(value):
    """Thousands-separated string preserving the value's literal decimals."""
    text = repr(value) if isinstance(value, float) else str(value)
    if "e" in text or "E" in text:
        raise ValueError(f"no scientific notation in display values: {value!r}")
    sign, _, rest = text.rpartition("-") if text.startswith("-") else ("", "", text)
    integer, dot, fraction = rest.partition(".")
    return f"{sign}{int(integer):,}{dot}{fraction}"


def gain(subject, reference, lower_is_better=False):
    """The dashboard Gain cell: +x.x% / -x.x%, derived, never stored."""
    ratio = reference / subject if lower_is_better else subject / reference
    percent = round((ratio - 1.0) * 100.0, 1) + 0.0
    return f"{'-' if percent < 0 else '+'}{abs(percent):.1f}%"


def parity_notes(record):
    """model.notes lines carrying the golden-parity facts (the site has no
    structured home for them; map-flashnext §6)."""
    return [
        "Golden parity vs the fp32 reference: Spearman {spearman}, rank flips "
        "{rank_flips} ({agreement_pct}% rank agreement). Measured {date} with "
        "tools/compare_ref.py.".format(**record),
        "Score margin vs fp32 golden: mean {margin_mean}, p99 {margin_p99}.".format(**record),
    ]


def fold_peaks(records):
    """Collapse memory rows to ONE per engine: the row carrying the max
    peak_device_memory_bytes, with its params emptied. The arena plateau is
    pack-capped and workload-independent (the cert's 16-doc and 40-doc peaks
    are byte-identical), so workload rows - frozen legacy harvests included -
    measure the same number twice; this is the single home of that fold."""
    best = {}
    for record in records:
        engine = record["engine"]
        peak = record["metrics"]["peak_device_memory_bytes"]["value"]
        if engine not in best or peak > \
                best[engine]["metrics"]["peak_device_memory_bytes"]["value"]:
            best[engine] = record
    return [dict(record, params={}) for _engine, record in sorted(best.items())]


def parse_parity(notes):
    """The five parity facts as strings, recovered from model.notes."""
    text = "\n".join(notes)
    spearman = PARITY_SPEARMAN.search(text)
    margin = PARITY_MARGIN.search(text)
    if not spearman or not margin:
        raise KeyError("model.notes carries no parsable parity facts")
    return {"spearman": spearman.group(1), "rank_flips": spearman.group(2),
            "agreement_pct": spearman.group(3),
            "margin_mean": margin.group(1), "margin_p99": margin.group(2)}
