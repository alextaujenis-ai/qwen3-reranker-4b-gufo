#!/usr/bin/env python3
"""Extract the inline /*DATA*/ blob of the approved preview into durable JSON.

The canonical v0.6.0 dashboard data lives INLINE in the approved template
(build/reports/v060-bench-viz/preview.html, r14); the on-disk viz-data
jsons drifted behind it. This tool lifts the blob verbatim: the extracted
object re-serializes byte-identically (json.dumps(data, indent=2,
ensure_ascii=False)), which is the proof the snapshot captured the whole
inline state with no reformatting.

Usage:
    extract_viz_data.py [--template PATH] [--out PATH]
"""
import argparse
import json
import re
import sys
from pathlib import Path

MARKER = re.compile(r"/\*DATA\*/\nconst DATA = (.*?);\n/\*END-DATA\*/", re.S)


def extract(template_text):
    """The parsed DATA object; ValueError when the blob is absent or lossy."""
    match = MARKER.search(template_text)
    if not match:
        raise ValueError("no /*DATA*/ ... /*END-DATA*/ const DATA blob found")
    blob = match.group(1)
    data = json.loads(blob)
    if json.dumps(data, indent=2, ensure_ascii=False) != blob:
        raise ValueError("round trip is not byte-identical; blob holds "
                         "content JSON cannot reproduce verbatim")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default=None,
                        help="approved preview.html carrying the DATA markers")
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args(argv)
    try:
        data = extract(Path(args.template).read_text(encoding="utf-8"))
    except OSError as error:
        print(f"error: cannot read template: {error}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"error: {args.template}: {error}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"wrote {args.out}: {data['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
