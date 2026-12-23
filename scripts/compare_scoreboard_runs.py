"""Compare extractor runs on the same input window, including unreadable frames."""

import argparse
import csv
import json
from pathlib import Path


def load(path):
    summary = json.loads((path / "summary.json").read_text())
    with (path / "observations.csv").open() as file:
        rows = list(csv.DictReader(file))
    return summary, rows, json.loads((path / "layout-observations.json").read_text())


def compare(reference, candidate):
    base, rows, layouts = reference
    current, other, fields = load(candidate)
    for key in (
        "source_size",
        "source_mtime_ns",
        "start_seconds",
        "requested_seconds",
        "config",
    ):
        if current[key] != base[key]:
            raise ValueError(f"Different {key} in {candidate}")
    if (
        not rows
        or len(rows) != len(other)
        or len(rows) != len(layouts)
        or len(rows) != len(fields)
    ):
        raise ValueError(f"Frame count mismatch in {candidate}")
    keys = ("clock_seconds", "period", "valid", "transition", "sequence_id")
    changed = []
    for a, b in zip(rows, other, strict=True):
        if a["video_seconds"] != b["video_seconds"]:
            raise ValueError(f"Timestamps differ at {a['video_seconds']}")
        if any(a[k] != b[k] for k in keys):
            changed.append(a["video_seconds"])
    return dict(
        run=candidate.name,
        seconds=round(current["wall_seconds"], 3),
        speedup=round(base["wall_seconds"] / current["wall_seconds"], 3),
        samples=len(rows),
        accepted=current["valid"],
        changed_rows=sum(a != b for a, b in zip(rows, other)),
        changed_layouts=sum(a != b for a, b in zip(layouts, fields)),
        changed_timeline_samples=len(changed),
        first_changes=changed[:10],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = load(args.baseline)
    for path in args.runs:
        print(json.dumps(compare(baseline, path)))
