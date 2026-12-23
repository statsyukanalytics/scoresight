"""Compare all fixed-layout benchmark variants, preserving abstentions."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


def compare(reference, candidate):
    valid = reference[:, 0] >= 0
    read = candidate[:, 0] >= 0
    same = (reference == candidate).all(axis=1)
    return {
        key: int(mask.sum())
        for key, mask in {
            "total": np.ones_like(valid),
            "visible_or_reference": valid,
            "accepted": read,
            "matched": valid & same,
            "missed": valid & ~read,
            "additional": ~valid & read,
            "conflicts": valid & read & ~same,
            "blank_agreement": ~valid & ~read,
        }.items()
    }


def game_results(work, game):
    data = np.load(work / f"{game}.npz")
    a = np.load(work / f"{game}-scan.npz")
    b = np.load(work / f"{game}-retry.npz")
    for other in (a, b):
        for k in ("pts", "size", "mtime", "boxes"):
            if not np.array_equal(other[k], data[k]):
                raise ValueError(f"{game} mismatch in {k}")
    pts = data["pts"]
    fixed = data["labels"][:, :2]
    pred = a["predictions"]
    primary = (pred[:, 2] >= 0.9999) & (pred[:, 3] == 1)
    readers = {
        "fixed": fixed,
        "hybrid": a["readings"],
        "retry": b["readings"],
        "student": np.where((pred[:, 3] == 1)[:, None], pred[:, :2], -1),
        "strict_student": np.where(primary[:, None], pred[:, :2], -1),
    }
    times = {
        name: float((work / f"{game}-{name}.time").read_text())
        for name in ("scan", "retry")
    }
    times["fixed"] = float(data["seconds"])
    info = dict(
        seconds=times,
        primary=int(primary.sum()),
        pp_frames=int(b["pp_frames"]),
        fixed={key: compare(fixed, v) for key, v in readers.items()},
    )
    automatic = np.load(work / f"{game}-auto.npy")
    ids = automatic[:, 0].astype(int)
    info["auto_windows"] = {
        k: compare(automatic[:, 1:], v[ids]) for k, v in readers.items()
    }
    manual = []
    for group in ("visual", "extra"):
        with (work / f"{game}-{group}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if not all(pts[int(row["index"])] == float(row["pts"]) for row in rows):
            raise ValueError("Visual sample timestamp mismatch")
        manual.extend(rows)
        idx = np.array([int(row["index"]) for row in rows])
        truth = np.array([[float(r["seconds"]), float(r["period"])] for r in rows])
        info[group] = {k: compare(truth, v[idx]) for k, v in readers.items()}
    idx = np.array([int(row["index"]) for row in manual])
    if len(set(idx)) != len(idx):
        raise ValueError("Overlapping visual samples")
    truth = np.array([[float(r["seconds"]), float(r["period"])] for r in manual])
    info["all_visual"] = {k: compare(truth, v[idx]) for k, v in readers.items()}
    with (work / f"{game}-timeline.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pts",
                "fixed_s",
                "fixed_period",
                "hybrid_s",
                "hybrid_period",
                "retry_s",
                "retry_period",
                "student_score",
                "student_eligible",
            ]
        )
        for t, v, x, y, z in zip(
            pts, fixed, a["readings"], b["readings"], pred, strict=True
        ):
            writer.writerow([t, *v, *x, *y, z[2], int(z[3])])
    return info


if __name__ == "__main__":
    work = Path(sys.argv[1])
    results = {g: game_results(work, g) for g in sys.argv[2:]}
    (work / "comparisons.json").write_text(json.dumps(results, indent=2))
    for game, info in results.items():
        print(game, info["seconds"], info["pp_frames"])
        for key in ("fixed", "auto_windows", "all_visual", "extra"):
            print(key, info[key]["retry"])
