"""Experimental 720p fixed-layout hockey clock benchmark. Never publishes output."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.scoreboard.acceleration import RoleReader, frame_stream
from studio.scoreboard.field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS
from studio.scoreboard.ppocr_engine import Recognizer, SMALL
from studio.scoreboard.readings import parse_reading

# Source identifier, layout, split. All rectangle coordinates refer to 1280x720.
GAMES = {
    "col-tor": ("16834426374828", "tsn", "train"),
    "fla-cbj": ("16834992409260", "espn", "train"),
    "det-stl": ("16834499381932", "tnt", "train"),
    "min-mtl": ("16834514717356", "tsn", "train"),
    "pit-ana": (None, "pit", "train"),
    "njd-wpg": ("16834498726572", "tsn", "test"),
    "nsh-lak": ("16834993523372", "espn", "test"),
    "wsh-ott": ("16834515045036", "wsh", "test"),
}
BOXES = {
    "tsn": ((75, 61, 65, 23), (87, 81, 42, 21)),
    "espn": ((101, 78, 63, 29), (109, 43, 45, 28)),
    "tnt": ((246, 64, 62, 26), (252, 43, 46, 23)),
    "pit": ((229, 49, 64, 31), (239, 74, 43, 27)),
    "wsh": ((222, 68, 76, 29), (234, 34, 50, 30)),
}


def source(args, game):
    key, layout, split = GAMES[game]
    if key:
        (path,) = args.directory.glob(f"*{key}*.mp4")
    else:
        path = args.pittsburgh
    return path, BOXES[layout]


def batches(args, game, log, batch_size):
    path, boxes = source(args, game)
    x = min(b[0] for b in boxes) // 2 * 2
    y = min(b[1] for b in boxes) // 2 * 2
    w = (max(b[0] + b[2] for b in boxes) - x + 1) // 2 * 2
    h = (max(b[1] + b[3] for b in boxes) - y + 1) // 2 * 2
    vf = (
        "select='gte(t,0)*(isnan(prev_selected_t)+gte(t-prev_selected_t,0.5))',"
        f"hwdownload,format=nv12,crop={w}:{h}:{x}:{y},showinfo=checksum=0"
    )
    cmd = [
        args.ffmpeg,
        "-hide_banner",
        "-nostats",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(path),
        "-an",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with (
        log.open("wb") as err,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc,
    ):
        frames = frame_stream(proc, w * h * 3, 256)
        crops = []
        try:
            for raw in frames:
                image = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                crops.extend(
                    image[b - y : b - y + bh, a - x : a - x + bw]
                    for a, b, bw, bh in boxes
                )
                if len(crops) == batch_size * 2:
                    yield crops
                    crops = []
            if crops:
                yield crops
            if proc.wait():
                raise RuntimeError(log.read_text(errors="replace")[-900:])
        finally:
            frames.close()


def timestamps(log, n):
    pts = np.array(
        [float(v) for v in re.findall(rb"\bpts_time:([\d.eE+-]+)", log.read_bytes())]
    )
    if len(pts) != n or not n or not np.all(np.diff(pts) > 0):
        raise ValueError(f"{len(pts)} timestamps for {n} samples")
    return pts


def inputs(crops):
    return np.stack(
        [cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (96, 32)) for c in crops]
    ).reshape(-1, 2, 32, 96)


def teacher():
    os.environ["SCORESIGHT_DEVICE"] = "cuda"
    rec = Recognizer(SMALL)
    if not rec.load():
        raise RuntimeError(rec.error)
    return RoleReader(rec, gather=True)


def baseline(args):
    reader = teacher()
    for game in args.games:
        dest = args.output / f"{game}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        log = dest.with_suffix(".log")
        images, results = [], []
        start = time.perf_counter()
        for crops in batches(args, game, log, 16):
            images.append(inputs(crops))
            values = reader.recognize(
                crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * (len(crops) // 2)
            )
            for (clock, cc), (period, pc) in zip(values[::2], values[1::2]):
                seconds, p, valid = parse_reading(
                    clock, period, min(cc or 0, pc or 0), 0.9
                )
                results.append(
                    [seconds if valid else -1, p if valid else -1, cc or 0, pc or 0]
                )
            if len(results) % 1024 == 0:
                print(
                    game,
                    len(results),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        elapsed = time.perf_counter() - start
        pts = timestamps(log, len(results))
        path, boxes = source(args, game)
        labels = np.array(results)
        np.savez(
            dest,
            images=np.concatenate(images),
            labels=labels,
            pts=pts,
            seconds=elapsed,
            boxes=boxes,
            size=path.stat().st_size,
            mtime=path.stat().st_mtime_ns,
        )
        print(
            "done", game, len(pts), int((labels[:, 0] >= 0).sum()), elapsed, flush=True
        )


def train(args):
    import torch
    from torch import nn

    torch.manual_seed(1234)
    data, targets = [], []
    manifest = {}
    for game, (_, layout, split) in GAMES.items():
        if split != "train":
            continue
        with np.load(args.output / f"{game}.npz") as baseline_data:
            images = baseline_data["images"]
            s, p, cc, pc = baseline_data["labels"].T
            valid = (
                (s >= 60)
                & (s < 1200)
                & (s % 1 == 0)
                & (p >= 1)
                & (p <= 3)
                & (cc >= 0.98)
                & (pc >= 0.90)
            )
            m = (s // 60).astype(int)
            sec = (s % 60).astype(int)
            y = np.stack(
                [m // 10, m % 10, sec // 10, sec % 10, p - 1, valid], 1
            ).astype(np.int64)
            y[~valid, :5] = -100
            manifest[game] = dict(
                samples=len(y), positive=int(valid.sum()), layout=layout
            )
            print(game, manifest[game], flush=True)
            data.append(images)
            targets.append(y)
    x = torch.from_numpy(np.concatenate(data)).cuda()
    labels = torch.from_numpy(np.concatenate(targets)).cuda()
    del data, targets
    net = nn.Sequential(
        nn.Conv2d(2, 24, 3, 2, 1),
        nn.BatchNorm2d(24),
        nn.ReLU(),
        nn.Conv2d(24, 48, 3, 2, 1),
        nn.BatchNorm2d(48),
        nn.ReLU(),
        nn.Conv2d(48, 64, 3, 2, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Flatten(),
        nn.Dropout(0.15),
        nn.Linear(64 * 4 * 12, 60),
        nn.Unflatten(1, (6, 10)),
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    for epoch in range(20):
        total = torch.zeros((), device="cuda")
        for idx in torch.randperm(len(x), device="cuda").split(256):
            batch = x[idx].float() / 255
            gain = 0.92 + 0.16 * torch.rand((len(idx), 1, 1, 1), device="cuda")
            pred = net((batch * gain).clamp(0, 1))
            loss = nn.functional.cross_entropy(
                pred.flatten(0, 1), labels[idx].flatten()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        sched.step()
        print(epoch + 1, "loss", float(total) / len(x), flush=True)
    net.eval()
    torch.jit.trace(net, x[:1].float() / 255).save(str(args.output / "multiclock.pt"))
    (args.output / "training.json").write_text(json.dumps(manifest, indent=2))


def predict(net, images):
    import torch

    with torch.inference_mode():
        probs, chars = (
            net(torch.from_numpy(images).cuda().float() / 255).softmax(-1).max(-1)
        )
        a, b, c, d, period, valid = chars.T.cpu().numpy()
        seconds = (10 * a + b) * 60 + 10 * c + d
        confidence = probs.min(1).values.cpu().numpy()
        eligible = (
            (valid == 1) & (period < 3) & (c < 6) & (seconds >= 60) & (seconds < 1200)
        )
        return np.stack((seconds, period + 1, confidence, eligible), 1)


def score(labels, predicted, threshold):
    mask = (predicted[:, 3] == 1) & (predicted[:, 2] >= threshold)
    valid = labels[:, 0] >= 0
    same = (predicted[:, :2] == labels[:, :2]).all(1)
    return dict(
        samples=len(valid),
        teacher_valid=int(valid.sum()),
        proposals=int(mask.sum()),
        matches=int((mask & same).sum()),
        conflicts=int((mask & valid & ~same).sum()),
        extra=int((mask & ~valid).sum()),
        missed=int((~mask & valid).sum()),
    )


def retry_periods(reader, crops, values):
    """Re-read ambiguous period glyphs without lowering the acceptance threshold."""
    indices, variants = [], []
    for i in range(1, len(values), 2):
        clock, cc = values[i - 1]
        period, pc = values[i]
        _, _, plausible = parse_reading(clock, period, cc or 0, 0.98)
        if not plausible or (pc or 0) >= 0.90:
            continue
        image = crops[i]
        indices.append(i)
        variants.extend(
            cv2.copyMakeBorder(image, y, y, x, x, cv2.BORDER_REPLICATE)
            for y, x in ((3, 3), (5, 5), (4, 0), (0, 4))
        )
    if not indices:
        return
    retried = reader.recognize(variants, [PERIOD_CHARACTERS] * len(variants))
    for j, i in enumerate(indices):
        previous = parse_reading("1:00", values[i][0], 1, 0.9)[1]
        confident = [(t, c) for t, c in retried[4 * j : 4 * j + 4] if (c or 0) >= 0.9]
        if confident and all(
            parse_reading("1:00", t, c, 0.9)[1] == previous for t, c in confident
        ):
            values[i] = max(confident, key=lambda item: item[1])


def scan(args):
    # Only highly confident whole-second predictions can bypass PP-OCR.
    # Blank, ambiguous and fractional clocks still go to the original recognizer.
    import torch

    start = time.perf_counter()
    net = torch.jit.load(str(args.output / "multiclock.pt"), map_location="cuda").eval()
    reader = teacher()
    if len(args.games) != 1:
        raise ValueError("Run one held-out game per process for cold-start timing")
    (game,) = args.games
    if GAMES[game][2] != "test":
        raise ValueError("Benchmarks require a held-out game")
    path, boxes = source(args, game)
    suffix = "retry" if args.retry else ("verified" if args.verify_all else "scan")
    dest = args.output / f"{game}-{suffix}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    log = dest.with_suffix(".log")
    proposals, readings = [], []
    pp_frames = 0
    for crops in batches(args, game, log, 16):
        pred = predict(net, inputs(crops))
        proposals.append(pred)
        decisions = pred[:, :2].copy()
        fallback = np.flatnonzero(
            (pred[:, 3] == 0) | (pred[:, 2] < 0.9999) | args.verify_all
        )
        if len(fallback):
            # Preserve PP-OCR batch shape and order on mixed batches. Removing
            # even one pair can move a borderline score across the threshold.
            if args.retry:
                fallback = np.arange(len(pred))
            pp_frames += len(fallback)
            uncertain = [crops[2 * i + j] for i in fallback for j in (0, 1)]
            values = reader.recognize(
                uncertain, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(fallback)
            )
            if args.retry:
                retry_periods(reader, uncertain, values)
            for i, (clock, cc), (period, pc) in zip(
                fallback, values[::2], values[1::2], strict=True
            ):
                seconds, p, valid = parse_reading(
                    clock, period, min(cc or 0, pc or 0), 0.9
                )
                if valid:
                    decisions[i] = (seconds, p)
                elif args.verify_all or not (pred[i, 3] and pred[i, 2] >= 0.9999):
                    decisions[i] = (-1, -1)
        readings.extend(decisions)
        if len(readings) % 2048 == 0:
            print(
                game, len(readings), round(time.perf_counter() - start, 2), flush=True
            )
    pts = timestamps(log, len(readings))
    predictions = np.concatenate(proposals)
    np.savez(
        dest,
        predictions=predictions,
        readings=readings,
        pts=pts,
        boxes=boxes,
        pp_frames=pp_frames,
        size=path.stat().st_size,
        mtime=path.stat().st_mtime_ns,
    )
    elapsed = time.perf_counter() - start
    print(game, "scan seconds", elapsed)
    dest.with_suffix(".time").write_text(str(elapsed))


def evaluate(args):
    import torch

    net = torch.jit.load(str(args.output / "multiclock.pt"), map_location="cuda").eval()
    results = {}
    for game in args.games:
        if GAMES[game][2] != "test":
            raise ValueError("Held-out games only")
        with np.load(args.output / f"{game}.npz") as stored:
            labels = stored["labels"]
            images = stored["images"]
            pred = np.concatenate(
                [predict(net, images[i : i + 256]) for i in range(0, len(images), 256)]
            )
            report = {str(t): score(labels, pred, t) for t in (0, 0.99, 0.9999)}
            report["fixed_seconds"] = float(stored["seconds"])
            dest = args.output / f"{game}-scan.npz"
            if dest.exists():
                with np.load(dest) as scan_data:
                    for key in ["pts", "boxes", "size", "mtime"]:
                        if not np.array_equal(stored[key], scan_data[key]):
                            raise ValueError(f"{game}: different {key}")
                    report["scan_seconds"] = float(
                        dest.with_suffix(".time").read_text()
                    )
                    hybrid = scan_data["readings"]
                    report["hybrid_differences"] = int(
                        (hybrid != labels[:, :2]).any(1).sum()
                    )
                    report["hybrid"] = score(
                        labels,
                        np.column_stack(
                            [hybrid, np.ones(len(hybrid)), hybrid[:, 0] >= 0]
                        ),
                        0,
                    )
                    report["online"] = score(labels, scan_data["predictions"], 0.9999)
            print(game, report, flush=True)
            results[game] = report
            np.save(args.output / f"{game}-predictions.npy", pred)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))


def audit(args):
    """Compare matched short windows using the default automatic layout reader."""
    from studio.scoreboard.auto_fields import AutoReader
    from studio.scoreboard.auto_layout import detector

    reader = teacher().original
    for game in args.games:
        if GAMES[game][2] != "test":
            raise ValueError("Audit only held-out games")
        path, _ = source(args, game)
        stored = np.load(args.output / f"{game}.npz")
        pts = stored["pts"]
        reference = stored["labels"][:, :2]
        matched = []
        for base in np.linspace(300, pts[-1] - 120, 12):
            first = int(np.searchsorted(pts, base))
            chosen = pts[first : first + 32]
            # These source videos have 90 kHz time bases. Seek before the
            # window and select the exact frames recorded by the full scan.
            expr = "+".join(f"eq(pts,{round(t * 90000)})" for t in chosen)
            command = [
                args.ffmpeg,
                "-hide_banner",
                "-nostats",
                "-copyts",
                "-start_at_zero",
                "-ss",
                str(base - 1),
                "-t",
                "20",
                "-i",
                str(path),
                "-an",
                "-vf",
                f"select='{expr}',showinfo=checksum=0",
                "-frames:v",
                str(len(chosen)),
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            log = args.output / f"{game}-audit-{first}.log"
            with log.open("wb") as err:
                buf = subprocess.check_output(command, stderr=err)
            if not np.array_equal(timestamps(log, len(chosen)), chosen):
                raise ValueError("Window timestamps differ")
            frames = np.frombuffer(buf, np.uint8).reshape(len(chosen), 720, 1280, 3)
            auto = AutoReader(detector(), reader)
            for i in range(0, len(frames), 16):
                for j, ((clock, period), _) in enumerate(
                    auto.read_many(list(frames[i : i + 16]))
                ):
                    seconds, p, valid = parse_reading(
                        clock[0], period[0], min(clock[1] or 0, period[1] or 0), 0.9
                    )
                    matched.append(
                        (first + i + j, seconds if valid else -1, p if valid else -1)
                    )
        results = np.array(matched)
        np.save(args.output / f"{game}-auto.npy", results)
        fixed = reference[results[:, 0].astype(int)]
        automatic = results[:, 1:]
        print(
            game,
            "auto vs fixed",
            len(results),
            "auto only",
            int(((automatic[:, 0] >= 0) & (fixed[:, 0] < 0)).sum()),
            "fixed only",
            int(((automatic[:, 0] < 0) & (fixed[:, 0] >= 0)).sum()),
            "conflicts",
            int(
                (
                    (automatic[:, 0] >= 0)
                    & (fixed[:, 0] >= 0)
                    & (fixed != automatic).any(1)
                ).sum()
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["baseline", "train", "scan", "evaluate", "audit"]
    )
    parser.add_argument("games", nargs="*")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--pittsburgh",
        type=Path,
        default=Path("output/pit-ana-20261116-recovery/source.mp4"),
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Send all crops to PP-OCR for a shadow comparison",
    )
    parser.add_argument(
        "--retry", action="store_true", help="Retry rejected period glyphs with padding"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    globals()[args.mode](args)


if __name__ == "__main__":
    main()
