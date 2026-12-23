"""Local experiment: learn M:SS/MM:SS from high-confidence ScoreSight pseudo-labels."""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


def samples(video, result, ffmpeg, output):
    with (result / "observations.csv").open() as file:
        rows = list(csv.DictReader(file))
    layouts = json.loads((result / "layout-observations.json").read_text())
    summary = json.loads((result / "summary.json").read_text())
    if (
        summary["source_size"] != video.stat().st_size
        or summary["source_mtime_ns"] != video.stat().st_mtime_ns
        or summary["start_seconds"]
        or summary["requested_seconds"] is not None
    ):
        raise ValueError("Expected the same source and a complete game scan")
    config = summary["config"]
    width, height = config["width"], config["height"]
    vf = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{1 / config['sample_hz']})',showinfo"
    command = [
        ffmpeg,
        "-nostats",
        "-i",
        str(video),
        "-an",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    images, labels, times = [], [], []
    with (
        (output / "decode.log").open("w+") as log,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as proc,
    ):
        for row, layout in zip(rows, layouts, strict=True):
            raw = proc.stdout.read(width * height)
            if len(raw) != width * height:
                raise ValueError("Short video")
            text = row["clock_raw"]
            if (
                row["valid"] != "True"
                or float(row["clock_confidence"]) < 0.99
                or not re.fullmatch(r"[0-9]{1,2}:[0-5][0-9]", text)
                or not layout["fields"]
            ):
                continue
            x, y, w, h = layout["fields"][0]
            frame = np.frombuffer(raw, np.uint8).reshape(height, width)
            images.append(cv2.resize(frame[y : y + h, x : x + w], (96, 32)))
            labels.append([int(c) for c in text.replace(":", "").zfill(4)])
            times.append(float(row["video_seconds"]))
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Video length mismatch or FFmpeg failure")
        log.seek(0)
        pts = [float(t) for t in re.findall(r"\bpts_time:([\d.eE+-]+)", log.read())]
        if pts != [float(r["video_seconds"]) for r in rows] or pts != [
            item["video_seconds"] for item in layouts
        ]:
            raise ValueError("Unaligned timestamps")
    np.savez(output / "crops.npz", images=images, labels=labels, times=times)


def train(output):
    torch.manual_seed(42)
    data = np.load(output / "crops.npz")
    x = torch.tensor(data["images"], device="cuda").float()[:, None] / 255
    y = torch.tensor(data["labels"], device="cuda")
    train_ids = torch.tensor(np.where(data["times"] >= 650)[0], device="cuda")
    test = torch.tensor(data["times"] < 600, device="cuda")
    net = nn.Sequential(
        nn.Conv2d(1, 16, 3, 2, 1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 4 * 12, 40),
        nn.Unflatten(1, (4, 10)),
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(30):
        net.train()
        for ids in train_ids[torch.randperm(len(train_ids))].split(128):
            loss = nn.functional.cross_entropy(
                net(x[ids]).flatten(0, 1), y[ids].flatten()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        crops = x[test]
        probs, digits = net(crops).softmax(-1).max(-1)
        agree = (digits == y[test]).all(1)
        high = probs.min(1).values >= 0.99
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(100):
            net(crops)
        end.record()
        torch.cuda.synchronize()
        print(
            dict(
                train=len(train_ids),
                held_out=len(crops),
                exact=int(agree.sum()),
                confident=int(high.sum()),
                confident_errors=int((high & ~agree).sum()),
                ms_per_batch=start.elapsed_time(end) / 100,
            )
        )
        torch.jit.trace(net, crops[:1]).save(str(output / "clock.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    samples(args.video, args.result, args.ffmpeg, args.output)
    train(args.output)
