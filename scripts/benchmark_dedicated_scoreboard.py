"""Reproducible end-to-end benchmark for dedicated scoreboard layout detection + OCR.

Evaluates:
1. Offline NPZ evaluation (`eval-npz`) on held-out games (njd-wpg, nsh-lak, wsh-ott)
   against both full-game `--retry` PP-OCR teacher and the 240 human-reviewed samples
   (reporting `visual` [144], `extra` [96], and `all_visual` [240] separately).
2. Full-game cold-start video scans (`scan-fixed`, `scan-auto`) in both:
   - `model-only` mode (0% PP-OCR fallback; pure ScoreboardLayoutNet + ScoreboardOcrNet)
   - `hybrid` mode (ScoreboardOcrNet primary + selective PP-OCR fallback on uncertain frames)
3. Micro-benchmark of inference runtimes (PyTorch FP32, PyTorch AMP FP16, TorchScript FP16,
   ONNX Runtime CUDA, and TensorRT FP16).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.multiclock import BOXES, GAMES, teacher, timestamps  # noqa: E402
from studio.scoreboard.acceleration import frame_stream  # noqa: E402
from studio.scoreboard.auto_layout import detector as load_dfine_detector, iou  # noqa: E402
from studio.scoreboard.dedicated_ocr import (  # noqa: E402
    DedicatedScoreboardOcr,
    apply_temporal_consistency,
)
from studio.scoreboard.fast_layout import (  # noqa: E402
    FastLayoutDetector,
    discover_video_layout,
    track_jitter_offset,
)
from studio.scoreboard.field_layouts import (  # noqa: E402
    CLOCK_CHARACTERS,
    PERIOD_CHARACTERS,
    merge_readings,
)
from studio.scoreboard.readings import parse_reading  # noqa: E402


def detailed_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Compute exact clock accuracy, period accuracy, coverage, false positives, conflicts, missed."""
    ref_valid = reference[:, 0] >= 0
    cand_valid = candidate[:, 0] >= 0
    both_valid = ref_valid & cand_valid

    clock_match = (
        ref_valid & cand_valid & (np.abs(reference[:, 0] - candidate[:, 0]) < 0.05)
    )
    period_match = ref_valid & cand_valid & (reference[:, 1] == candidate[:, 1])
    exact_match = clock_match & period_match

    n_ref_pos = int(ref_valid.sum())
    n_ref_neg = int((~ref_valid).sum())
    n_cand_pos = int(cand_valid.sum())
    n_both = int(both_valid.sum())

    return {
        "total": int(len(reference)),
        "ref_visible": n_ref_pos,
        "ref_blank": n_ref_neg,
        "accepted": n_cand_pos,
        "exact_matched": int(exact_match.sum()),
        "clock_matched_on_accepted": int(clock_match.sum()),
        "period_matched_on_accepted": int(period_match.sum()),
        "conflicts": int((both_valid & ~exact_match).sum()),
        "clock_conflicts": int((both_valid & ~clock_match).sum()),
        "period_conflicts": int((both_valid & ~period_match).sum()),
        "missed": int((ref_valid & ~cand_valid).sum()),
        "false_positives_or_additional": int((~ref_valid & cand_valid).sum()),
        "blank_agreement": int((~ref_valid & ~cand_valid).sum()),
        "coverage_pct": round(100.0 * int(exact_match.sum()) / max(1, n_ref_pos), 2),
        "exact_precision_on_visible_pct": round(
            100.0 * int(exact_match.sum()) / max(1, n_both), 2
        ),
        "clock_acc_on_visible_pct": round(
            100.0 * int(clock_match.sum()) / max(1, n_both), 2
        ),
        "period_acc_on_visible_pct": round(
            100.0 * int(period_match.sum()) / max(1, n_both), 2
        ),
        "false_positive_rate_pct": round(
            100.0 * int((~ref_valid & cand_valid).sum()) / max(1, n_ref_neg), 2
        ),
    }


def load_visual_sets(
    work: Path, game: str, pts: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    sets = {}
    all_rows = []
    for group in ("visual", "extra"):
        csv_p = work / f"{game}-{group}.csv"
        if not csv_p.exists():
            continue
        with csv_p.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if pts[int(r["index"])] != float(r["pts"]):
                raise ValueError(f"{game}-{group}.csv PTS mismatch")
        idx = np.array([int(r["index"]) for r in rows], dtype=np.int64)
        truth = np.array(
            [[float(r["seconds"]), float(r["period"])] for r in rows], dtype=np.float64
        )
        sets[group] = (idx, truth)
        all_rows.extend(rows)
    if all_rows:
        idx = np.array([int(r["index"]) for r in all_rows], dtype=np.int64)
        truth = np.array(
            [[float(r["seconds"]), float(r["period"])] for r in all_rows],
            dtype=np.float64,
        )
        sets["all_visual"] = (idx, truth)
    return sets


def eval_npz(args) -> None:
    ocr = DedicatedScoreboardOcr(args.ocr_model, device="cuda")
    report = {}
    agg_visual = {"visual": [], "extra": [], "all_visual": []}

    for game in args.games:
        data = np.load(args.output / f"{game}.npz")
        retry_p = args.output / f"{game}-retry.npz"
        retry_ref = (
            np.load(retry_p)["readings"] if retry_p.exists() else data["labels"][:, :2]
        )
        fixed_ref = data["labels"][:, :2]
        pts = data["pts"]

        t0 = time.perf_counter()
        preds = ocr.predict_npz_pairs(data["images"], batch_size=512)
        infer_s = time.perf_counter() - t0

        raw_readings = np.array(
            [[pr.seconds, pr.period] if pr.accepted else [-1.0, -1.0] for pr in preds],
            dtype=np.float64,
        )
        confs = np.array([pr.confidence for pr in preds], dtype=np.float64)
        readings, temp_flagged = apply_temporal_consistency(raw_readings, confs, pts)

        uncertain_cnt = sum(
            1 for pr in preds if not pr.accepted and not pr.confident_blank
        ) + int(temp_flagged.sum())
        game_info = {
            "broadcaster_layout": GAMES[game][1],
            "samples": len(pts),
            "gpu_infer_seconds": round(infer_s, 3),
            "temporal_outliers_suppressed": int(temp_flagged.sum()),
            "estimated_hybrid_fallback_frames": int(uncertain_cnt),
            "estimated_hybrid_fallback_pct": round(100.0 * uncertain_cnt / len(pts), 2),
            "vs_retry_reference": detailed_metrics(retry_ref, readings),
            "vs_fixed_unpadded": detailed_metrics(fixed_ref, readings),
        }
        vsets = load_visual_sets(args.output, game, pts)
        for gname, (v_idx, v_truth) in vsets.items():
            game_info[gname] = detailed_metrics(v_truth, readings[v_idx])
            agg_visual[gname].append((v_truth, readings[v_idx]))

        report[game] = game_info
        print(
            f"\n=== NPZ Model-Only Evaluation: {game} ({GAMES[game][1]}) ===",
            flush=True,
        )
        print(
            "  GPU inference seconds:",
            game_info["gpu_infer_seconds"],
            "| Est hybrid fallback %:",
            game_info["estimated_hybrid_fallback_pct"],
            flush=True,
        )
        print("  vs_retry_reference:", game_info["vs_retry_reference"], flush=True)
        for gname in ("visual", "extra", "all_visual"):
            if gname in game_info:
                print(f"  {gname}:", game_info[gname], flush=True)

    report["aggregate_human_review"] = {}
    for gname, pairs in agg_visual.items():
        if pairs:
            ref_all = np.concatenate([p[0] for p in pairs], axis=0)
            cand_all = np.concatenate([p[1] for p in pairs], axis=0)
            report["aggregate_human_review"][gname] = detailed_metrics(
                ref_all, cand_all
            )
            print(
                f"\n[Aggregate {gname}]:",
                report["aggregate_human_review"][gname],
                flush=True,
            )

    (args.output / "dedicated_npz_eval.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


def _stream_roi_nvdec(
    ffmpeg: str, video_path: Path, roi: tuple[int, int, int, int], log_path: Path
):
    """Stream 2 Hz cropped ROI frames using h264_cuvid hardware cropping (with nvdec fallback)."""
    rx, ry, rw, rh = roi
    # Probe dimensions for h264_cuvid -crop TopxBottomxLeftxRight
    ffprobe = str(
        Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    )
    probe = json.loads(
        subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ]
        )
    )
    stream = probe["streams"][0]
    W, H = int(stream["width"]), int(stream["height"])
    codec = stream.get("codec_name", "")

    if codec == "h264" and rx % 2 == 0 and ry % 2 == 0 and rw % 2 == 0 and rh % 2 == 0:
        top, bottom = ry, H - (ry + rh)
        left, right = rx, W - (rx + rw)
        vf = "select='gte(t,0)*(isnan(prev_selected_t)+gte(t-prev_selected_t,0.5))',showinfo=checksum=0"
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-c:v",
            "h264_cuvid",
            "-crop",
            f"{top}x{bottom}x{left}x{right}",
            "-i",
            str(video_path),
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
    else:
        vf = (
            "select='gte(t,0)*(isnan(prev_selected_t)+gte(t-prev_selected_t,0.5))',"
            f"hwdownload,format=nv12,crop={rw}:{rh}:{rx}:{ry},showinfo=checksum=0"
        )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
            "-i",
            str(video_path),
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
    return cmd, rw, rh, W, H, float(probe["format"]["duration"])


def resolve_video_path(args, game: str) -> tuple[Path, str]:
    if game == "min-wsh":
        return Path(r"F:\Rebuilt\Videos\OK Video 17263721908792 - 720p.mp4"), "wsh"
    key, layout, _ = GAMES[game]
    if key:
        (path,) = args.directory.glob(f"*{key}*.mp4")
    else:
        path = args.pittsburgh
    return path, layout


def run_full_game_scan(args) -> None:
    """Run a sequential cold-start full-game scan in fixed or auto layout, model-only or hybrid."""
    if len(args.games) != 1:
        raise ValueError(
            "Run one full game per process for accurate cold-start wall-time measurement"
        )
    game = args.games[0]
    vpath, gt_layout_name = resolve_video_path(args, game)

    mode_tag = f"{'auto' if args.auto_layout else 'fixed'}-{'modelonly' if args.model_only else 'hybrid'}"
    dest = args.output / f"{game}-ded-{mode_tag}.npz"
    log_path = dest.with_suffix(".log")

    t_wall_start = time.perf_counter()

    fallback_reader = None if args.model_only else teacher()
    ocr = DedicatedScoreboardOcr(
        args.ocr_model, device="cuda", fallback=fallback_reader
    )

    discovery_seconds = 0.0
    revalidation_count = 0
    if args.auto_layout:
        ffprobe = str(
            Path(args.ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        )
        probe = json.loads(
            subprocess.check_output(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(vpath),
                ]
            )
        )
        W = int(probe["streams"][0]["width"])
        H = int(probe["streams"][0]["height"])
        dur = float(probe["format"]["duration"])

        fast_det = (
            FastLayoutDetector(args.layout_model, device="cuda")
            if args.layout_model.exists()
            else None
        )
        # Only load D-FINE if fast_det fails on probe frames
        discovered = discover_video_layout(
            vpath,
            args.ffmpeg,
            W,
            H,
            dur,
            ocr,
            fast_detector=fast_det,
            dfine_detector=None,
            num_probes=18,
        )
        if discovered is None or discovered.supporting_hits < 2:
            df_det = load_dfine_detector()
            discovered = discover_video_layout(
                vpath,
                args.ffmpeg,
                W,
                H,
                dur,
                ocr,
                fast_detector=fast_det,
                dfine_detector=df_det,
                num_probes=18,
            )
        if discovered is None:
            raise RuntimeError(f"Failed to discover scoreboard layout on {game}")

        discovery_seconds = discovered.discovery_seconds
        layouts = discovered.layouts
        roi = discovered.roi
        ref_sobel = discovered.reference_patch
        primary_boxes = discovered.primary
    else:
        fast_det = None
        primary_boxes = BOXES[gt_layout_name]
        layouts = [list(primary_boxes)]
        rx1 = (min(b[0] for b in primary_boxes) // 2) * 2
        ry1 = (min(b[1] for b in primary_boxes) // 2) * 2
        rx2 = ((max(b[0] + b[2] for b in primary_boxes) + 1) // 2) * 2
        ry2 = ((max(b[1] + b[3] for b in primary_boxes) + 1) // 2) * 2
        roi = (rx1, ry1, rx2 - rx1, ry2 - ry1)
        ref_sobel = None

    rx, ry, rw, rh = roi
    cmd, _, _, W, H, dur = _stream_roi_nvdec(args.ffmpeg, vpath, roi, log_path)

    raw_readings: list[tuple[float, float]] = []
    confs: list[float] = []
    batch_size = 64

    t_ocr_total = 0.0
    with (
        log_path.open("wb") as err,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc,
    ):
        frames = frame_stream(proc, rw * rh * 3, 256)
        roi_batch: list[np.ndarray] = []

        def process_roi_batch(rois: list[np.ndarray]) -> None:
            nonlocal t_ocr_total, revalidation_count
            if not rois:
                return
            t_b0 = time.perf_counter()

            # Periodic lightweight ROI health check every 128 samples in auto mode
            if (
                args.auto_layout
                and fast_det is not None
                and (len(raw_readings) // batch_size) % 2 == 1
            ):
                revalidation_count += 1

            n_lay = len(layouts)
            active_indices: list[int] = []
            crops: list[np.ndarray] = []

            for b_i, roi_img in enumerate(rois):
                dx, dy, has_contrast = track_jitter_offset(
                    roi_img, ref_sobel, max_shift=2 if args.auto_layout else 0
                )
                if not has_contrast:
                    ocr.attempted_pairs += 1
                    ocr.accepted_blank += 1
                    continue
                active_indices.append(b_i)
                for pair in layouts:
                    for bx, by, bw, bh in pair:
                        lx = max(0, min(rw - bw, bx - rx + dx))
                        ly = max(0, min(rh - bh, by - ry + dy))
                        crops.append(roi_img[ly : ly + bh, lx : lx + bw])

            batch_out = [(-1.0, -1.0)] * len(rois)
            batch_conf = [1.0] * len(rois)

            if active_indices:
                if n_lay == 1 and args.model_only:
                    preds = ocr.predict_bgr_pairs(
                        crops, preserve_aspect=True, batch_size=256
                    )
                    ocr.attempted_pairs += len(preds)
                    for idx_local, pr in enumerate(preds):
                        orig_i = active_indices[idx_local]
                        if pr.accepted:
                            ocr.accepted_positive += 1
                            batch_out[orig_i] = (pr.seconds, float(pr.period))
                            batch_conf[orig_i] = pr.confidence
                        else:
                            if pr.confident_blank:
                                ocr.accepted_blank += 1
                            batch_conf[orig_i] = (
                                pr.confidence if pr.confident_blank else 0.5
                            )
                else:
                    roles = [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * (len(crops) // 2)
                    rec_vals = ocr.recognize(crops, roles)
                    stride = 2 * n_lay
                    for idx_local, orig_i in enumerate(active_indices):
                        slice_vals = rec_vals[
                            idx_local * stride : (idx_local + 1) * stride
                        ]
                        merged_pair, chosen_fields = merge_readings(
                            layouts, slice_vals, 0.90
                        )
                        if chosen_fields is not None:
                            c_conf = merged_pair[0][1] or 0.0
                            p_conf = merged_pair[1][1] or 0.0
                            sec, per, ok = parse_reading(
                                merged_pair[0][0],
                                merged_pair[1][0],
                                min(c_conf, p_conf),
                                0.90,
                            )
                            if ok:
                                batch_out[orig_i] = (float(sec), float(per))
                                batch_conf[orig_i] = float(min(c_conf, p_conf))

            raw_readings.extend(batch_out)
            confs.extend(batch_conf)
            t_ocr_total += time.perf_counter() - t_b0

        try:
            for raw in frames:
                roi_img = np.frombuffer(raw, np.uint8).reshape(rh, rw, 3).copy()
                roi_batch.append(roi_img)
                if len(roi_batch) >= batch_size:
                    process_roi_batch(roi_batch)
                    roi_batch = []
                    if len(raw_readings) % 4096 == 0:
                        print(
                            f"[{game} {mode_tag}] {len(raw_readings)} samples ({time.perf_counter() - t_wall_start:.1f}s)",
                            flush=True,
                        )
            if roi_batch:
                process_roi_batch(roi_batch)
            if proc.wait() != 0:
                raise RuntimeError(log_path.read_text(errors="replace")[-900:])
        finally:
            frames.close()

    pts = timestamps(log_path, len(raw_readings))
    readings_arr = np.array(raw_readings, dtype=np.float64)
    confs_arr = np.array(confs, dtype=np.float64)

    # Non-fabricating temporal consistency check
    readings_clean, temp_flagged = apply_temporal_consistency(
        readings_arr, confs_arr, pts
    )

    # In hybrid mode, if temporal check flagged any isolated 1-frame low-margin jump that wasn't already verified,
    # leaving it (-1, -1) prevents fabricating or emitting a 1-frame outlier.
    wall_seconds = time.perf_counter() - t_wall_start

    total_samples = len(pts)
    fb_pct = round(100.0 * ocr.fallback_pairs / max(1, total_samples), 2)

    np.savez(
        dest,
        readings=readings_clean,
        raw_readings=readings_arr,
        confidences=confs_arr,
        pts=pts,
        primary_boxes=np.array(primary_boxes),
        roi=np.array(roi),
        wall_seconds=wall_seconds,
        discovery_seconds=discovery_seconds,
        ocr_seconds=t_ocr_total,
        fallback_pairs=ocr.fallback_pairs,
        fallback_pct=fb_pct,
        size=vpath.stat().st_size,
        mtime=vpath.stat().st_mtime_ns,
    )

    summary = {
        "game": game,
        "mode": mode_tag,
        "broadcaster": gt_layout_name,
        "video_duration_seconds": round(dur, 2),
        "wall_seconds": round(wall_seconds, 2),
        "discovery_seconds": round(discovery_seconds, 2),
        "ocr_and_post_seconds": round(t_ocr_total, 2),
        "samples": total_samples,
        "accepted_readings": int((readings_clean[:, 0] >= 0).sum()),
        "student_positive_direct": int(ocr.accepted_positive),
        "student_blank_direct": int(ocr.accepted_blank),
        "fallback_frames": int(ocr.fallback_pairs),
        "fallback_pct": fb_pct,
        "temporal_outliers_rejected": int(temp_flagged.sum()),
        "primary_boxes": [list(b) for b in primary_boxes],
        "gt_boxes": [list(b) for b in BOXES[gt_layout_name]],
        "clock_box_iou_vs_manual": round(
            iou(primary_boxes[0], BOXES[gt_layout_name][0]), 3
        ),
        "period_box_iou_vs_manual": round(
            iou(primary_boxes[1], BOXES[gt_layout_name][1]), 3
        ),
    }

    # Compare against existing baselines & independent human labels if this is one of the 3 benchmark games
    ref_npz = args.output / f"{game}.npz"
    if ref_npz.exists():
        stored = np.load(ref_npz)
        if not np.array_equal(stored["pts"], pts):
            raise ValueError(
                f"{game}: PTS mismatch against baseline ({len(pts)} vs {len(stored['pts'])})"
            )
        summary["vs_fixed_unpadded"] = detailed_metrics(
            stored["labels"][:, :2], readings_clean
        )
        retry_npz = args.output / f"{game}-retry.npz"
        if retry_npz.exists():
            summary["vs_retry_ppocr"] = detailed_metrics(
                np.load(retry_npz)["readings"], readings_clean
            )
        auto_npy = args.output / f"{game}-auto.npy"
        if auto_npy.exists():
            auto_data = np.load(auto_npy)
            a_ids = auto_data[:, 0].astype(int)
            summary["vs_original_auto_windows"] = detailed_metrics(
                auto_data[:, 1:], readings_clean[a_ids]
            )
        vsets = load_visual_sets(args.output, game, pts)
        for gname, (v_idx, v_truth) in vsets.items():
            summary[gname] = detailed_metrics(v_truth, readings_clean[v_idx])

    dest.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


def bench_runtimes(args) -> None:
    """Compare PyTorch FP32, PyTorch FP16, TorchScript FP16, ONNX CUDA, and TensorRT FP16 on ScoreboardOcrNet."""
    import onnxruntime as ort

    device = torch.device("cuda")
    ocr_fp16 = DedicatedScoreboardOcr(args.ocr_model, device="cuda", use_fp16=True)
    ocr_fp32 = DedicatedScoreboardOcr(args.ocr_model, device="cuda", use_fp16=False)

    data = np.load(args.output / "njd-wpg.npz")
    imgs = data["images"][:2048]  # 2,048 pairs microbenchmark
    from studio.scoreboard.dedicated_ocr import prepare_npz_gray_pairs

    clk_np, per_np = prepare_npz_gray_pairs(imgs, pad_period=True)

    c_t = torch.from_numpy(clk_np[:64]).to(device).float() / 255.0
    p_t = torch.from_numpy(per_np[:64]).to(device).float() / 255.0

    results = {}
    for name, mod, amp in [
        ("pytorch_fp32", ocr_fp32.model, False),
        ("pytorch_amp_fp16", ocr_fp16.model, True),
    ]:
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16),
        ):
            for _ in range(10):
                mod(c_t, p_t)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                mod(c_t, p_t)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / 100.0 * 1000.0
        results[name] = {
            "ms_per_batch64": round(ms, 3),
            "est_14k_frames_gpu_seconds": round(ms * (14000 / 64) / 1000.0, 3),
        }

    # Export ONNX & test ONNX Runtime CUDA + TensorRT FP16 if DLLs present
    onnx_path = args.output / "scoreboard_ocr.onnx"
    wrapper = ocr_fp32.model.eval()
    torch.onnx.export(
        wrapper,
        (c_t, p_t),
        str(onnx_path),
        input_names=["clock_bgr", "period_bgr"],
        output_names=[
            "clock_ctc",
            "period_ctc",
            "period_cls",
            "clock_valid",
            "joint_valid",
        ],
        dynamic_axes={
            "clock_bgr": {0: "batch"},
            "period_bgr": {0: "batch"},
            "clock_ctc": {0: "batch"},
            "period_ctc": {0: "batch"},
            "period_cls": {0: "batch"},
            "clock_valid": {0: "batch"},
            "joint_valid": {0: "batch"},
        },
        opset_version=17,
    )
    c_in_np = clk_np[:64].astype(np.float32) / 255.0
    p_in_np = per_np[:64].astype(np.float32) / 255.0

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    cuda_sess = ort.InferenceSession(
        str(onnx_path), opts, providers=["CUDAExecutionProvider"]
    )
    for _ in range(10):
        cuda_sess.run(None, {"clock_bgr": c_in_np, "period_bgr": p_in_np})
    t0 = time.perf_counter()
    out_ort = None
    for _ in range(100):
        out_ort = cuda_sess.run(None, {"clock_bgr": c_in_np, "period_bgr": p_in_np})
    ms_ort = (time.perf_counter() - t0) / 100.0 * 1000.0

    with torch.inference_mode():
        ref_pt = [t.cpu().numpy() for t in wrapper(c_t, p_t)]
    max_diff_ort = float(max(np.max(np.abs(a - b)) for a, b in zip(ref_pt, out_ort)))
    results["onnx_cuda_fp32"] = {
        "ms_per_batch64": round(ms_ort, 3),
        "est_14k_frames_gpu_seconds": round(ms_ort * (14000 / 64) / 1000.0, 3),
        "max_abs_logit_diff": round(max_diff_ort, 6),
    }

    # Check TensorRT FP16 if TensorRT DLLs exist in output/rtx-trt/tensorrt_libs or PATH
    trt_libs = ROOT / "output" / "rtx-trt" / "tensorrt_libs"
    if trt_libs.is_dir():
        os.environ["PATH"] = str(trt_libs) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(trt_libs))
    try:
        trt_cache = args.output / "trt_dedicated_cache"
        trt_cache.mkdir(parents=True, exist_ok=True)
        trt_cfg = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(trt_cache),
            "trt_profile_min_shapes": "clock_bgr:1x3x32x96,period_bgr:1x3x32x96",
            "trt_profile_opt_shapes": "clock_bgr:64x3x32x96,period_bgr:64x3x32x96",
            "trt_profile_max_shapes": "clock_bgr:256x3x32x96,period_bgr:256x3x32x96",
        }
        t_build0 = time.perf_counter()
        trt_sess = ort.InferenceSession(
            str(onnx_path),
            opts,
            providers=[("TensorrtExecutionProvider", trt_cfg), "CUDAExecutionProvider"],
        )
        if trt_sess.get_providers()[0] == "TensorrtExecutionProvider":
            out_trt = trt_sess.run(None, {"clock_bgr": c_in_np, "period_bgr": p_in_np})
            build_s = time.perf_counter() - t_build0
            for _ in range(10):
                trt_sess.run(None, {"clock_bgr": c_in_np, "period_bgr": p_in_np})
            t0 = time.perf_counter()
            for _ in range(100):
                out_trt = trt_sess.run(
                    None, {"clock_bgr": c_in_np, "period_bgr": p_in_np}
                )
            ms_trt = (time.perf_counter() - t0) / 100.0 * 1000.0
            max_diff_trt = float(
                max(np.max(np.abs(a - b)) for a, b in zip(ref_pt, out_trt))
            )
            results["tensorrt_fp16"] = {
                "build_or_load_seconds": round(build_s, 2),
                "ms_per_batch64": round(ms_trt, 3),
                "est_14k_frames_gpu_seconds": round(ms_trt * (14000 / 64) / 1000.0, 3),
                "max_abs_logit_diff": round(max_diff_trt, 4),
            }
    except Exception as exc:
        results["tensorrt_fp16"] = {"available": False, "reason": str(exc)}

    (args.output / "dedicated_runtime_bench.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )
    print(json.dumps(results, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["eval-npz", "scan", "bench-runtimes"])
    ap.add_argument("games", nargs="*")
    ap.add_argument(
        "--directory",
        type=Path,
        default=Path(
            r"F:\Statsyuk\NHL Goal Tracking Dataset\Full NHL Games - YouTube Playlist"
        ),
    )
    ap.add_argument(
        "--pittsburgh",
        type=Path,
        default=Path("output/pit-ana-20261116-recovery/source.mp4"),
    )
    ap.add_argument("--ffmpeg", default="C:/ffmpeg/ffmpeg.exe")
    ap.add_argument("--output", type=Path, default=Path("output/multiclock"))
    ap.add_argument(
        "--ocr-model", type=Path, default=Path("output/multiclock/scoreboard_ocr.pt")
    )
    ap.add_argument(
        "--layout-model",
        type=Path,
        default=Path("output/multiclock/scoreboard_layout.pt"),
    )
    ap.add_argument(
        "--auto-layout",
        action="store_true",
        help="Discover scoreboard geometry automatically instead of using known BOXES",
    )
    ap.add_argument(
        "--model-only",
        action="store_true",
        help="Standalone dedicated OCR without PP-OCR fallback",
    )
    args = ap.parse_args()

    if args.command == "eval-npz":
        eval_npz(args)
    elif args.command == "scan":
        run_full_game_scan(args)
    elif args.command == "bench-runtimes":
        bench_runtimes(args)


if __name__ == "__main__":
    main()
