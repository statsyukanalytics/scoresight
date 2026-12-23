"""Read a broadcast hockey clock and period, preserving sampled frame PTS."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np
import onnxruntime as ort

from .field_layouts import (
    CLOCK_CHARACTERS,
    EMPTY,
    PERIOD_CHARACTERS,
    merge_readings,
    profile_layouts,
)
from .readings import parse_reading
from .runtime import batch_frames

ROOT = Path(__file__).resolve().parent


class _DedicatedStreamAutoReader:
    """Offline pure-ONNX per-frame fallback when early probing hits a scoreboard-less clip."""

    def __init__(self, fast_detector, ocr_reader, min_confidence: float):
        self.fast_detector = fast_detector
        self.ocr_reader = ocr_reader
        self.min_confidence = min_confidence
        self.layout_seconds = 0.0
        self.ocr_seconds = 0.0
        self._locked_layouts = None
        self._misses = 0

    # 20 frames = 10 s at 2 Hz, the cadence the legacy reader searched again on.
    MISSES_BEFORE_SEARCH = 20

    def read_many(self, frames: list[np.ndarray]):
        from .fast_layout import generate_candidate_pairs
        from .field_layouts import alternatives_for

        if not frames:
            return []
        h, w = frames[0].shape[:2]
        out = []

        boxes_batch: dict[int, list] = {}

        for idx, frame in enumerate(frames):
            if self._locked_layouts is not None:
                crops = [
                    frame[y : y + bh, x : x + bw]
                    for pair in self._locked_layouts
                    for x, y, bw, bh in pair
                ]
                t1 = time.perf_counter()
                vals = self.ocr_reader.recognize(
                    crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(self._locked_layouts)
                )
                self.ocr_seconds += time.perf_counter() - t1
                reading, fields = merge_readings(self._locked_layouts, vals, self.min_confidence)
                out.append((reading, fields))
                # A pre-game graphic can read like a clock: let go of a spot that stops reading.
                self._misses = 0 if fields else self._misses + 1
                if self._misses >= self.MISSES_BEFORE_SEARCH:
                    self._locked_layouts = None
                    self._misses = 0
                continue

            if idx not in boxes_batch:
                t0 = time.perf_counter()
                for offset, found in enumerate(self.fast_detector.detect_many(frames[idx:], min_score=0.22)):
                    boxes_batch[idx + offset] = found
                self.layout_seconds += time.perf_counter() - t0
            pairs, _ = generate_candidate_pairs(boxes_batch[idx] or [], w, h)
            if not pairs:
                out.append((EMPTY, None))
                continue
            cand_pairs = pairs[:12]
            crops = []
            for c_rect, p_rect in cand_pairs:
                cx, cy, cw, ch = c_rect
                px, py, pw, ph = p_rect
                crops.append(frame[cy : cy + ch, cx : cx + cw])
                crops.append(
                    cv2.copyMakeBorder(
                        frame[py : py + ph, px : px + pw], 3, 3, 4, 4, cv2.BORDER_REPLICATE
                    )
                )
            t1 = time.perf_counter()
            vals = self.ocr_reader.recognize(
                crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(cand_pairs)
            )
            self.ocr_seconds += time.perf_counter() - t1
            best_hit = None
            for p_i, pair in enumerate(cand_pairs):
                c_val, p_val = vals[2 * p_i], vals[2 * p_i + 1]
                conf = min(c_val[1] or 0.0, p_val[1] or 0.0)
                if parse_reading(c_val[0], p_val[0], conf, self.min_confidence)[2]:
                    if best_hit is None or conf > best_hit[0]:
                        best_hit = (conf, (c_val, p_val), list(pair))
            if best_hit is not None:
                self._locked_layouts = alternatives_for(best_hit[2], w, h)
                self._misses = 0
                out.append((best_hit[1], best_hit[2]))
            else:
                out.append((EMPTY, None))
        return out


def _resolve_engine(args) -> str:
    if args.engine is not None:
        return args.engine
    if args.experimental_clock is not None:
        return "legacy"
    if args.model_only:
        return "dedicated"
    if args.dedicated_ocr is not None:
        return "hybrid"
    env_engine = os.environ.get("SCORESIGHT_ENGINE", "dedicated").strip().lower()
    if env_engine not in ("dedicated", "hybrid", "legacy"):
        raise ValueError(f"Unsupported SCORESIGHT_ENGINE={env_engine!r}; expected dedicated, hybrid, or legacy")
    return env_engine


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--config", type=Path, help="Optional manual layout; omit for automatic detection")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--engine", choices=("dedicated", "hybrid", "legacy"), default=None,
                    help="OCR/layout engine (default: SCORESIGHT_ENGINE or dedicated pure-ONNX)")
    ap.add_argument("--seconds", type=float, help="Limit decoding for a pilot run")
    ap.add_argument("--start-seconds", type=float, default=0,
                    help="Sample a source-video window while preserving original frame PTS")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--gather", action="store_true", help="Filter PP-OCR probabilities on device (legacy/hybrid)")
    ap.add_argument("--cache-crops", action="store_true", help="Experimental exact pixel cache (legacy/hybrid)")
    ap.add_argument("--adaptive", action="store_true", help="Experimental stable-layout search interval (legacy)")
    ap.add_argument("--trt-cache", type=Path, help="Experimental TensorRT FP16 engine directory (legacy/hybrid)")
    ap.add_argument("--prefetch", action="store_true", help="Overlap decoding and inference (on by default in dedicated/hybrid)")
    ap.add_argument("--experimental-clock", type=Path, help="Local trusted TorchScript MM:SS model for benchmarking only")
    ap.add_argument("--dedicated-ocr", type=Path, help="Optional override path for dedicated scoreboard OCR (.onnx or .pt)")
    ap.add_argument("--model-only", action="store_true", help="Run dedicated OCR standalone without PP-OCR fallback")
    ap.add_argument("--fast-layout", type=Path, help="Optional override path for fast scoreboard layout detector (.onnx or .pt)")
    ap.add_argument("--nvdec", action="store_true", help="Use NVIDIA NVDEC hardware-accelerated decoding and cropping")
    args = ap.parse_args()

    if not math.isfinite(args.start_seconds) or args.start_seconds < 0:
        ap.error("--start-seconds must be finite and non-negative")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        ap.error("--seconds must be finite and positive")

    engine = _resolve_engine(args)
    use_dedicated = engine in ("dedicated", "hybrid")
    model_only = engine == "dedicated"

    hash_files = [
        "extract.py", "auto_fields.py", "field_layouts.py",
        "readings.py", "runtime.py", "acceleration.py", "ppocr_engine.py",
    ]
    for extra_mod in ("dedicated_ocr.py", "fast_layout.py"):
        if (ROOT / extra_mod).exists():
            hash_files.append(extra_mod)
    run_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in hash_files}

    automatic = args.config is None
    default_min_conf = 0.82 if model_only else 0.90
    cfg = (
        json.loads(args.config.read_text(encoding="utf8"))
        if args.config
        else {"name": "auto", "sample_hz": 2, "min_confidence": default_min_conf}
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if cfg["sample_hz"] <= 0:
        raise ValueError("sample_hz must be positive")
    layouts = [] if automatic else profile_layouts(cfg)
    frames_per_batch = batch_frames(64 if use_dedicated else None)
    if (args.output / "observations.csv").exists():
        raise SystemExit("Output exists; use a new output directory")

    replay_id = os.environ.get("SCORESIGHT_LINKED_REPLAY")
    source, headers = str(args.video), []
    segment_headers = []
    hls_playlist = None
    if replay_id:
        from .linked_replay import ffmpeg_headers, ocr_source_info
        source, headers, http_headers, protocol = ocr_source_info(replay_id)
        segment_headers = ffmpeg_headers(http_headers)
        if protocol.startswith("m3u8") and os.environ.get("SCORESIGHT_PARALLEL_HLS", "1") != "0":
            from .hls_stream import load_vod_mpegts_playlist
            hls_playlist = load_vod_mpegts_playlist(source, http_headers)

    ffprobe_bin = str(Path(args.ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
    probe_target = hls_playlist.segments[0][2] if hls_playlist is not None else source
    probe_hdrs = segment_headers if hls_playlist is not None else headers
    probe = json.loads(subprocess.check_output(
        [ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", *probe_hdrs, probe_target],
        creationflags=0x08000000 if os.name == "nt" else 0,
    ))
    if hls_playlist is not None:
        probe["format"]["duration"] = str(hls_playlist.total_duration)
    stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    if automatic:
        cfg.update(width=stream["width"], height=stream["height"])
    if (stream["width"], stream["height"]) != (cfg["width"], cfg["height"]):
        raise SystemExit("Video dimensions do not match configured ROIs")

    started = time.perf_counter()
    from .acceleration import RoleReader, frame_stream

    rec = None
    role_reader = None
    if not model_only:
        from .ppocr_engine import SMALL, Recognizer
        rec = Recognizer(SMALL)
        if not rec.load():
            raise RuntimeError(rec.error)
        role_reader = RoleReader(rec, gather=args.gather, cache=args.cache_crops, trt_cache=args.trt_cache)

    reader = role_reader
    dedicated_reader = None
    effective_min_conf = float(cfg["min_confidence"])

    if use_dedicated:
        from .dedicated_ocr import DedicatedScoreboardOcr, OcrThresholds, apply_temporal_consistency
        thresholds = (
            OcrThresholds()
            if model_only
            else OcrThresholds(accept_conf=max(0.88, float(cfg["min_confidence"])))
        )
        dedicated_reader = DedicatedScoreboardOcr(
            args.dedicated_ocr,
            thresholds=thresholds,
            fallback=role_reader,
        )
        reader = dedicated_reader
        if model_only:
            effective_min_conf = min(effective_min_conf, dedicated_reader.thresholds.accept_conf)
        cfg["engine"] = engine
        cfg["ocr_model_sha256"] = dedicated_reader.sha256
    elif args.experimental_clock:
        from .acceleration import ClockStudent
        reader = ClockStudent(role_reader, args.experimental_clock)
        cfg["engine"] = "experimental_clock"
    else:
        cfg["engine"] = "legacy"

    tracked_roi = None
    ref_profile = None
    layout_seconds = 0.0
    auto_reader = None

    if automatic and (use_dedicated or args.fast_layout):
        from .fast_layout import (
            FastLayoutDetector,
            discover_video_layout,
            select_video_decode_command,
            track_jitter_offset,
        )
        fast_det = FastLayoutDetector(args.fast_layout)
        cfg["layout_model_sha256"] = fast_det.sha256
        discovered = discover_video_layout(
            source,
            args.ffmpeg,
            cfg["width"],
            cfg["height"],
            float(probe["format"]["duration"]),
            reader,
            headers=headers,
            start_seconds=args.start_seconds,
            requested_seconds=args.seconds,
            fast_detector=fast_det,
            hls_playlist=hls_playlist,
        )
        if (discovered is None or discovered.supporting_hits < 2) and not model_only:
            from .auto_layout import detector as load_dfine, model_available
            if model_available():
                discovered = discover_video_layout(
                    source,
                    args.ffmpeg,
                    cfg["width"],
                    cfg["height"],
                    float(probe["format"]["duration"]),
                    reader,
                    headers=headers,
                    start_seconds=args.start_seconds,
                    requested_seconds=args.seconds,
                    fast_detector=fast_det,
                    dfine_detector=load_dfine(),
                    hls_playlist=hls_playlist,
                )
        if discovered is not None:
            layout_seconds = discovered.discovery_seconds
            layouts = discovered.layouts
            tracked_roi = discovered.roi
            ref_profile = discovered.reference_patch
            automatic = False
        elif model_only:
            auto_reader = _DedicatedStreamAutoReader(fast_det, reader, effective_min_conf)
        else:
            from .auto_fields import AutoReader
            from .auto_layout import MODEL_REVISION, MODEL_SHA256, detector
            layout_detector = detector()
            cfg.update(layout_model_revision=MODEL_REVISION, layout_model_sha256=MODEL_SHA256)
            auto_reader = AutoReader(layout_detector, reader, adaptive=args.adaptive)
    elif automatic:
        from .auto_fields import AutoReader
        from .auto_layout import MODEL_REVISION, MODEL_SHA256, detector
        layout_detector = detector()
        cfg.update(layout_model_revision=MODEL_REVISION, layout_model_sha256=MODEL_SHA256)
        auto_reader = AutoReader(layout_detector, reader, adaptive=args.adaptive)

    from .fast_layout import select_video_decode_command, track_jitter_offset

    prefer_nvdec = bool(
        args.nvdec or (use_dedicated and os.environ.get("SCORESIGHT_NVDEC", "1") != "0")
    )
    use_prefetch = bool(
        args.prefetch or (use_dedicated and os.environ.get("SCORESIGHT_PREFETCH", "1") != "0")
    )

    boxes = [[0, 0, cfg["width"], cfg["height"]]] if automatic else [box for pair in layouts for box in pair]
    if tracked_roi is not None:
        left, top, width, height = tracked_roi
    else:
        left = min(b[0] for b in boxes)
        top = min(b[1] for b in boxes)
        width = max(b[0] + b[2] for b in boxes) - left
        height = max(b[1] + b[3] for b in boxes) - top
        if prefer_nvdec and not automatic and os.environ.get("SCORESIGHT_DEVICE", "cpu").lower() == "cuda":
            right_even = min(cfg["width"], ((max(b[0] + b[2] for b in boxes) + 1) // 2) * 2)
            bottom_even = min(cfg["height"], ((max(b[1] + b[3] for b in boxes) + 1) // 2) * 2)
            left = (left // 2) * 2
            top = (top // 2) * 2
            width = right_even - left
            height = bottom_even - top

    use_parallel_hls = bool(
        hls_playlist is not None and not automatic and args.start_seconds == 0 and args.seconds is None
    )
    cmd, decode_mode = select_video_decode_command(
        args.ffmpeg,
        source,
        segment_headers if hls_playlist is not None else headers,
        stream.get("codec_name", ""),
        cfg["width"],
        cfg["height"],
        (left, top, width, height),
        cfg["sample_hz"],
        start_seconds=args.start_seconds,
        requested_seconds=args.seconds,
        replay_id=replay_id,
        prefer_nvdec=prefer_nvdec,
        stdin_mpegts=use_parallel_hls,
        probe_source=hls_playlist.segments[0][2] if hls_playlist is not None else None,
    )

    readings: list = []
    detected_layouts: list = []
    crops: list[np.ndarray] = []
    pending_frame_indices: list[int] = []
    frames: list[np.ndarray] = []
    ocr_seconds = 0.0

    if dedicated_reader is not None and not automatic:
        frames_per_batch = max(frames_per_batch, 64)

    primary_local_boxes = (
        [(bx - left, by - top, bw, bh) for bx, by, bw, bh in layouts[0]]
        if (not automatic and layouts)
        else None
    )
    last_progress = started

    def report_progress():
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 10:
            print(
                json.dumps({
                    "stage": "ocr",
                    "samples": len(readings),
                    "wall_seconds": round(now - started, 1),
                }),
                flush=True,
            )
            last_progress = now

    def flush_frames():
        if frames:
            for reading, fields in auto_reader.read_many(frames):
                detected_layouts.append(fields)
                readings.append(reading)
            frames.clear()
        report_progress()

    def flush():
        nonlocal ocr_seconds
        if crops:
            t = time.perf_counter()
            result = reader.recognize(
                crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * (len(crops) // 2)
            )
            ocr_seconds += time.perf_counter() - t
            stride = 2 * len(layouts)
            for slot_i, frame_idx in enumerate(pending_frame_indices):
                offset = slot_i * stride
                reading, fields = merge_readings(
                    layouts, result[offset : offset + stride], effective_min_conf
                )
                readings[frame_idx] = reading
                detected_layouts[frame_idx] = fields
            crops.clear()
            pending_frame_indices.clear()
        report_progress()

    frame_read_seconds = 0.0
    prefetch_depth = (256 if (prefer_nvdec or dedicated_reader is not None) else 8) if use_prefetch else 0
    hls_writer = None
    hls_workers = int(os.environ.get("SCORESIGHT_HLS_WORKERS", "12"))

    with (args.output / "decode.log").open("w+", encoding="utf8") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if use_parallel_hls else None,
            stdout=subprocess.PIPE,
            stderr=log,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        if use_parallel_hls and proc.stdin is not None:
            from .hls_stream import HlsPipeWriter
            hls_writer = HlsPipeWriter(
                hls_playlist,
                proc.stdin,
                workers=hls_workers,
                window=max(hls_workers * 2, 24),
            )
        stream_frames = frame_stream(proc, width * height * 3, prefetch_depth)
        try:
            while True:
                read_start = time.perf_counter()
                raw = next(stream_frames, b"")
                frame_read_seconds += time.perf_counter() - read_start
                if not raw:
                    break
                if len(raw) != width * height * 3:
                    raise RuntimeError("Truncated decoded frame")
                image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)

                if automatic:
                    frames.append(image.copy() if prefetch_depth == 0 else image)
                    if len(frames) >= frames_per_batch:
                        flush_frames()
                elif tracked_roi is not None:
                    dx, dy, has_c = track_jitter_offset(
                        image, ref_profile, max_shift=2, local_boxes=primary_local_boxes
                    )
                    if not has_c:
                        readings.append(EMPTY)
                        detected_layouts.append(None)
                        if dedicated_reader is not None:
                            dedicated_reader.attempted_pairs += 1
                            dedicated_reader.accepted_blank += 1
                    else:
                        frame_idx = len(readings)
                        readings.append(EMPTY)
                        detected_layouts.append(None)
                        pending_frame_indices.append(frame_idx)
                        for x, y, w, h in boxes:
                            lx = max(0, min(width - w, x - left + dx))
                            ly = max(0, min(height - h, y - top + dy))
                            crops.append(image[ly : ly + h, lx : lx + w].copy())
                else:
                    frame_idx = len(readings)
                    readings.append(EMPTY)
                    detected_layouts.append(None)
                    pending_frame_indices.append(frame_idx)
                    for x, y, w, h in boxes:
                        crops.append(image[y - top : y - top + h, x - left : x - left + w].copy())

                if not automatic and len(pending_frame_indices) >= frames_per_batch:
                    flush()

            if automatic:
                flush_frames()
            flush()
            if hls_writer is not None:
                hls_writer.join(timeout=15.0)
                if hls_writer.error is not None:
                    raise RuntimeError(f"Parallel HLS download failed: {hls_writer.error}") from hls_writer.error
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg failed; see decode.log")
        finally:
            stream_frames.close()
            if hls_writer is not None:
                hls_writer.close()
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        log.flush()
        log.seek(0)
        decode_text = log.read()

    if automatic and auto_reader is not None:
        layout_seconds = auto_reader.layout_seconds
        ocr_seconds = auto_reader.ocr_seconds

    checkpoint = {
        "readings": readings,
        "ocr_seconds": ocr_seconds,
        "config": cfg,
        "video": str(args.video.resolve()),
        "source_size": args.video.stat().st_size,
        "source_mtime_ns": args.video.stat().st_mtime_ns,
    }
    with (args.output / "raw-readings.json").open("w", encoding="utf8") as checkpoint_file:
        json.dump(checkpoint, checkpoint_file)

    pts = [float(x) for x in re.findall(r"\bpts_time:([\d.eE+-]+)", decode_text)]
    if len(pts) != len(readings):
        raise RuntimeError(f"PTS/readings mismatch: {len(pts)} vs {len(readings)}")

    (args.output / "layout-observations.json").write_text(
        json.dumps([{"video_seconds": t, "fields": fields} for t, fields in zip(pts, detected_layouts)]),
        encoding="utf8",
    )

    suppressed_indices: set[int] = set()
    if dedicated_reader is not None and len(readings) >= 3:
        from .dedicated_ocr import apply_temporal_consistency

        parsed_arr = np.full((len(readings), 2), -1.0, dtype=np.float64)
        conf_arr = np.zeros(len(readings), dtype=np.float64)
        for idx, (clock, period) in enumerate(readings):
            conf = float(min(clock[1] or 0.0, period[1] or 0.0))
            sec, p_val, ok = parse_reading(clock[0], period[0], conf, effective_min_conf)
            if ok:
                parsed_arr[idx] = (float(sec), float(p_val))
                conf_arr[idx] = conf
            else:
                conf_arr[idx] = 1.0 if (clock[0] == "" and period[0] == "") else conf
        _, flagged = apply_temporal_consistency(
            parsed_arr, conf_arr, np.asarray(pts, dtype=np.float64)
        )
        suppressed_indices = {int(i) for i in np.flatnonzero(flagged)}

    valid_count = 0
    previous = None
    segment = 0
    with (args.output / "observations.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "video_seconds", "clock_raw", "period_raw", "clock_confidence",
            "period_confidence", "clock_seconds", "period", "valid",
            "sequence_id", "transition",
        ])
        for idx, (timestamp, (clock, period)) in enumerate(zip(pts, readings)):
            confidence = min(clock[1] or 0, period[1] or 0)
            seconds, p, valid = parse_reading(clock[0], period[0], confidence, effective_min_conf)
            if valid and idx in suppressed_indices:
                seconds, p, valid = None, None, False
            transition = "unreadable"
            if valid:
                valid_count += 1
                transition = "start"
                if previous:
                    t0, s0, p0 = previous
                    delta = s0 - seconds
                    transition = "continuous" if p == p0 and 0 <= delta <= timestamp - t0 + 2 else "discontinuity"
                    if timestamp - t0 > 2:
                        transition = "gap"
                    if transition != "continuous":
                        segment += 1
                previous = (timestamp, seconds, p)
            writer.writerow([
                timestamp, clock[0], period[0], clock[1], period[1],
                seconds, p, valid, segment, transition,
            ])

    if dedicated_reader is not None:
        providers_used = list(dedicated_reader.providers)
    elif role_reader is not None:
        providers_used = role_reader.reader._session.get_providers()
    else:
        providers_used = ["CPUExecutionProvider"]

    summary = {
        "engine": engine,
        "acceleration": {
            "engine": engine,
            "decode_mode": decode_mode,
            "hls_parallel": use_parallel_hls,
            "hls_workers": hls_workers if use_parallel_hls else 0,
            "hls_segments": len(hls_playlist.segments) if (use_parallel_hls and hls_playlist is not None) else 0,
            "gather": args.gather or bool(args.trt_cache),
            "cache": args.cache_crops,
            "adaptive": args.adaptive,
            "prefetch": use_prefetch,
            "nvdec": decode_mode in ("cuvid_crop", "cuda_hwaccel"),
            "fast_layout": str(args.fast_layout or cfg.get("layout_model_sha256") or ""),
            "providers": providers_used,
            "dedicated_ocr": {
                "model_only": model_only,
                "attempted_pairs": dedicated_reader.attempted_pairs,
                "accepted_positive": dedicated_reader.accepted_positive,
                "accepted_blank": dedicated_reader.accepted_blank,
                "fallback_pairs": dedicated_reader.fallback_pairs,
                "temporal_outliers_suppressed": len(suppressed_indices),
                "sha256": dedicated_reader.sha256,
            } if dedicated_reader is not None else None,
            "clock_student": {
                "accepted": reader.accepted,
                "attempted": reader.attempted,
                "sha256": hashlib.sha256(args.experimental_clock.read_bytes()).hexdigest(),
            } if (args.experimental_clock and dedicated_reader is None) else None,
        },
        "video": str(args.video.resolve()),
        "source_size": args.video.stat().st_size,
        "source_mtime_ns": args.video.stat().st_mtime_ns,
        "duration_seconds": float(probe["format"]["duration"]),
        "frame_read_seconds": frame_read_seconds,
        "config": cfg,
        "start_seconds": args.start_seconds,
        "requested_seconds": args.seconds,
        "script_sha256": run_hashes["extract.py"],
        "code_hashes": run_hashes,
        "parser_sha256": run_hashes["readings.py"],
        "runtime": {"onnxruntime": ort.__version__, "numpy": np.__version__},
        "observations": len(readings),
        "valid": valid_count,
        "ocr_seconds": ocr_seconds,
        "wall_seconds": time.perf_counter() - started,
        "layout_seconds": layout_seconds,
        "batch_frames": frames_per_batch,
        "layout_policy": "validated alternate layouts; reject conflicting readings",
        "layout_detected": sum(fields is not None for fields in detected_layouts),
        "timestamp_basis": "selected decoded frame PTS; FFmpeg default input start normalization",
        "provider": providers_used,
        "status": "unreviewed OCR; sequence flags do not classify live play or replay",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
