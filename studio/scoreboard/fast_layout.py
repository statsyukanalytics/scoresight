"""Dedicated hockey scoreboard layout detector, early multi-frame geometry lock, and T4 ROI tracker.

Runs purely on `onnxruntime` + `numpy` + `cv2` at runtime (zero PyTorch dependency on T4 workers),
with parallel 4-thread two-stage keyframe probing, 1D separable edge-profile jitter tracking,
and automatic NVDEC hardware-crop capability probing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from .auto_layout import iou
from .dedicated_ocr import DEDICATED_MODELS_DIR, verify_bundled_sha256
from .field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS, alternatives_for
from .readings import parse_reading
from .runtime import create_t4_session

LAYOUT_CLASSES = ("board", "clock", "period", "penalty")
DET_W = 640
DET_H = 360
DET_STRIDE = 4

DEFAULT_LAYOUT_MODEL = DEDICATED_MODELS_DIR / "scoreboard_layout.onnx"
_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)


def __getattr__(name: str):
    if name == "ScoreboardLayoutNet":
        from .models_torch import ScoreboardLayoutNet

        return ScoreboardLayoutNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def default_layout_model_path() -> Path:
    override = os.environ.get("SCORESIGHT_LAYOUT_MODEL", "").strip()
    return Path(override) if override else DEFAULT_LAYOUT_MODEL


@dataclass(frozen=True)
class LayoutBox:
    kind: str
    rect: tuple[int, int, int, int]
    score: float


def _as_numpy(arr) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    # Support PyTorch tensors transparently during training / unit tests without importing torch globally
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def decode_layout_batch(
    hm_logits,
    wh,
    off,
    orig_w: int,
    orig_h: int,
    *,
    min_score: float = 0.25,
    topk: int = 16,
) -> list[list[LayoutBox]]:
    """Pure NumPy + OpenCV 3x3 max-pool peak decoder for CenterNet heatmaps."""
    hm_np = _as_numpy(hm_logits).astype(np.float32, copy=False)
    wh_np = _as_numpy(wh).astype(np.float32, copy=False)
    off_np = _as_numpy(off).astype(np.float32, copy=False)

    probs = 1.0 / (1.0 + np.exp(-np.clip(hm_np, -40.0, 40.0)))
    bsz, num_cls, gh, gw = probs.shape
    sx = orig_w / float(gw)
    sy = orig_h / float(gh)

    batch_out: list[list[LayoutBox]] = []
    for b in range(bsz):
        peaks = np.empty_like(probs[b])
        for c in range(num_cls):
            plane = probs[b, c]
            dil = cv2.dilate(plane, _KERNEL_3X3)
            peaks[c] = np.where(plane >= dil - 1e-12, plane, 0.0)

        flat = peaks.reshape(-1)
        k = min(topk, flat.shape[0])
        if k <= 0:
            batch_out.append([])
            continue
        top_idx = np.argpartition(flat, -k)[-k:]
        top_idx = top_idx[np.argsort(-flat[top_idx])]

        boxes: list[LayoutBox] = []
        for flat_idx in top_idx:
            s_val = float(flat[flat_idx])
            if s_val < min_score:
                break
            cls_id = int(flat_idx // (gh * gw))
            rem = int(flat_idx % (gh * gw))
            gy = rem // gw
            gx = rem % gw
            cx = (gx + float(off_np[b, 0, gy, gx])) * sx
            cy = (gy + float(off_np[b, 1, gy, gx])) * sy
            bw = float(wh_np[b, 0, gy, gx]) * sx
            bh = float(wh_np[b, 1, gy, gx]) * sy
            x1 = max(0, int(round(cx - bw * 0.5)))
            y1 = min(orig_h, max(0, int(round(cy - bh * 0.5))))
            x2 = min(orig_w, int(round(cx + bw * 0.5)))
            y2 = min(orig_h, int(round(cy + bh * 0.5)))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                boxes.append(
                    LayoutBox(LAYOUT_CLASSES[cls_id], (x1, y1, x2 - x1, y2 - y1), s_val)
                )
        batch_out.append(boxes)
    return batch_out


class FastLayoutDetector:
    """Fast ONNX Runtime (or lazy PyTorch .pt) wrapper around ScoreboardLayoutNet."""

    def __init__(
        self, checkpoint_path: str | Path | None = None, device: str | None = None
    ):
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_layout_model_path()
        )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Scoreboard layout model not found: {self.checkpoint_path}"
            )

        self._session = None
        self.model = None
        if self.checkpoint_path.suffix.lower() == ".onnx":
            self.sha256 = verify_bundled_sha256(self.checkpoint_path, "layout_model")
            self._session = create_t4_session(self.checkpoint_path)
            self.providers = self._session.get_providers()
        else:
            import torch
            from .models_torch import ScoreboardLayoutNet

            self.sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._torch_device = torch.device(device)
            self.model = ScoreboardLayoutNet()
            ckpt = torch.load(
                str(self.checkpoint_path), map_location="cpu", weights_only=True
            )
            state = (
                ckpt["model_state_dict"]
                if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                else ckpt
            )
            self.model.load_state_dict(state, strict=True)
            self.model.to(self._torch_device).eval()
            self.providers = [
                "PyTorchCUDA" if self._torch_device.type == "cuda" else "PyTorchCPU"
            ]

    def detect_many(
        self, frames: list[np.ndarray], min_score: float = 0.22
    ) -> list[list[LayoutBox]]:
        if not frames:
            return []
        orig_h, orig_w = frames[0].shape[:2]
        resized = np.stack(
            [
                cv2.resize(f, (DET_W, DET_H), interpolation=cv2.INTER_AREA).transpose(
                    2, 0, 1
                )
                for f in frames
            ]
        )
        x_np = np.ascontiguousarray(resized, dtype=np.float32) * np.float32(1.0 / 255.0)
        if self._session is not None:
            hm, wh, off = self._session.run(None, {"frames_bgr": x_np})
            return decode_layout_batch(hm, wh, off, orig_w, orig_h, min_score=min_score)

        import torch

        with torch.inference_mode():
            xt = torch.from_numpy(x_np).to(self._torch_device)
            hm, wh, off = self.model(xt)
            return decode_layout_batch(
                hm.float(), wh.float(), off.float(), orig_w, orig_h, min_score=min_score
            )

    def detect(self, frame: np.ndarray, min_score: float = 0.22) -> list[LayoutBox]:
        return self.detect_many([frame], min_score=min_score)[0]


def _clamp_rect(
    rect: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int] | None:
    x, y, w, h = rect
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(width, int(round(x + w)))
    y2 = min(height, int(round(y + h)))
    if x2 - x1 < 12 or y2 - y1 < 10:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def _pad_rect(
    rect: tuple[int, int, int, int], pad_x: int, pad_y: int, width: int, height: int
) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def generate_candidate_pairs(
    boxes: list[LayoutBox],
    width: int,
    height: int,
    *,
    dfine_detections=None,
) -> tuple[
    list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]],
    list[tuple[int, int, int, int]],
]:
    """Build candidate (clock_rect, period_rect) pairs + penalty exclusion zones."""
    penalty_rects = [b.rect for b in boxes if b.kind == "penalty" and b.score >= 0.28]
    clocks = [b.rect for b in boxes if b.kind == "clock" and b.score >= 0.22]
    periods = [b.rect for b in boxes if b.kind == "period" and b.score >= 0.20]
    # The detector can call the period box a penalty timer; the period reader rejects real timers.
    periods += [
        b.rect
        for b in boxes
        if b.kind == "penalty"
        and b.score >= 0.20
        and not any(iou(b.rect, p) > 0.70 for p in periods)
    ]

    if dfine_detections:
        for d in dfine_detections:
            if d.kind == "board":
                continue
            x, y, w, h = d.rect
            if w > width * 0.25 or h > height * 0.15 or w < 12 or h < 10:
                continue
            pad = 0.10 * h
            r = _clamp_rect((x - pad, y - pad, w + 2 * pad, h + 2 * pad), width, height)
            if r is None:
                continue
            if d.kind in ("clock", "other") and not any(
                iou(r, c) > 0.75 for c in clocks
            ):
                clocks.append(r)
            if d.kind in ("period", "other") and not any(
                iou(r, p) > 0.75 for p in periods
            ):
                periods.append(r)

    clocks = [
        c for c in clocks if not any(iou(c, pen) >= 0.30 for pen in penalty_rects)
    ]

    augmented_periods = list(periods)
    for cx, cy, cw, ch in clocks[:10]:
        pw_est = max(28, int(round(cw * 0.74)))
        dx_center = (cw - pw_est) // 2
        companions = [
            (cx + dx_center, cy - ch - 2, pw_est, ch + 2),
            (cx + dx_center, cy + ch - 2, pw_est, ch + 2),
            (cx - pw_est - 6, cy, pw_est, ch),
            (cx + cw + 6, cy, pw_est, ch),
        ]
        for comp in companions:
            cr = _clamp_rect(comp, width, height)
            if cr is not None and not any(iou(cr, p) > 0.70 for p in augmented_periods):
                augmented_periods.append(cr)

    pairs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for c in clocks:
        cx, cy, cw, ch = c
        if not (1.3 <= cw / max(1, ch) <= 4.8):
            continue
        for p in augmented_periods:
            if iou(c, p) > 0.28:
                continue
            px, py, pw, ph = p
            if not (0.9 <= pw / max(1, ph) <= 4.2):
                continue
            if max(ch, ph) / max(1, min(ch, ph)) > 2.2:
                continue
            gap = math.hypot(
                max(0, cx - px - pw, px - cx - cw), max(0, cy - py - ph, py - cy - ch)
            )
            if gap > 3.2 * max(ch, ph):
                continue
            if not any(iou(c, ec) > 0.82 and iou(p, ep) > 0.82 for ec, ep in pairs):
                pairs.append((c, p))
    return pairs, penalty_rects


@dataclass
class ReferenceEdgeProfile:
    """Separable 1D horizontal & vertical edge signature for <0.004 ms/frame jitter tracking."""

    hx: np.ndarray
    vy: np.ndarray
    hx_norm: float
    vy_norm: float
    shape: tuple[int, int]


def build_edge_profile(
    roi_bgr: np.ndarray, max_shift: int = 2
) -> ReferenceEdgeProfile | None:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h <= 2 * max_shift + 6 or w <= 2 * max_shift + 6:
        return None
    hx_full = np.abs(np.diff(gray, axis=1)).mean(axis=0)  # (w-1,)
    vy_full = np.abs(np.diff(gray, axis=0)).mean(axis=1)  # (h-1,)
    hx_core = hx_full[max_shift : len(hx_full) - max_shift].copy()
    vy_core = vy_full[max_shift : len(vy_full) - max_shift].copy()
    hx_core -= hx_core.mean()
    vy_core -= vy_core.mean()
    hx_norm = float(np.linalg.norm(hx_core))
    vy_norm = float(np.linalg.norm(vy_core))
    if hx_norm < 1e-3 or vy_norm < 1e-3:
        return None
    return ReferenceEdgeProfile(
        hx=hx_core, vy=vy_core, hx_norm=hx_norm, vy_norm=vy_norm, shape=(h, w)
    )


@dataclass
class DiscoveredLayout:
    primary: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    layouts: list[list[tuple[int, int, int, int]]]
    roi: tuple[int, int, int, int]
    discovery_seconds: float
    probe_frames: int
    supporting_hits: int
    contested: bool = False  # another box on the same clock read it differently
    reference_patch: ReferenceEdgeProfile | np.ndarray | None = field(
        default=None, repr=False
    )


def _probe_timestamps_parallel(
    video_source: str | Path,
    ffmpeg: str,
    width: int,
    height: int,
    timestamps_s: list[float],
    headers: list[str] | None = None,
    max_workers: int = 4,
    hls_playlist=None,
) -> list[tuple[float, np.ndarray]]:
    """Parallel FFmpeg keyframe probe (uses direct `.ts` segments when `hls_playlist` is given)."""
    hdrs = list(headers or [])
    frame_bytes = width * height * 3
    creationflags = 0x08000000 if os.name == "nt" else 0
    if hls_playlist is not None:
        from .hls_stream import segment_for_timestamp

        max_workers = max(max_workers, 8)
        # Strip HLS-demuxer-only flags (-http_persistent / -http_multiple) when probing single .ts segments
        from .linked_replay import ffmpeg_headers

        hdrs = ffmpeg_headers(hls_playlist.http_headers)

    def fetch_one(ts: float) -> tuple[float, np.ndarray] | None:
        if hls_playlist is not None:
            _, seg_url = segment_for_timestamp(hls_playlist, float(ts))
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                *hdrs,
                "-i",
                seg_url,
                "-frames:v",
                "1",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        else:
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{float(ts):.2f}",
                *hdrs,
                "-i",
                str(video_source),
                "-frames:v",
                "1",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        try:
            raw = subprocess.check_output(cmd, creationflags=creationflags, timeout=15)
        except (subprocess.SubprocessError, OSError):
            return None
        if len(raw) != frame_bytes:
            return None
        return (
            float(ts),
            np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy(),
        )

    workers = min(max_workers, max(1, len(timestamps_s)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fetched = list(pool.map(fetch_one, timestamps_s))
    return [item for item in fetched if item is not None]


def _profile_clusters(probed, ocr_reader, width, height, existing) -> list[dict]:
    """Read the probe frames at every built-in broadcast layout; each layout that reads becomes a cluster."""
    from .field_layouts import profile_layouts, profiles

    pairs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for prof in profiles():
        if abs(prof["width"] / prof["height"] - width / height) > 0.02:
            continue
        sx, sy = width / prof["width"], height / prof["height"]
        for pair in profile_layouts(prof):
            c, p = (
                (round(x * sx), round(y * sy), max(1, round(w * sx)), max(1, round(h * sy)))
                for x, y, w, h in pair
            )
            if not any(iou(c, a) > 0.85 and iou(p, b) > 0.85 for a, b in pairs):
                pairs.append((c, p))
    if not pairs:
        return []
    crops = []
    for _, frame in probed:
        for (cx, cy, cw, ch), (px, py, pw, ph) in pairs:
            # No border: the scan reads these patches bare, and some only read with one.
            crops.append(frame[cy : cy + ch, cx : cx + cw])
            crops.append(frame[py : py + ph, px : px + pw])
    vals = ocr_reader.recognize(
        crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * (len(pairs) * len(probed))
    )
    found = []
    for i, (c, p) in enumerate(pairs):
        hits = []
        for f_idx in range(len(probed)):
            k = 2 * (f_idx * len(pairs) + i)
            (c_txt, cc), (p_txt, pc) = vals[k], vals[k + 1]
            conf = min(cc or 0.0, pc or 0.0)
            sec, per, ok = parse_reading(c_txt, p_txt, conf, 0.82)
            if ok:
                hits.append((c, p, float(sec), int(per), float(conf), 0.0, f_idx))
        if hits and not any(
            iou(c, cl["c_rep"]) > 0.80
            and iou(p, cl["p_rep"]) > 0.80
            and len(cl["hits"]) > len(hits)
            for cl in existing
        ):
            found.append({"c_rep": c, "p_rep": p, "hits": hits, "penalty_flags": 0, "builtin": True})
    return found


def _clock_rises(cluster: dict, probed) -> int:
    """How often the clock went up inside a period, which a real one never does."""
    reads = sorted((probed[h[6]][0], h[3], h[2]) for h in cluster["hits"])
    return sum(b[1] < a[1] or (b[1] == a[1] and b[2] > a[2]) for a, b in zip(reads, reads[1:]))


def _contested(best: dict, clusters: list[dict]) -> bool:
    times = {h[6]: (h[2], h[3]) for h in best["hits"]}
    return any(
        times.get(h[6], (h[2], h[3])) != (h[2], h[3])
        for cl in clusters
        if cl is not best and iou(cl["c_rep"], best["c_rep"]) >= 0.40
        for h in cl["hits"]
    )


def _settle_same_clock(clusters: list[dict], probed) -> dict:
    """The top cluster, after a built-in layout replaces the boxes on the same clock it makes useless.

    Where two kept boxes disagree the scan reads nothing, so a second box must earn its place. A
    detected box can take in the edge beside the clock and read 7:44 as 17:44. It goes if it makes the
    clock go up inside a period, or if it adds nothing to what the built-in layout reads. Otherwise
    both stay: a built-in layout can fit one period's lettering and miss the others.
    """
    best = clusters[0]
    same = [cl for cl in clusters if iou(cl["c_rep"], best["c_rep"]) >= 0.40]
    builtin = max(
        (cl for cl in same if cl.get("builtin")),
        key=lambda cl: (len(cl["hits"]), -_clock_rises(cl, probed)),
        default=None,
    )
    if builtin is None:
        return best

    def reads(cl):
        return {h[6]: (h[2], h[3]) for h in cl["hits"]}

    known = reads(builtin)

    def is_useless(cl):
        if cl is builtin or len(cl["hits"]) > len(builtin["hits"]):
            return False
        worse = _clock_rises(cl, probed) - _clock_rises(builtin, probed)
        seen = reads(cl)
        return worse > 0 or (worse == 0 and (seen == known or seen.keys() < known.keys()))

    useless = [cl for cl in same if is_useless(cl)]
    if any(best is cl for cl in useless):
        best = builtin
    clusters[:] = [best] + [
        cl for cl in clusters if cl is not best and not any(cl is other for other in useless)
    ]
    return best


def discover_layout_from_frames(
    probed: list[tuple[float, np.ndarray]],
    ocr_reader,
    *,
    fast_detector: FastLayoutDetector | None = None,
    dfine_detector=None,
) -> DiscoveredLayout | None:
    """Identify and verify the true broadcast game-clock + period geometry from probed frames."""
    t0 = time.perf_counter()
    if not probed:
        return None
    height, width = probed[0][1].shape[:2]
    imgs = [f for _, f in probed]

    fast_boxes_per_frame = (
        fast_detector.detect_many(imgs, min_score=0.20)
        if fast_detector is not None
        else [[] for _ in imgs]
    )

    clusters: list[dict] = []

    def run_pass(use_dfine: bool) -> None:
        for f_idx, (ts, frame) in enumerate(probed):
            df_dets = []
            if use_dfine and dfine_detector is not None:
                df_dets.extend(dfine_detector.detect(frame, min_score=0.25))
                for tx, ty in ((0, 0), (width // 2, 0)):
                    for d in dfine_detector.detect(
                        frame[ty : ty + height // 2, tx : tx + width // 2],
                        min_score=0.25,
                    ):
                        rx, ry, rw, rh = d.rect
                        df_dets.append(
                            type(d)(d.kind, (rx + tx, ry + ty, rw, rh), d.score)
                        )

            pairs, pen_rects = generate_candidate_pairs(
                fast_boxes_per_frame[f_idx], width, height, dfine_detections=df_dets
            )
            if not pairs:
                continue

            # Batch-evaluate all candidate pairs on this probe frame in one single OCR call!
            cand_pairs = pairs[:24]
            batch_crops = []
            for c_rect, p_rect in cand_pairs:
                cx, cy, cw, ch = c_rect
                px, py, pw, ph = p_rect
                batch_crops.append(frame[cy : cy + ch, cx : cx + cw])
                batch_crops.append(
                    cv2.copyMakeBorder(
                        frame[py : py + ph, px : px + pw],
                        3,
                        3,
                        4,
                        4,
                        cv2.BORDER_REPLICATE,
                    )
                )
            batch_vals = ocr_reader.recognize(
                batch_crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(cand_pairs)
            )

            frame_hits = []
            retry_pairs = []
            for idx_p, (c_rect, p_rect) in enumerate(cand_pairs):
                (c_txt, cc), (p_txt, pc) = (
                    batch_vals[2 * idx_p],
                    batch_vals[2 * idx_p + 1],
                )
                conf = min(cc or 0.0, pc or 0.0)
                sec, per, ok = parse_reading(c_txt, p_txt, conf, 0.82)
                if ok:
                    pen_ov = max([0.0] + [iou(c_rect, pr) for pr in pen_rects])
                    frame_hits.append(
                        (
                            c_rect,
                            p_rect,
                            float(sec),
                            int(per),
                            float(conf),
                            pen_ov,
                            f_idx,
                        )
                    )
                elif (cc or 0.0) >= 0.85 and parse_reading(c_txt, "1ST", 1.0, 0.8)[2]:
                    retry_pairs.append((c_rect, p_rect))

            if retry_pairs:
                retry_crops = []
                for c_rect, p_rect in retry_pairs:
                    cx, cy, cw, ch = c_rect
                    pr2 = _pad_rect(p_rect, 3, 4, width, height)
                    retry_crops.append(frame[cy : cy + ch, cx : cx + cw])
                    retry_crops.append(
                        cv2.copyMakeBorder(
                            frame[pr2[1] : pr2[1] + pr2[3], pr2[0] : pr2[0] + pr2[2]],
                            3,
                            3,
                            3,
                            3,
                            cv2.BORDER_REPLICATE,
                        )
                    )
                r_vals = ocr_reader.recognize(
                    retry_crops,
                    [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(retry_pairs),
                )
                for r_i, (c_rect, p_rect) in enumerate(retry_pairs):
                    (c_txt2, cc2), (p_txt2, pc2) = r_vals[2 * r_i], r_vals[2 * r_i + 1]
                    conf2 = min(cc2 or 0.0, pc2 or 0.0)
                    sec2, per2, ok2 = parse_reading(c_txt2, p_txt2, conf2, 0.82)
                    if ok2:
                        pen_ov = max([0.0] + [iou(c_rect, pr) for pr in pen_rects])
                        frame_hits.append(
                            (
                                c_rect,
                                p_rect,
                                float(sec2),
                                int(per2),
                                float(conf2),
                                pen_ov,
                                f_idx,
                            )
                        )

            if not frame_hits:
                continue

            distinct_clocks: list[tuple] = []
            for hit in sorted(
                frame_hits, key=lambda h: (-int(h[2] > 300), -h[2], -h[4])
            ):
                if not any(iou(hit[0], dc[0]) >= 0.45 for dc in distinct_clocks):
                    distinct_clocks.append(hit)

            winner = distinct_clocks[0]
            losers = distinct_clocks[1:]

            matched_cluster = None
            for cl in clusters:
                if (
                    iou(winner[0], cl["c_rep"]) >= 0.40
                    and iou(winner[1], cl["p_rep"]) >= 0.35
                ):
                    matched_cluster = cl
                    break
            if matched_cluster is None:
                matched_cluster = {
                    "c_rep": winner[0],
                    "p_rep": winner[1],
                    "hits": [],
                    "penalty_flags": 0,
                }
                clusters.append(matched_cluster)
            matched_cluster["hits"].append(winner)
            cs = np.array([h[0] for h in matched_cluster["hits"]])
            ps = np.array([h[1] for h in matched_cluster["hits"]])
            matched_cluster["c_rep"] = tuple(
                int(round(v)) for v in np.median(cs, axis=0)
            )
            matched_cluster["p_rep"] = tuple(
                int(round(v)) for v in np.median(ps, axis=0)
            )

            for loser in losers:
                for cl in clusters:
                    if iou(loser[0], cl["c_rep"]) >= 0.40:
                        cl["penalty_flags"] += 1

    if fast_detector is not None:
        run_pass(use_dfine=False)

    best_hits = max((len(c["hits"]) for c in clusters), default=0)
    if best_hits < 2 and dfine_detector is not None:
        run_pass(use_dfine=True)

    clusters.extend(_profile_clusters(probed, ocr_reader, width, height, clusters))

    if not clusters:
        return None

    def cluster_score(cl: dict) -> float:
        hits = cl["hits"]
        n_hits = len(hits)
        n_gt_300 = sum(1 for h in hits if h[2] > 300.0)
        n_gt_120 = sum(1 for h in hits if h[2] > 120.0)
        periods_seen = len({h[3] for h in hits})
        mean_conf = sum(h[4] for h in hits) / max(1, n_hits)
        pen_cost = 4.0 * cl["penalty_flags"] + 2.0 * sum(h[5] for h in hits)
        return (
            n_hits * 1.5
            + n_gt_300 * 2.5
            + n_gt_120 * 1.0
            + periods_seen * 1.2
            + mean_conf
            - pen_cost
        )

    clusters.sort(key=cluster_score, reverse=True)
    best = _settle_same_clock(clusters, probed)
    contested = _contested(best, clusters)
    if cluster_score(best) <= 0:
        return None

    c_box = best["c_rep"]
    p_box = best["p_rep"]

    # Batched margin refinement on up to 5 hit frames (keep period width modest so adjacent SHOT dividers stay out)
    hit_frames = [probed[h[6]][1] for h in best["hits"][:5]]
    best_c_box, best_p_box = c_box, p_box
    best_margin_conf = -1.0
    margin_grid = [
        (c_pad, p_pad)
        for c_pad in ((0, 0), (2, 1))
        for p_pad in ((0, 1), (2, 2), (2, 3))
    ]
    if best.get("builtin"):
        margin_grid = [((0, 0), (0, 0))]
    for c_pad, p_pad in margin_grid:
        cand_c = _pad_rect(c_box, c_pad[0], c_pad[1], width, height)
        cand_p = _pad_rect(p_box, p_pad[0], p_pad[1], width, height)
        if iou(cand_c, cand_p) > 0.25:
            continue
        m_crops = []
        for hf in hit_frames:
            m_crops.append(
                hf[cand_c[1] : cand_c[1] + cand_c[3], cand_c[0] : cand_c[0] + cand_c[2]]
            )
            m_crops.append(
                cv2.copyMakeBorder(
                    hf[
                        cand_p[1] : cand_p[1] + cand_p[3],
                        cand_p[0] : cand_p[0] + cand_p[2],
                    ],
                    3,
                    3,
                    4,
                    4,
                    cv2.BORDER_REPLICATE,
                )
            )
        m_vals = ocr_reader.recognize(
            m_crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(hit_frames)
        )
        confs = []
        for k in range(len(hit_frames)):
            (ct, cc), (pt, pc) = m_vals[2 * k], m_vals[2 * k + 1]
            c_min = min(cc or 0.0, pc or 0.0)
            if parse_reading(ct, pt, c_min, 0.82)[2]:
                confs.append(c_min)
        score_m = len(confs) + (sum(confs) / max(1, len(confs))) * 0.5
        if score_m > best_margin_conf:
            best_margin_conf = score_m
            best_c_box, best_p_box = cand_c, cand_p

    primary = (best_c_box, best_p_box)
    layouts = alternatives_for(list(primary), width, height)

    for alt_cl in clusters[1:]:
        if (
            alt_cl["penalty_flags"] == 0
            and sum(1 for h in alt_cl["hits"] if h[2] > 300.0) >= 2
        ):
            alt_pair = [alt_cl["c_rep"], alt_cl["p_rep"]]
            if not any(
                all(iou(a, b) > 0.80 for a, b in zip(alt_pair, ex)) for ex in layouts
            ):
                layouts.append(alt_pair)

    all_boxes = [b for pair in layouts for b in pair]
    rx1 = max(0, (min(b[0] for b in all_boxes) - 20) // 2 * 2)
    ry1 = max(0, (min(b[1] for b in all_boxes) - 20) // 2 * 2)
    rx2 = min(width, ((max(b[0] + b[2] for b in all_boxes) + 21) // 2) * 2)
    ry2 = min(height, ((max(b[1] + b[3] for b in all_boxes) + 21) // 2) * 2)
    roi = (rx1, ry1, rx2 - rx1, ry2 - ry1)

    ref_profile = (
        build_edge_profile(hit_frames[0][ry1:ry2, rx1:rx2]) if hit_frames else None
    )

    return DiscoveredLayout(
        primary=primary,
        layouts=layouts,
        roi=roi,
        discovery_seconds=time.perf_counter() - t0,
        probe_frames=len(probed),
        supporting_hits=len(best["hits"]),
        contested=contested,
        reference_patch=ref_profile,
    )


def discover_video_layout(
    video_source: str | Path,
    ffmpeg: str,
    width: int,
    height: int,
    duration_seconds: float,
    ocr_reader,
    *,
    headers: list[str] | None = None,
    start_seconds: float = 0.0,
    requested_seconds: float | None = None,
    fast_detector: FastLayoutDetector | None = None,
    dfine_detector=None,
    num_probes: int = 18,
    hls_playlist=None,
) -> DiscoveredLayout | None:
    """Two-stage parallel early layout discovery (~1.5-2.5s on T4 / RTX GPUs)."""
    t0 = time.perf_counter()
    end_s = (
        min(duration_seconds, start_seconds + requested_seconds)
        if requested_seconds
        else duration_seconds
    )
    span = max(1.0, end_s - start_seconds)

    if span <= 45.0:
        ts_all = list(
            np.linspace(
                start_seconds, start_seconds + span * 0.92, min(8, max(3, int(span)))
            )
        )
        probed = _probe_timestamps_parallel(
            video_source,
            ffmpeg,
            width,
            height,
            ts_all,
            headers=headers,
            hls_playlist=hls_playlist,
        )
        found = discover_layout_from_frames(
            probed,
            ocr_reader,
            fast_detector=fast_detector,
            dfine_detector=dfine_detector,
        )
        if found is not None:
            found.discovery_seconds = time.perf_counter() - t0
        return found

    # Stage 1: Fast 8-frame parallel probe across the broadcast; early-exit if >= 4 clean hits lock geometry!
    stage1_count = min(8, num_probes)
    ts_stage1 = list(
        np.linspace(
            start_seconds + span * 0.06, start_seconds + span * 0.88, stage1_count
        )
    )
    probed = _probe_timestamps_parallel(
        video_source,
        ffmpeg,
        width,
        height,
        ts_stage1,
        headers=headers,
        hls_playlist=hls_playlist,
    )
    found = discover_layout_from_frames(
        probed, ocr_reader, fast_detector=fast_detector, dfine_detector=None
    )
    if found is not None and found.supporting_hits >= 4 and not found.contested:
        found.discovery_seconds = time.perf_counter() - t0
        return found

    # Stage 2: Probe remaining interleaved timestamps if Stage 1 hit commercials/intermissions
    rem_count = max(4, num_probes - stage1_count)
    ts_stage2 = list(
        np.linspace(start_seconds + span * 0.11, start_seconds + span * 0.93, rem_count)
    )
    probed.extend(
        _probe_timestamps_parallel(
            video_source,
            ffmpeg,
            width,
            height,
            ts_stage2,
            headers=headers,
            hls_playlist=hls_playlist,
        )
    )
    found = discover_layout_from_frames(
        probed, ocr_reader, fast_detector=fast_detector, dfine_detector=dfine_detector
    )
    if found is not None:
        found.discovery_seconds = time.perf_counter() - t0
    return found


def track_jitter_offset(
    roi_bgr: np.ndarray,
    ref_profile: ReferenceEdgeProfile | np.ndarray | None,
    max_shift: int = 2,
    local_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, bool]:
    """<0.004 ms/frame blank pre-screen + separable 1D edge-profile jitter tracker."""
    if local_boxes:
        # Fast peak-to-peak contrast check restricted strictly to the clock/period pixels
        max_ptp = 0
        for lx, ly, lw, lh in local_boxes[:2]:
            sub = roi_bgr[ly : ly + lh, lx : lx + lw]
            if sub.size:
                ptp = int(sub.max()) - int(sub.min())
                if ptp > max_ptp:
                    max_ptp = ptp
        if max_ptp < 18:
            return 0, 0, False
    else:
        if int(roi_bgr.max()) - int(roi_bgr.min()) < 18:
            return 0, 0, False

    if (
        ref_profile is None
        or max_shift <= 0
        or not isinstance(ref_profile, ReferenceEdgeProfile)
    ):
        return 0, 0, True

    h, w = roi_bgr.shape[:2]
    if (h, w) != ref_profile.shape:
        return 0, 0, True

    # Fast integer luminance approximation (B + 2*G + R) >> 2 avoids cvtColor float overhead
    gray = (
        roi_bgr[:, :, 0].astype(np.int32)
        + (roi_bgr[:, :, 1].astype(np.int32) << 1)
        + roi_bgr[:, :, 2].astype(np.int32)
    ).astype(np.float32) * 0.25

    hx_full = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    vy_full = np.abs(np.diff(gray, axis=0)).mean(axis=1)

    len_hx = len(ref_profile.hx)
    best_dx, best_cx = 0, -1.0
    for dx in range(-max_shift, max_shift + 1):
        seg = hx_full[max_shift + dx : max_shift + dx + len_hx]
        seg_c = seg - seg.mean()
        corr = float(np.dot(ref_profile.hx, seg_c)) / (
            float(np.linalg.norm(seg_c)) * ref_profile.hx_norm + 1e-6
        )
        if corr > best_cx:
            best_cx = corr
            best_dx = dx

    len_vy = len(ref_profile.vy)
    best_dy, best_cy = 0, -1.0
    for dy in range(-max_shift, max_shift + 1):
        seg = vy_full[max_shift + dy : max_shift + dy + len_vy]
        seg_c = seg - seg.mean()
        corr = float(np.dot(ref_profile.vy, seg_c)) / (
            float(np.linalg.norm(seg_c)) * ref_profile.vy_norm + 1e-6
        )
        if corr > best_cy:
            best_cy = corr
            best_dy = dy

    if min(best_cx, best_cy) < 0.25:
        return 0, 0, True
    return best_dx, best_dy, True


def select_video_decode_command(
    ffmpeg: str,
    source: str,
    headers: list[str],
    codec_name: str,
    vid_w: int,
    vid_h: int,
    crop_rect: tuple[int, int, int, int],
    sample_hz: float,
    start_seconds: float = 0.0,
    requested_seconds: float | None = None,
    replay_id: str | None = None,
    prefer_nvdec: bool = True,
    stdin_mpegts: bool = False,
    probe_source: str | None = None,
) -> tuple[list[str], str]:
    """Build the fastest supported FFmpeg decode + crop command for T4 / RTX / CPU.

    Probes hardware NVDEC (`h264_cuvid` / `hevc_cuvid` crop, then `-hwaccel cuda`) on a
    1-frame smoke check (<150 ms) so T4 Batch workers get full NVDEC acceleration on both
    direct MP4 files and parallel-piped MPEG-TS HLS replays.
    """
    left, top, width, height = crop_rect
    sel_expr = f"select='gte(t,{start_seconds})*(isnan(prev_selected_t)+gte(t-prev_selected_t,{1.0 / sample_hz}))'"
    creationflags = 0x08000000 if os.name == "nt" else 0
    probe_target = probe_source or source

    def _build(mode: str) -> list[str]:
        cmd = [ffmpeg, "-hide_banner", "-nostats"]
        if mode == "cuvid_crop":
            cuvid_dec = "h264_cuvid" if codec_name == "h264" else "hevc_cuvid"
            c_bottom = vid_h - (top + height)
            c_right = vid_w - (left + width)
            cmd += ["-c:v", cuvid_dec, "-crop", f"{top}x{c_bottom}x{left}x{c_right}"]
            vf = f"{sel_expr},showinfo=checksum=0"
        elif mode == "cuda_hwaccel":
            cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            vf = f"{sel_expr},hwdownload,format=nv12,crop={width}:{height}:{left}:{top},showinfo=checksum=0"
        else:
            cmd += ["-threads", "4"]
            vf = f"{sel_expr},showinfo=checksum=0,crop={width}:{height}:{left}:{top}:exact=1"

        if not stdin_mpegts:
            if start_seconds:
                cmd += ["-copyts", "-start_at_zero", "-ss", str(start_seconds)]
            if requested_seconds:
                cmd += ["-t", str(requested_seconds)]
            if replay_id:
                cmd += ["-thread_queue_size", "2048"]
            cmd += [*headers, "-i", source]
        else:
            cmd += [
                "-probesize",
                "2M",
                "-analyzeduration",
                "2M",
                "-f",
                "mpegts",
                "-i",
                "pipe:0",
            ]
        cmd += [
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
        return cmd

    if prefer_nvdec and os.environ.get("SCORESIGHT_DEVICE", "cpu").lower() == "cuda":
        candidates = []
        if (
            codec_name in ("h264", "hevc")
            and left % 2 == 0
            and top % 2 == 0
            and width % 2 == 0
            and height % 2 == 0
            and (width, height) != (vid_w, vid_h)
        ):
            candidates.append("cuvid_crop")
        candidates.append("cuda_hwaccel")

        for cand in candidates:
            probe_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
            if cand == "cuvid_crop":
                cuvid_dec = "h264_cuvid" if codec_name == "h264" else "hevc_cuvid"
                probe_cmd += [
                    "-c:v",
                    cuvid_dec,
                    "-crop",
                    f"{top}x{vid_h - (top + height)}x{left}x{vid_w - (left + width)}",
                ]
                p_vf = "showinfo=checksum=0"
            else:
                probe_cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
                p_vf = f"hwdownload,format=nv12,crop={width}:{height}:{left}:{top}"
            probe_cmd += [
                *headers,
                "-i",
                probe_target,
                "-frames:v",
                "1",
                "-an",
                "-vf",
                p_vf,
                "-f",
                "null",
                "-",
            ]
            try:
                res = subprocess.run(
                    probe_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                    timeout=20,
                )
                if res.returncode == 0:
                    return _build(cand), cand
            except (subprocess.SubprocessError, OSError):
                continue

    return _build("cpu_mt"), "cpu_mt"
