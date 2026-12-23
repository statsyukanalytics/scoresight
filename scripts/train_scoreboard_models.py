"""Train and calibrate ScoreboardLayoutNet and ScoreboardOcrNet on RTX 4060.

Strict data-hygiene contract:
- Uses ONLY the 5 designated training games (col-tor, fla-cbj, det-stl, min-mtl, pit-ana),
  the dev splits of committed ocr_eval datasets, and procedural synthetic scorebugs.
- NEVER accesses njd-wpg, nsh-lak, wsh-ott, min-wsh (OK Video 17263721908792), or any
  *-visual.csv / *-extra.csv evaluation files.
- Preserves existing output/multiclock/*.npz and output/multiclock/multiclock.pt untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.multiclock import BOXES, GAMES  # noqa: E402
from studio.scoreboard.acceleration import RoleReader  # noqa: E402
from studio.scoreboard.dedicated_ocr import (  # noqa: E402
    CLOCK_CHAR_TO_IDX,
    CROP_H,
    CROP_W,
    PERIOD_CHAR_TO_IDX,
    DedicatedScoreboardOcr,
    OcrThresholds,
    ScoreboardOcrNet,
    encode_ctc_target,
    period_text_to_class,
    prepare_crop,
    prepare_npz_gray_pairs,
)
from studio.scoreboard.fast_layout import (  # noqa: E402
    DET_H,
    DET_STRIDE,
    DET_W,
    LAYOUT_CLASSES,
    ScoreboardLayoutNet,
    decode_layout_batch,
)
from studio.scoreboard.field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS  # noqa: E402
from studio.scoreboard.ppocr_engine import SMALL, Recognizer  # noqa: E402
from studio.scoreboard.readings import parse_reading  # noqa: E402
from studio.scoreboard.synthetic_broadcast import BroadcastSynthesizer, discover_fonts  # noqa: E402

TRAIN_GAMES = tuple(g for g, (_, _, split) in GAMES.items() if split == "train")
assert set(TRAIN_GAMES) == {"col-tor", "fla-cbj", "det-stl", "min-mtl", "pit-ana"}


def set_seed(seed: int = 20261217) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_teacher() -> RoleReader:
    os.environ["SCORESIGHT_DEVICE"] = "cuda"
    rec = Recognizer(SMALL)
    if not rec.load():
        raise RuntimeError(rec.error)
    return RoleReader(rec, gather=True)


def format_whole_clock(seconds: float) -> str:
    sec_int = int(round(seconds))
    m, s = divmod(sec_int, 60)
    return f"{m}:{s:02d}"


def period_int_to_default_text(p: int) -> str:
    return {1: "1ST", 2: "2ND", 3: "3RD", 4: "OT", 5: "2OT", 6: "3OT"}.get(int(p), "")


def build_training_cache(
    multiclock_dir: Path,
    video_dir: Path,
    pittsburgh_video: Path,
    ffmpeg: str,
    cache_dir: Path,
) -> dict:
    """Clean 5-game NPZ labels (recovering P1/tenths/OT strings) and seek-sample 1,000 BGR frames."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cleaned_npz = cache_dir / "cleaned_train_labels.npz"
    bgr_cache_npz = cache_dir / "sampled_bgr_frames.npz"
    meta_json = cache_dir / "cache_manifest.json"

    if cleaned_npz.exists() and bgr_cache_npz.exists() and meta_json.exists():
        print("Reusing existing training cache:", cache_dir, flush=True)
        return json.loads(meta_json.read_text(encoding="utf8"))

    t0 = time.perf_counter()
    reader = load_teacher()
    manifest: dict = {"games": {}}

    # 1. Clean all 5 training NPZ labels & recover exact raw strings on <60s / frac / OT / weak-period frames
    cleaned_records = {}
    for game in TRAIN_GAMES:
        npz_path = multiclock_dir / f"{game}.npz"
        with np.load(npz_path) as d:
            imgs = d["images"]  # (N, 2, 32, 96) uint8
            lbl = d["labels"].copy()  # (N, 4): s, p, cc, pc

        n = len(lbl)
        s, p, cc, pc = lbl[:, 0], lbl[:, 1], lbl[:, 2], lbl[:, 3]
        clock_texts = np.empty(n, dtype="<U12")
        period_texts = np.empty(n, dtype="<U8")
        # status: 1 = verified positive, 0 = verified negative, -1 = ambiguous (ignore in training)
        status = np.full(n, -1, dtype=np.int8)

        # High-confidence whole-second regulation clocks >= 60s already have unambiguous MM:SS / M:SS format
        direct_pos = (
            (s >= 60)
            & (s <= 1200)
            & (s % 1 == 0)
            & (p >= 1)
            & (p <= 3)
            & (cc >= 0.96)
            & (pc >= 0.90)
        )
        for idx in np.flatnonzero(direct_pos):
            clock_texts[idx] = format_whole_clock(s[idx])
            period_texts[idx] = period_int_to_default_text(int(p[idx]))
            status[idx] = 1

        # Definite blanks / commercials / missing scoreboards
        definite_neg = (s < 0) & (cc < 0.42) & (pc < 0.42)
        status[definite_neg] = 0

        # Re-read all remaining visible or weak-period frames (sub-60s, tenths, OT, or s<0 with cc>=0.85)
        recheck_mask = (~direct_pos) & ((s >= 0) | (cc >= 0.85))
        recheck_ids = np.flatnonzero(recheck_mask)
        print(
            f"[{game}] Re-verifying {len(recheck_ids)} sub-60/tenths/OT/weak-period frames with outward padding...",
            flush=True,
        )

        for start in range(0, len(recheck_ids), 64):
            chunk_ids = recheck_ids[start : start + 64]
            batch_crops = []
            for idx in chunk_ids:
                c_bgr = cv2.cvtColor(imgs[idx, 0], cv2.COLOR_GRAY2BGR)
                p_pad = cv2.copyMakeBorder(
                    imgs[idx, 1], 4, 4, 5, 5, cv2.BORDER_REPLICATE
                )
                p_bgr = cv2.cvtColor(p_pad, cv2.COLOR_GRAY2BGR)
                batch_crops.extend([c_bgr, p_bgr])
            vals = reader.recognize(
                batch_crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(chunk_ids)
            )
            for k, idx in enumerate(chunk_ids):
                c_txt, c_sc = vals[2 * k]
                p_txt, p_sc = vals[2 * k + 1]
                sec_val, per_val, ok = parse_reading(
                    c_txt, p_txt, min(c_sc or 0.0, p_sc or 0.0), 0.90
                )
                if ok and (c_sc or 0.0) >= 0.93 and (p_sc or 0.0) >= 0.90:
                    s[idx] = sec_val
                    p[idx] = per_val
                    cc[idx] = c_sc or 0.0
                    pc[idx] = p_sc or 0.0
                    clock_texts[idx] = c_txt.strip()
                    # Normalize IST/LST -> 1ST for canonical period CTC target unless clear
                    pt_clean = p_txt.strip().upper().replace(" ", "")
                    if pt_clean in ("IST", "LST"):
                        pt_clean = "1ST"
                    period_texts[idx] = pt_clean
                    status[idx] = 1

        pos_cnt = int((status == 1).sum())
        neg_cnt = int((status == 0).sum())
        ign_cnt = int((status == -1).sum())
        manifest["games"][game] = {
            "total": int(n),
            "verified_positive": pos_cnt,
            "verified_negative": neg_cnt,
            "ignored_ambiguous": ign_cnt,
            "recovered_over_old_baseline": int(pos_cnt - int(direct_pos.sum())),
        }
        print(f"[{game}] Cleaned: {manifest['games'][game]}", flush=True)
        cleaned_records[f"{game}_seconds"] = s.astype(np.float32)
        cleaned_records[f"{game}_period"] = p.astype(np.int16)
        cleaned_records[f"{game}_status"] = status
        cleaned_records[f"{game}_clock_texts"] = clock_texts
        cleaned_records[f"{game}_period_texts"] = period_texts

    np.savez_compressed(cleaned_npz, **cleaned_records)

    # 2. Seek-sample 160 spread BGR frames per training game (800 full 720p frames -> resized 640x360 for layout
    #    + full-res BGR context patches around scorebug + background frames + hard-negative team/score crops!)
    layout_frames_360 = []
    layout_boxes_1280 = []  # (N, 4, 4) for board, clock, period, penalty (-1 if absent)
    bgr_clock_ctx = []  # +-16px BGR patches around real clock
    bgr_period_ctx = []  # +-16px BGR patches around real period
    bgr_pair_meta = []  # (game_idx, clock_box_rel_x,y,w,h, period_box_rel_x,y,w,h, seconds, period, valid)
    bgr_clk_texts = []
    bgr_per_texts = []
    bg_frames_360 = []
    hard_neg_crops = []

    creationflags = 0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    for g_idx, game in enumerate(TRAIN_GAMES):
        key, layout_name, _ = GAMES[game]
        vpath = next(video_dir.glob(f"*{key}*.mp4")) if key else pittsburgh_video
        c_box, p_box = BOXES[layout_name]
        with np.load(multiclock_dir / f"{game}.npz") as d:
            pts = d["pts"]
        dur = float(pts[-1])

        # Compute approximate board bounding box for each known training layout
        board_lookup = {
            "tsn": (68, 36, 236, 68),
            "espn": (68, 36, 305, 76),
            "tnt": (84, 36, 226, 65),
            "pit": (60, 37, 238, 66),
        }
        b_box = board_lookup[layout_name]

        sample_ts = np.linspace(max(15.0, dur * 0.02), dur * 0.97, 160)
        print(
            f"[{game}] Sampling {len(sample_ts)} BGR keyframes from {vpath.name}...",
            flush=True,
        )
        for ts in sample_ts:
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{float(ts):.2f}",
                "-i",
                str(vpath),
                "-frames:v",
                "1",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            try:
                raw = subprocess.check_output(
                    cmd, creationflags=creationflags, timeout=10
                )
            except (subprocess.SubprocessError, OSError):
                continue
            if len(raw) != 1280 * 720 * 3:
                continue
            frame = np.frombuffer(raw, np.uint8).reshape(720, 1280, 3)

            cx, cy, cw, ch = c_box
            px, py, pw, ph = p_box
            c_crop = frame[cy : cy + ch, cx : cx + cw]
            p_pad = cv2.copyMakeBorder(
                frame[py : py + ph, px : px + pw], 4, 4, 5, 5, cv2.BORDER_REPLICATE
            )
            (c_txt, cc_v), (p_txt, pc_v) = reader.recognize(
                [c_crop, p_pad], [CLOCK_CHARACTERS, PERIOD_CHARACTERS]
            )
            sec_v, per_v, ok_v = parse_reading(
                c_txt, p_txt, min(cc_v or 0.0, pc_v or 0.0), 0.90
            )

            small_360 = cv2.resize(frame, (DET_W, DET_H), interpolation=cv2.INTER_AREA)

            if ok_v and (cc_v or 0.0) >= 0.93 and (pc_v or 0.0) >= 0.90:
                # Save real layout frame + boxes
                boxes_arr = np.full((4, 4), -1, dtype=np.int32)
                boxes_arr[0] = b_box
                boxes_arr[1] = c_box
                boxes_arr[2] = p_box
                layout_frames_360.append(small_360)
                layout_boxes_1280.append(boxes_arr)

                # Save +-16px real BGR context patches resized to fixed storage canvas for random crop jitter
                pad = 16
                cx1, cy1 = max(0, cx - pad), max(0, cy - pad)
                cx2, cy2 = min(1280, cx + cw + pad), min(720, cy + ch + pad)
                px1, py1 = max(0, px - pad), max(0, py - pad)
                px2, py2 = min(1280, px + pw + pad), min(720, py + ph + pad)

                c_ctx = cv2.resize(
                    frame[cy1:cy2, cx1:cx2], (128, 64), interpolation=cv2.INTER_LINEAR
                )
                p_ctx = cv2.resize(
                    frame[py1:py2, px1:px2], (96, 64), interpolation=cv2.INTER_LINEAR
                )
                # Relative nominal box inside (128, 64) and (96, 64)
                c_rel = (
                    (cx - cx1) / (cx2 - cx1),
                    (cy - cy1) / (cy2 - cy1),
                    cw / (cx2 - cx1),
                    ch / (cy2 - cy1),
                )
                p_rel = (
                    (px - px1) / (px2 - px1),
                    (py - py1) / (py2 - py1),
                    pw / (px2 - px1),
                    ph / (py2 - py1),
                )
                bgr_clock_ctx.append(c_ctx)
                bgr_period_ctx.append(p_ctx)
                bgr_pair_meta.append(
                    [g_idx, *c_rel, *p_rel, float(sec_v), float(per_v), 1.0]
                )
                pt_c = p_txt.strip().upper().replace(" ", "")
                if pt_c in ("IST", "LST"):
                    pt_c = "1ST"
                bgr_clk_texts.append(c_txt.strip())
                bgr_per_texts.append(pt_c)

                # Mine real hard-negative team/score/shot patches from the rest of the scorebug!
                bx, by, bw, bh = b_box
                if layout_name in ("tsn", "espn"):
                    # Teams/scores sit to the right of clock/period
                    tx = cx + cw + 12
                    if tx + 70 <= bx + bw:
                        hard_neg_crops.append(
                            cv2.resize(
                                frame[by + 4 : by + bh // 2, tx : tx + 68], (96, 32)
                            )
                        )
                        hard_neg_crops.append(
                            cv2.resize(
                                frame[by + bh // 2 : by + bh - 2, tx : tx + 68],
                                (96, 32),
                            )
                        )
                else:
                    # Teams/scores sit to the left of clock/period
                    if bx + 76 <= cx - 6:
                        hard_neg_crops.append(
                            cv2.resize(
                                frame[by + 4 : by + bh // 2, bx + 8 : bx + 76], (96, 32)
                            )
                        )
                        hard_neg_crops.append(
                            cv2.resize(
                                frame[by + bh // 2 : by + bh - 2, bx + 8 : bx + 76],
                                (96, 32),
                            )
                        )
            elif (cc_v or 0.0) < 0.35 and (pc_v or 0.0) < 0.35:
                # Genuine non-scoreboard frame: save for synthetic backgrounds, layout negatives, & OCR negatives!
                bg_frames_360.append(small_360)
                boxes_arr = np.full((4, 4), -1, dtype=np.int32)
                layout_frames_360.append(small_360)
                layout_boxes_1280.append(boxes_arr)
                hard_neg_crops.append(cv2.resize(c_crop, (96, 32)))
                hard_neg_crops.append(
                    cv2.resize(frame[py : py + ph, px : px + pw], (96, 32))
                )

    np.savez_compressed(
        bgr_cache_npz,
        layout_frames_360=np.stack(layout_frames_360),
        layout_boxes_1280=np.stack(layout_boxes_1280),
        bgr_clock_ctx=np.stack(bgr_clock_ctx),
        bgr_period_ctx=np.stack(bgr_period_ctx),
        bgr_pair_meta=np.array(bgr_pair_meta, dtype=np.float32),
        bgr_clk_texts=np.array(bgr_clk_texts, dtype="<U12"),
        bgr_per_texts=np.array(bgr_per_texts, dtype="<U8"),
        bg_frames_360=np.stack(bg_frames_360)
        if bg_frames_360
        else np.zeros((1, DET_H, DET_W, 3), np.uint8),
        hard_neg_crops=np.stack(hard_neg_crops)
        if hard_neg_crops
        else np.zeros((1, 32, 96, 3), np.uint8),
    )
    manifest["bgr_cache"] = {
        "layout_frames": len(layout_frames_360),
        "positive_bgr_pairs": len(bgr_clock_ctx),
        "background_frames": len(bg_frames_360),
        "hard_neg_crops": len(hard_neg_crops),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    meta_json.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Built training cache:", json.dumps(manifest["bgr_cache"]), flush=True)
    return manifest


# ---------------- Phase 2: Train ScoreboardLayoutNet ----------------


def _draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, radius: int) -> None:
    diameter = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    sigma = max(1.0, diameter / 6.0)
    g = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma)).astype(np.float32)
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    if left + right > 0 and top + bottom > 0:
        masked_hm = heatmap[cy - top : cy + bottom, cx - left : cx + right]
        masked_g = g[radius - top : radius + bottom, radius - left : radius + right]
        np.maximum(masked_hm, masked_g, out=masked_hm)


def _centernet_focal_loss(pred_logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(pred_logits).clamp(1e-4, 1.0 - 1e-4)
    pos_mask = gt.eq(1.0).float()
    neg_mask = gt.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_mask

    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


class LayoutDataset(Dataset):
    """Combines real translated/scaled 720p frames + procedural multi-topology synthetic frames."""

    def __init__(
        self,
        real_frames_360: np.ndarray,
        real_boxes_1280: np.ndarray,
        backgrounds: list[np.ndarray],
        length: int = 4800,
        seed: int = 100,
        train: bool = True,
    ):
        self.real_frames = real_frames_360
        self.real_boxes = real_boxes_1280
        self.synth = BroadcastSynthesizer(backgrounds=backgrounds, seed=seed)
        self.rng = random.Random(seed)
        self.length = length
        self.train = train

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        gh, gw = DET_H // DET_STRIDE, DET_W // DET_STRIDE  # 90 x 160
        hm = np.zeros((len(LAYOUT_CLASSES), gh, gw), dtype=np.float32)
        wh = np.zeros((2, gh, gw), dtype=np.float32)
        off = np.zeros((2, gh, gw), dtype=np.float32)
        reg_mask = np.zeros((1, gh, gw), dtype=np.float32)

        use_real = len(self.real_frames) > 0 and (index % 3 == 0)
        if use_real:
            r_idx = (
                index % len(self.real_frames)
                if not self.train
                else self.rng.randrange(len(self.real_frames))
            )
            img = self.real_frames[r_idx].copy()  # (360, 640, 3)
            boxes_1280 = self.real_boxes[r_idx].copy()  # (4, 4) in 1280x720 coords
            # Scale 1280x720 -> 640x360 (factor 0.5)
            boxes_360 = boxes_1280.astype(np.float32) * 0.5
            # Random translation augmentation on real frames so model never memorizes top-left xy!
            if self.train and boxes_1280[0, 0] >= 0 and self.rng.random() < 0.70:
                bx, by, bw, bh = boxes_360[0]
                dx = self.rng.randint(
                    int(-bx + 8), int(max(-bx + 9, DET_W - (bx + bw) - 8))
                )
                dy = self.rng.randint(
                    int(-by + 6), int(max(-by + 7, DET_H - (by + bh) - 8))
                )
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                img = cv2.warpAffine(
                    img, M, (DET_W, DET_H), borderMode=cv2.BORDER_REPLICATE
                )
                for c_id in range(4):
                    if boxes_1280[c_id, 0] >= 0:
                        boxes_360[c_id, 0] += dx
                        boxes_360[c_id, 1] += dy
            active_boxes = [
                (c_id, boxes_360[c_id]) for c_id in range(4) if boxes_1280[c_id, 0] >= 0
            ]
        else:
            sample = self.synth.generate_layout_frame(width=DET_W, height=DET_H)
            img = sample["image"]
            bmap = sample["boxes"]
            active_boxes = []
            for c_id, name in enumerate(LAYOUT_CLASSES):
                rect = bmap.get(name)
                if rect is not None:
                    active_boxes.append((c_id, np.array(rect, dtype=np.float32)))

        if self.train and self.rng.random() < 0.5:
            img = self.synth.degrade_crop(img)

        for cls_id, (x, y, w, h) in active_boxes:
            if w < 4 or h < 4:
                continue
            cx = (x + 0.5 * w) / DET_STRIDE
            cy = (y + 0.5 * h) / DET_STRIDE
            gx, gy = int(cx), int(cy)
            if not (0 <= gx < gw and 0 <= gy < gh):
                continue
            gw_box = w / DET_STRIDE
            gh_box = h / DET_STRIDE
            rad = max(1, min(6, int(round(min(gw_box, gh_box) * 0.35))))
            _draw_gaussian(hm[cls_id], gx, gy, rad)
            wh[0, gy, gx] = gw_box
            wh[1, gy, gx] = gh_box
            off[0, gy, gx] = cx - gx
            off[1, gy, gx] = cy - gy
            reg_mask[0, gy, gx] = 1.0

        img_chw = np.ascontiguousarray(img.transpose(2, 0, 1))
        return (
            torch.from_numpy(img_chw),
            torch.from_numpy(hm),
            torch.from_numpy(wh),
            torch.from_numpy(off),
            torch.from_numpy(reg_mask),
        )


def train_layout_model(cache_dir: Path, out_path: Path, epochs: int = 12) -> dict:
    print("=== Training ScoreboardLayoutNet ===", flush=True)
    t0 = time.perf_counter()
    with np.load(cache_dir / "sampled_bgr_frames.npz") as d:
        frames_360 = d["layout_frames_360"]
        boxes_1280 = d["layout_boxes_1280"]
        bgs = [b for b in d["bg_frames_360"]]

    # 90/10 real frame split
    n_real = len(frames_360)
    perm = np.random.default_rng(42).permutation(n_real)
    split = int(n_real * 0.90)
    tr_idx, va_idx = perm[:split], perm[split:]

    train_ds = LayoutDataset(
        frames_360[tr_idx], boxes_1280[tr_idx], bgs, length=4800, seed=101, train=True
    )
    val_ds = LayoutDataset(
        frames_360[va_idx], boxes_1280[va_idx], bgs, length=480, seed=999, train=False
    )

    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, num_workers=0, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScoreboardLayoutNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, hm_gt, wh_gt, off_gt, mask in train_loader:
            imgs = imgs.to(device).float() / 255.0
            hm_gt = hm_gt.to(device)
            wh_gt = wh_gt.to(device)
            off_gt = off_gt.to(device)
            mask = mask.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", enabled=device.type == "cuda", dtype=torch.float16
            ):
                hm_p, wh_p, off_p = model(imgs)
                l_hm = _centernet_focal_loss(hm_p.float(), hm_gt)
                denom = mask.sum().clamp(min=1.0) * 2.0
                l_wh = (
                    F.smooth_l1_loss(wh_p.float(), wh_gt, reduction="none") * mask
                ).sum() / denom
                l_off = (
                    F.l1_loss(off_p.float(), off_gt, reduction="none") * mask
                ).sum() / denom
                loss = l_hm + 0.15 * l_wh + 1.0 * l_off

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.detach())
        sched.step()

        model.eval()
        va_loss = 0.0
        clock_hits, clock_tot = 0, 0
        with torch.no_grad():
            for imgs, hm_gt, wh_gt, off_gt, mask in val_loader:
                imgs_f = imgs.to(device).float() / 255.0
                hm_p, wh_p, off_p = model(imgs_f)
                l_hm = _centernet_focal_loss(hm_p.float(), hm_gt.to(device))
                va_loss += float(l_hm)
                decoded = decode_layout_batch(
                    hm_p, wh_p, off_p, DET_W, DET_H, min_score=0.25
                )
                hm_np = hm_gt.numpy()
                for b_i, boxes in enumerate(decoded):
                    if hm_np[b_i, 1].max() >= 0.99:
                        clock_tot += 1
                        if any(bx.kind == "clock" for bx in boxes):
                            clock_hits += 1
        va_loss /= max(1, len(val_loader))
        recall = clock_hits / max(1, clock_tot)
        print(
            f"[Layout ep {ep:02d}/{epochs}] train_loss={tr_loss / len(train_loader):.4f} val_hm={va_loss:.4f} val_clock_recall={recall:.3f}",
            flush=True,
        )
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save({"model_state_dict": best_state, "val_hm_loss": best_val}, out_path)
    stats = {
        "epochs": epochs,
        "val_hm_loss": round(best_val, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str(out_path),
    }
    print("Saved layout detector:", json.dumps(stats), flush=True)
    return stats


# ---------------- Phase 3: Train & Calibrate ScoreboardOcrNet ----------------


def load_ocr_eval_dev_negatives_and_clocks() -> tuple[
    list[tuple[np.ndarray, str]], list[np.ndarray]
]:
    """Load ONLY the dev splits of ocr_eval datasets for extra real-world font diversity."""
    real_clocks: list[tuple[np.ndarray, str]] = []
    real_negs: list[np.ndarray] = []
    for ds_name in ("textocr_scoreboards", "commons_scoreboards"):
        ds_dir = ROOT / "ocr_eval" / "datasets" / ds_name
        man = ds_dir / "manifest.jsonl"
        if not man.exists():
            continue
        for line in man.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "dev":
                continue
            img_p = ds_dir / row["image"]
            if not img_p.exists():
                continue
            img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue
            txt = str(row.get("text", "")).strip()
            ft = row.get("field_type")
            if ft == "clock" and parse_reading(txt, "1ST", 1.0, 0.5)[2]:
                real_clocks.append((img, txt))
            elif (
                ft in ("text", "other", "score")
                and not parse_reading(txt, "1ST", 1.0, 0.5)[2]
            ):
                real_negs.append(img)
    return real_clocks, real_negs


class HybridOcrTrainingDataset(Dataset):
    """Balanced multi-source OCR dataset:
    - Real cleaned 5-game NPZ crops (with affine crop/scale/contrast/tint jitter)
    - Real BGR context-jittered 5-game pairs + mined hard negatives
    - Pre-rendered & on-the-fly multi-font synthetic pairs (whole, <1:00, tenths, superscript 1st/2nd/3rd, OT/SO, penalty & wipe negatives)
    """

    def __init__(
        self,
        npz_clk: np.ndarray,
        npz_per: np.ndarray,
        npz_c_txt: np.ndarray,
        npz_p_txt: np.ndarray,
        npz_valid: np.ndarray,
        bgr_c_ctx: np.ndarray,
        bgr_p_ctx: np.ndarray,
        bgr_meta: np.ndarray,
        bgr_c_txt: np.ndarray,
        bgr_p_txt: np.ndarray,
        hard_negs: np.ndarray,
        backgrounds: list[np.ndarray],
        font_paths: list[str],
        ocr_eval_clocks: list[tuple[np.ndarray, str]],
        ocr_eval_negs: list[np.ndarray],
        *,
        epoch_samples: int = 64000,
        seed: int = 777,
        train: bool = True,
    ):
        self.npz_clk = npz_clk
        self.npz_per = npz_per
        self.npz_c_txt = npz_c_txt
        self.npz_p_txt = npz_p_txt
        self.npz_valid = npz_valid
        self.pos_npz_ids = np.flatnonzero(npz_valid == 1)
        self.neg_npz_ids = np.flatnonzero(npz_valid == 0)

        self.bgr_c_ctx = bgr_c_ctx
        self.bgr_p_ctx = bgr_p_ctx
        self.bgr_meta = bgr_meta
        self.bgr_c_txt = bgr_c_txt
        self.bgr_p_txt = bgr_p_txt
        self.hard_negs = hard_negs
        self.ocr_eval_clocks = ocr_eval_clocks
        self.ocr_eval_negs = ocr_eval_negs

        self.synth = BroadcastSynthesizer(backgrounds=backgrounds, seed=seed)
        if font_paths:
            self.synth.font_paths = list(font_paths)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.epoch_samples = epoch_samples
        self.train = train
        self.synth_pos_pool: list[tuple[np.ndarray, np.ndarray, str, str, int]] = []
        self.synth_neg_pool: list[tuple[np.ndarray, np.ndarray]] = []
        if self.train:
            t_pool = time.perf_counter()
            for _ in range(9000):
                syn = self.synth.generate_ocr_pair(positive=True)
                p_txt = syn["period_text"]
                self.synth_pos_pool.append(
                    (
                        prepare_crop(
                            syn["clock_img"],
                            pad_ratio_y=0.08,
                            pad_ratio_x=0.06,
                            preserve_aspect=True,
                        ),
                        prepare_crop(
                            syn["period_img"],
                            pad_ratio_y=0.14,
                            pad_ratio_x=0.10,
                            preserve_aspect=True,
                        ),
                        syn["clock_text"],
                        p_txt,
                        period_text_to_class(p_txt),
                    )
                )
            for _ in range(3000):
                syn = self.synth.generate_ocr_pair(positive=False)
                self.synth_neg_pool.append(
                    (
                        prepare_crop(
                            syn["clock_img"],
                            pad_ratio_y=0.08,
                            pad_ratio_x=0.06,
                            preserve_aspect=True,
                        ),
                        prepare_crop(
                            syn["period_img"],
                            pad_ratio_y=0.14,
                            pad_ratio_x=0.10,
                            preserve_aspect=True,
                        ),
                    )
                )
            print(
                f"Pre-rendered {len(self.synth_pos_pool)} pos + {len(self.synth_neg_pool)} neg synthetic pairs in {time.perf_counter() - t_pool:.1f}s",
                flush=True,
            )

    def __len__(self) -> int:
        return self.epoch_samples

    def _jitter_chw_gray_to_bgr(
        self, gray_hw: np.ndarray, is_period: bool
    ) -> np.ndarray:
        """Turn a (32, 96) uint8 grayscale crop into a color-tinted, spatially-jittered (3, 32, 96) CHW crop."""
        img = gray_hw
        if is_period:
            img = cv2.copyMakeBorder(img, 3, 3, 4, 4, cv2.BORDER_REPLICATE)
            img = cv2.resize(img, (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR)

        if self.train:
            # Random spatial shift / zoom / aspect squeeze-stretch so slot widths generalize across layouts!
            sx = self.rng.uniform(0.80, 1.15)
            sy = self.rng.uniform(0.86, 1.12)
            tx = self.rng.uniform(-6.5, 6.5)
            ty = self.rng.uniform(-2.8, 2.8)
            cx, cy = CROP_W * 0.5, CROP_H * 0.5
            M = np.float32(
                [
                    [sx, 0.0, cx * (1.0 - sx) + tx],
                    [0.0, sy, cy * (1.0 - sy) + ty],
                ]
            )
            img = cv2.warpAffine(
                img, M, (CROP_W, CROP_H), borderMode=cv2.BORDER_REPLICATE
            )

        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if self.train:
            r = self.rng.random()
            if r < 0.25:
                # Invert polarity occasionally (simulates dark text on white scorebug pill!)
                bgr = 255 - bgr
            if self.rng.random() < 0.55:
                # Apply random broadcaster color tint (navy, slate, burgundy, green, warm)
                gains = np.array(
                    [
                        self.rng.uniform(0.70, 1.25),
                        self.rng.uniform(0.75, 1.20),
                        self.rng.uniform(0.70, 1.25),
                    ],
                    dtype=np.float32,
                )
                biases = np.array(
                    [
                        self.rng.uniform(-18, 28),
                        self.rng.uniform(-18, 20),
                        self.rng.uniform(-18, 25),
                    ],
                    dtype=np.float32,
                )
                bgr = np.clip(bgr.astype(np.float32) * gains + biases, 0, 255).astype(
                    np.uint8
                )
            if self.rng.random() < 0.25:
                bgr = cv2.GaussianBlur(bgr, (3, 3), self.rng.uniform(0.4, 1.0))
        return np.ascontiguousarray(bgr.transpose(2, 0, 1))

    def __getitem__(self, index: int):
        if not self.train:
            # Deterministic evaluation item over NPZ slice
            idx = index % len(self.npz_valid)
            v = int(self.npz_valid[idx])
            c_chw = self._jitter_chw_gray_to_bgr(self.npz_clk[idx], is_period=False)
            p_chw = self._jitter_chw_gray_to_bgr(self.npz_per[idx], is_period=True)
            c_txt = str(self.npz_c_txt[idx]) if v == 1 else ""
            p_txt = str(self.npz_p_txt[idx]) if v == 1 else ""
            p_cls = period_text_to_class(p_txt) if v == 1 else 0
            return c_chw, p_chw, c_txt, p_txt, p_cls, v, v  # last is clock_valid

        mode = self.rng.random()
        # 1) 34%: Real verified positive from 5-game NPZ (with spatial/aspect/color jitter)
        if mode < 0.34 and len(self.pos_npz_ids) > 0:
            idx = int(self.pos_npz_ids[self.rng.randrange(len(self.pos_npz_ids))])
            c_chw = self._jitter_chw_gray_to_bgr(self.npz_clk[idx], is_period=False)
            p_chw = self._jitter_chw_gray_to_bgr(self.npz_per[idx], is_period=True)
            c_txt = str(self.npz_c_txt[idx])
            p_txt = str(self.npz_p_txt[idx])
            return c_chw, p_chw, c_txt, p_txt, period_text_to_class(p_txt), 1, 1

        # 2) 14%: Real verified negative from 5-game NPZ + mined BGR hard negatives
        if mode < 0.48 and len(self.neg_npz_ids) > 0:
            if len(self.hard_negs) > 4 and self.rng.random() < 0.45:
                c_neg = self.hard_negs[self.rng.randrange(len(self.hard_negs))]
                p_neg = self.hard_negs[self.rng.randrange(len(self.hard_negs))]
                preserve = self.rng.random() < 0.65
                c_chw = prepare_crop(
                    c_neg, pad_ratio_y=0.06, pad_ratio_x=0.05, preserve_aspect=preserve
                )
                p_chw = prepare_crop(
                    p_neg, pad_ratio_y=0.10, pad_ratio_x=0.08, preserve_aspect=preserve
                )
            else:
                idx = int(self.neg_npz_ids[self.rng.randrange(len(self.neg_npz_ids))])
                c_chw = self._jitter_chw_gray_to_bgr(self.npz_clk[idx], is_period=False)
                p_chw = self._jitter_chw_gray_to_bgr(self.npz_per[idx], is_period=True)
            return c_chw, p_chw, "", "", 0, 0, 0

        # 3) 14%: Real BGR context-jittered positive pair (or ocr_eval real clock + synthetic period!)
        if mode < 0.62 and len(self.bgr_c_ctx) > 0:
            if self.ocr_eval_clocks and self.rng.random() < 0.22:
                c_raw, c_txt = self.rng.choice(self.ocr_eval_clocks)
                syn = self.synth.generate_ocr_pair(positive=True)
                p_raw, p_txt = syn["period_img"], syn["period_text"]
            else:
                idx = self.rng.randrange(len(self.bgr_c_ctx))
                c_canvas = self.bgr_c_ctx[idx]  # (64, 128, 3)
                p_canvas = self.bgr_p_ctx[idx]  # (64, 96, 3)
                _, crx, cry, crw, crh, prx, pry, prw, prh, _, _, _ = self.bgr_meta[idx]
                # Random detector bounding-box jitter around true box!
                hc, wc = c_canvas.shape[:2]
                hp, wp = p_canvas.shape[:2]
                cx1 = max(0, int(round((crx + self.rng.uniform(-0.08, 0.05)) * wc)))
                cy1 = max(0, int(round((cry + self.rng.uniform(-0.08, 0.05)) * hc)))
                cx2 = min(
                    wc,
                    max(
                        cx1 + 16,
                        int(round((crx + crw + self.rng.uniform(-0.04, 0.10)) * wc)),
                    ),
                )
                cy2 = min(
                    hc,
                    max(
                        cy1 + 12,
                        int(round((cry + crh + self.rng.uniform(-0.04, 0.10)) * hc)),
                    ),
                )

                px1 = max(0, int(round((prx + self.rng.uniform(-0.10, 0.05)) * wp)))
                py1 = max(0, int(round((pry + self.rng.uniform(-0.10, 0.05)) * hp)))
                px2 = min(
                    wp,
                    max(
                        px1 + 14,
                        int(round((prx + prw + self.rng.uniform(-0.04, 0.10)) * wp)),
                    ),
                )
                py2 = min(
                    hp,
                    max(
                        py1 + 12,
                        int(round((pry + prh + self.rng.uniform(-0.04, 0.10)) * hp)),
                    ),
                )

                c_raw = self.synth.degrade_crop(c_canvas[cy1:cy2, cx1:cx2])
                p_raw = self.synth.degrade_crop(p_canvas[py1:py2, px1:px2])
                c_txt = str(self.bgr_c_txt[idx])
                p_txt = str(self.bgr_p_txt[idx])

            preserve = self.rng.random() < 0.70
            c_chw = prepare_crop(
                c_raw, pad_ratio_y=0.08, pad_ratio_x=0.06, preserve_aspect=preserve
            )
            p_chw = prepare_crop(
                p_raw, pad_ratio_y=0.14, pad_ratio_x=0.10, preserve_aspect=preserve
            )
            return c_chw, p_chw, c_txt, p_txt, period_text_to_class(p_txt), 1, 1

        # 4) 26%: Synthetic multi-broadcaster positive (superscripts 1st/2nd/3rd, tenths, <1:00, OT/2OT/SO, 14+ fonts!)
        if mode < 0.88:
            c_chw, p_chw, c_txt, p_txt, p_cls = self.synth_pos_pool[
                self.rng.randrange(len(self.synth_pos_pool))
            ]
            if self.rng.random() < 0.35:
                # Lightweight contrast/brightness jitter in CHW uint8
                gain = self.rng.uniform(0.82, 1.18)
                bias = self.rng.uniform(-14.0, 14.0)
                c_chw = np.clip(c_chw.astype(np.float32) * gain + bias, 0, 255).astype(
                    np.uint8
                )
                p_chw = np.clip(p_chw.astype(np.float32) * gain + bias, 0, 255).astype(
                    np.uint8
                )
            return c_chw, p_chw, c_txt, p_txt, p_cls, 1, 1

        # 5) 12%: Synthetic & ocr_eval hard negatives (penalty clock + PP, partial wipes, END 1ST, SOG, ads)
        if self.ocr_eval_negs and self.rng.random() < 0.20:
            c_raw = self.rng.choice(self.ocr_eval_negs)
            p_raw = self.rng.choice(self.ocr_eval_negs)
            c_chw = prepare_crop(
                c_raw, pad_ratio_y=0.08, pad_ratio_x=0.06, preserve_aspect=True
            )
            p_chw = prepare_crop(
                p_raw, pad_ratio_y=0.14, pad_ratio_x=0.10, preserve_aspect=True
            )
        else:
            c_chw, p_chw = self.synth_neg_pool[
                self.rng.randrange(len(self.synth_neg_pool))
            ]
        # Note: clock_valid=-1 if it was a penalty-clock negative so clock_ctc isn't taught blank on real digits,
        # while joint_valid=0 and period_cls=0 strictly reject the pair!
        return c_chw, p_chw, "", "", 0, 0, -1


def ocr_collate_fn(batch):
    c_imgs, p_imgs, c_txts, p_txts, p_clss, j_vals, c_vals = zip(*batch)
    c_tensor = torch.from_numpy(np.stack(c_imgs))
    p_tensor = torch.from_numpy(np.stack(p_imgs))

    c_targets, c_lengths, c_ctc_mask = [], [], []
    p_targets, p_lengths = [], []

    for ct, pt, jv, cv_flag in zip(c_txts, p_txts, j_vals, c_vals):
        if cv_flag == -1:
            # Mask out clock_ctc / clock_valid on penalty-digit negatives; joint & period heads still reject!
            c_ctc_mask.append(False)
        else:
            c_ctc_mask.append(True)
            enc_c = encode_ctc_target(ct, CLOCK_CHAR_TO_IDX) if jv == 1 else []
            c_targets.extend(enc_c)
            c_lengths.append(len(enc_c))

        enc_p = encode_ctc_target(pt, PERIOD_CHAR_TO_IDX) if jv == 1 else []
        p_targets.extend(enc_p)
        p_lengths.append(len(enc_p))

    return (
        c_tensor,
        p_tensor,
        torch.tensor(c_targets, dtype=torch.long),
        torch.tensor(c_lengths, dtype=torch.long),
        torch.tensor(c_ctc_mask, dtype=torch.bool),
        torch.tensor(p_targets, dtype=torch.long),
        torch.tensor(p_lengths, dtype=torch.long),
        torch.tensor(p_clss, dtype=torch.long),
        torch.tensor(j_vals, dtype=torch.float32),
        torch.tensor(c_vals, dtype=torch.float32),
    )


def calibrate_temperatures_and_evaluate(
    model: ScoreboardOcrNet,
    val_clk: np.ndarray,
    val_per: np.ndarray,
    val_sec: np.ndarray,
    val_p: np.ndarray,
    val_status: np.ndarray,
    unseen_font_synth: list[dict],
    device: torch.device,
) -> dict:
    """Calibrate logits on held-out temporal blocks + held-out unseen synthetic fonts (zero test game access!)."""
    model.eval()
    # Build combined calibration set: real temporal-block val + unseen-font synthetic val
    r_clk, r_per = prepare_npz_gray_pairs(
        np.stack([val_clk, val_per], axis=1), pad_period=True
    )
    s_clk = np.stack(
        [
            prepare_crop(
                x["clock_img"], pad_ratio_y=0.08, pad_ratio_x=0.06, preserve_aspect=True
            )
            for x in unseen_font_synth
        ]
    )
    s_per = np.stack(
        [
            prepare_crop(
                x["period_img"],
                pad_ratio_y=0.14,
                pad_ratio_x=0.10,
                preserve_aspect=True,
            )
            for x in unseen_font_synth
        ]
    )
    s_valid = np.array([x["valid"] for x in unseen_font_synth], dtype=np.int8)
    np.array(
        [
            period_text_to_class(x["period_text"]) if x["valid"] else 0
            for x in unseen_font_synth
        ],
        dtype=np.int64,
    )

    all_clk = np.concatenate([r_clk, s_clk], axis=0)
    all_per = np.concatenate([r_per, s_per], axis=0)
    all_valid = np.concatenate(
        [(val_status == 1).astype(np.float32), s_valid.astype(np.float32)], axis=0
    )

    # Collect unscaled logits (with temp=1.0)
    model.temp_clock_ctc.fill_(1.0)
    model.temp_period_ctc.fill_(1.0)
    model.temp_period_cls.fill_(1.0)
    model.temp_valid.fill_(1.0)

    j_logits_list, p_cls_logits_list = [], []
    with torch.no_grad():
        for i in range(0, len(all_clk), 256):
            ct = torch.from_numpy(all_clk[i : i + 256]).to(device).float() / 255.0
            pt = torch.from_numpy(all_per[i : i + 256]).to(device).float() / 255.0
            _, _, p_cls, _, j_val = model(ct, pt)
            j_logits_list.append(j_val.float().cpu())
            p_cls_logits_list.append(p_cls.float().cpu())

    j_logits = torch.cat(j_logits_list, dim=0)
    targets_v = torch.from_numpy(all_valid)

    # Optimize temperature T_valid via NLL minimization (bounded [0.7, 2.5] to prevent overconfidence)
    best_t_val = 1.0
    best_nll = float("inf")
    for t_cand in np.linspace(0.75, 2.50, 71):
        nll = float(
            F.binary_cross_entropy_with_logits(j_logits / float(t_cand), targets_v)
        )
        if nll < best_nll:
            best_nll = nll
            best_t_val = float(t_cand)

    # Slightly conservative CTC/cls temperatures (>= 1.05) prevent overconfident OOD spikes
    t_cls = max(1.05, best_t_val * 0.95)
    t_ctc = max(1.05, best_t_val * 0.90)
    model.temp_valid.fill_(best_t_val)
    model.temp_period_cls.fill_(t_cls)
    model.temp_clock_ctc.fill_(t_ctc)
    model.temp_period_ctc.fill_(t_ctc)

    return {
        "temp_valid": round(best_t_val, 4),
        "temp_period_cls": round(t_cls, 4),
        "temp_ctc": round(t_ctc, 4),
        "calibrated_val_bce": round(best_nll, 5),
    }


def train_ocr_model(
    multiclock_dir: Path,
    cache_dir: Path,
    out_path: Path,
    epochs: int = 18,
    epoch_samples: int = 56000,
) -> dict:
    print("=== Training ScoreboardOcrNet ===", flush=True)
    t0 = time.perf_counter()

    cleaned = np.load(cache_dir / "cleaned_train_labels.npz")
    bgr_cache = np.load(cache_dir / "sampled_bgr_frames.npz")

    # Assemble 90% train / 10% contiguous temporal-block validation across the 5 training games
    tr_clk, tr_per, tr_ct, tr_pt, tr_st = [], [], [], [], []
    va_clk, va_per, va_sec, va_p, va_st = [], [], [], [], []

    for game in TRAIN_GAMES:
        with np.load(multiclock_dir / f"{game}.npz") as d:
            imgs = d["images"]  # (N, 2, 32, 96)
        st = cleaned[f"{game}_status"]
        ct = cleaned[f"{game}_clock_texts"]
        pt = cleaned[f"{game}_period_texts"]
        sec = cleaned[f"{game}_seconds"]
        per = cleaned[f"{game}_period"]

        # Hold out a contiguous middle-late 10% block (e.g. [62%..72%]) per game so adjacent frames don't leak!
        n = len(st)
        v0, v1 = int(n * 0.62), int(n * 0.72)
        val_mask = np.zeros(n, dtype=bool)
        val_mask[v0:v1] = True

        tr_keep = (~val_mask) & (st >= 0)
        va_keep = val_mask & (st >= 0)

        tr_clk.append(imgs[tr_keep, 0])
        tr_per.append(imgs[tr_keep, 1])
        tr_ct.append(ct[tr_keep])
        tr_pt.append(pt[tr_keep])
        tr_st.append(st[tr_keep])

        va_clk.append(imgs[va_keep, 0])
        va_per.append(imgs[va_keep, 1])
        va_sec.append(sec[va_keep])
        va_p.append(per[va_keep])
        va_st.append(st[va_keep])

    npz_clk = np.concatenate(tr_clk)
    npz_per = np.concatenate(tr_per)
    npz_ct = np.concatenate(tr_ct)
    npz_pt = np.concatenate(tr_pt)
    npz_st = np.concatenate(tr_st)

    val_clk = np.concatenate(va_clk)
    val_per = np.concatenate(va_per)
    val_sec = np.concatenate(va_sec)
    val_p = np.concatenate(va_p)
    val_st = np.concatenate(va_st)

    print(
        f"Real cleaned NPZ split: train={len(npz_st)} (pos={(npz_st == 1).sum()}, neg={(npz_st == 0).sum()}), "
        f"val={len(val_st)} (pos={(val_st == 1).sum()}, neg={(val_st == 0).sum()})",
        flush=True,
    )

    all_fonts = discover_fonts()
    # Hold out 3 fonts strictly for unseen-typography validation & temperature calibration!
    if len(all_fonts) >= 8:
        val_fonts = all_fonts[-3:]
        train_fonts = all_fonts[:-3]
    else:
        val_fonts = all_fonts
        train_fonts = all_fonts

    bgs = [b for b in bgr_cache["bg_frames_360"]]
    ocr_eval_clocks, ocr_eval_negs = load_ocr_eval_dev_negatives_and_clocks()
    print(
        f"Loaded ocr_eval dev crops: clocks={len(ocr_eval_clocks)}, negs={len(ocr_eval_negs)}; "
        f"train_fonts={len(train_fonts)}, heldout_val_fonts={len(val_fonts)}",
        flush=True,
    )

    train_ds = HybridOcrTrainingDataset(
        npz_clk,
        npz_per,
        npz_ct,
        npz_pt,
        npz_st,
        bgr_cache["bgr_clock_ctx"],
        bgr_cache["bgr_period_ctx"],
        bgr_cache["bgr_pair_meta"],
        bgr_cache["bgr_clk_texts"],
        bgr_cache["bgr_per_texts"],
        bgr_cache["hard_neg_crops"],
        backgrounds=bgs,
        font_paths=train_fonts,
        ocr_eval_clocks=ocr_eval_clocks,
        ocr_eval_negs=ocr_eval_negs,
        epoch_samples=epoch_samples,
        seed=2026,
        train=True,
    )

    # Pre-generate 1,200 unseen-font synthetic validation pairs (800 pos incl. superscripts & tenths + 400 hard neg)
    val_synth_gen = BroadcastSynthesizer(backgrounds=bgs, seed=8888)
    val_synth_gen.font_paths = list(val_fonts)
    unseen_font_val = [
        val_synth_gen.generate_ocr_pair(positive=True) for _ in range(800)
    ] + [val_synth_gen.generate_ocr_pair(positive=False) for _ in range(400)]

    train_loader = DataLoader(
        train_ds,
        batch_size=128,
        shuffle=True,
        num_workers=0,
        collate_fn=ocr_collate_fn,
        drop_last=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScoreboardOcrNet().to(device)
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=2.5e-3,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.12,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for (
            c_img,
            p_img,
            c_targ,
            c_len,
            c_mask,
            p_targ,
            p_len,
            p_cls_gt,
            j_val_gt,
            c_val_gt,
        ) in train_loader:
            c_img = c_img.to(device, non_blocking=True).float() / 255.0
            p_img = p_img.to(device, non_blocking=True).float() / 255.0
            c_targ = c_targ.to(device)
            c_len = c_len.to(device)
            c_mask = c_mask.to(device)
            p_targ = p_targ.to(device)
            p_len = p_len.to(device)
            p_cls_gt = p_cls_gt.to(device)
            j_val_gt = j_val_gt.to(device)
            c_val_gt = c_val_gt.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", enabled=device.type == "cuda", dtype=torch.float16
            ):
                c_ctc, p_ctc, p_cls, c_val, j_val = model(c_img, p_img)

            # Compute CTC in FP32 for numerical stability
            n_c = int(c_mask.sum().item())
            if n_c > 0:
                c_logp = F.log_softmax(c_ctc[c_mask].float(), dim=-1).permute(
                    1, 0, 2
                )  # (T, N, V)
                c_in_len = torch.full(
                    (n_c,), c_logp.shape[0], dtype=torch.long, device=device
                )
                l_c_ctc = ctc_loss_fn(c_logp, c_targ, c_in_len, c_len)
                l_c_val = F.binary_cross_entropy_with_logits(
                    c_val[c_mask].float(), c_val_gt[c_mask]
                )
            else:
                l_c_ctc = torch.zeros((), device=device)
                l_c_val = torch.zeros((), device=device)

            bsz = p_ctc.shape[0]
            p_logp = F.log_softmax(p_ctc.float(), dim=-1).permute(1, 0, 2)
            p_in_len = torch.full(
                (bsz,), p_logp.shape[0], dtype=torch.long, device=device
            )
            l_p_ctc = ctc_loss_fn(p_logp, p_targ, p_in_len, p_len)

            l_p_cls = F.cross_entropy(p_cls.float(), p_cls_gt, label_smoothing=0.02)
            l_j_val = F.binary_cross_entropy_with_logits(j_val.float(), j_val_gt)

            loss = (
                1.0 * l_c_ctc
                + 0.8 * l_p_ctc
                + 0.6 * l_p_cls
                + 0.5 * l_c_val
                + 1.0 * l_j_val
            )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running_loss += float(loss.detach())

        # Validation check on both real temporal blocks AND unseen-font synthetic scorebugs
        model.eval()
        tmp_ckpt = cache_dir / "_ep_eval.pt"
        torch.save({"model_state_dict": model.state_dict()}, tmp_ckpt)
        engine = DedicatedScoreboardOcr(
            tmp_ckpt,
            device=str(device),
            thresholds=OcrThresholds(accept_conf=0.90, valid_prob=0.88),
        )

        val_pairs = np.stack([val_clk, val_per], axis=1)
        preds_real = engine.predict_npz_pairs(val_pairs)
        real_pos_tot = int((val_st == 1).sum())
        real_neg_tot = int((val_st == 0).sum())
        real_exact, real_conf_err, real_fp = 0, 0, 0
        for pr, gt_s, gt_p, gt_v in zip(preds_real, val_sec, val_p, val_st):
            if gt_v == 1:
                if (
                    pr.accepted
                    and abs(pr.seconds - float(gt_s)) < 0.05
                    and pr.period == int(gt_p)
                ):
                    real_exact += 1
                elif pr.accepted:
                    real_conf_err += 1
            elif gt_v == 0 and pr.accepted:
                real_fp += 1

        syn_crops = []
        for item in unseen_font_val:
            syn_crops.extend([item["clock_img"], item["period_img"]])
        preds_syn = engine.predict_bgr_pairs(syn_crops, preserve_aspect=True)
        syn_exact, syn_err, syn_fp = 0, 0, 0
        for pr, item in zip(preds_syn, unseen_font_val):
            if item["valid"] == 1:
                if (
                    pr.accepted
                    and abs(pr.seconds - item["seconds"]) < 0.05
                    and pr.period == item["period"]
                ):
                    syn_exact += 1
                elif pr.accepted:
                    syn_err += 1
            else:
                if pr.accepted:
                    syn_fp += 1

        real_rec = real_exact / max(1, real_pos_tot)
        syn_rec = syn_exact / 800.0
        # Penalize false positives & wrong-digit conflicts heavily so best checkpoint maximizes safe precision!
        val_metric = (
            0.55 * real_rec
            + 0.45 * syn_rec
            - 0.01 * (real_conf_err + real_fp + syn_err + syn_fp)
        )
        print(
            f"[OCR ep {ep:02d}/{epochs}] loss={running_loss / len(train_loader):.4f} | "
            f"real_val={real_exact}/{real_pos_tot} ({real_rec * 100:.2f}%, err={real_conf_err}, fp={real_fp}/{real_neg_tot}) | "
            f"unseen_font_val={syn_exact}/800 ({syn_rec * 100:.2f}%, err={syn_err}, fp={syn_fp}/400)",
            flush=True,
        )
        if val_metric > best_score:
            best_score = val_metric
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    cal_info = calibrate_temperatures_and_evaluate(
        model, val_clk, val_per, val_sec, val_p, val_st, unseen_font_val, device
    )

    thresholds = OcrThresholds(
        accept_conf=0.90,
        valid_prob=0.88,
        blank_valid_max=0.04,
        blank_cls_min=0.95,
    )
    payload = {
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "thresholds": thresholds.__dict__,
        "calibration": cal_info,
        "train_games": list(TRAIN_GAMES),
    }
    torch.save(payload, out_path)
    tmp_eval = cache_dir / "_ep_eval.pt"
    if tmp_eval.exists():
        tmp_eval.unlink()

    stats = {
        "epochs": epochs,
        "epoch_samples": epoch_samples,
        "calibration": cal_info,
        "thresholds": thresholds.__dict__,
        "size_bytes": out_path.stat().st_size,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str(out_path),
    }
    print("Saved calibrated OCR model:", json.dumps(stats), flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument(
        "--pittsburgh",
        type=Path,
        default=Path("output/pit-ana-20261116-recovery/source.mp4"),
    )
    ap.add_argument("--ffmpeg", default="C:/ffmpeg/ffmpeg.exe")
    ap.add_argument("--output", type=Path, default=Path("output/multiclock"))
    ap.add_argument("--layout-epochs", type=int, default=12)
    ap.add_argument("--ocr-epochs", type=int, default=18)
    ap.add_argument("--ocr-epoch-samples", type=int, default=56000)
    ap.add_argument("--skip-layout", action="store_true")
    ap.add_argument("--skip-ocr", action="store_true")
    args = ap.parse_args()

    set_seed(20261217)
    cache_dir = args.output / "train_cache"
    cache_info = build_training_cache(
        args.output, args.directory, args.pittsburgh, args.ffmpeg, cache_dir
    )

    summary = {"cache": cache_info}
    if not args.skip_layout:
        summary["layout_model"] = train_layout_model(
            cache_dir, args.output / "scoreboard_layout.pt", epochs=args.layout_epochs
        )
    if not args.skip_ocr:
        summary["ocr_model"] = train_ocr_model(
            args.output,
            cache_dir,
            args.output / "scoreboard_ocr.pt",
            epochs=args.ocr_epochs,
            epoch_samples=args.ocr_epoch_samples,
        )
    (args.output / "dedicated_training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
