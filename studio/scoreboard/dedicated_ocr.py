"""Dedicated dual-branch hockey scoreboard OCR runtime (pure ONNX Runtime for T4/CPU workers).

Runs natively on `onnxruntime-gpu` / `onnxruntime` + `numpy` + `cv2` with zero PyTorch
dependency in production Docker images, while retaining lazy `.pt` support for local training.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS
from .readings import parse_reading
from .runtime import create_t4_session

CLOCK_VOCAB = ("", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ".")
PERIOD_VOCAB = ("", "1", "2", "3", "4", "5", "S", "T", "N", "D", "R", "O", "I", "L")
PERIOD_CLASSES = ("NONE", "1ST", "2ND", "3RD", "OT", "2OT", "3OT", "SO")

CLOCK_CHAR_TO_IDX = {c: i for i, c in enumerate(CLOCK_VOCAB) if c}
PERIOD_CHAR_TO_IDX = {c: i for i, c in enumerate(PERIOD_VOCAB) if c}

CROP_H = 32
CROP_W = 96

DEDICATED_MODELS_DIR = Path(__file__).resolve().parent / "models" / "dedicated"
DEFAULT_OCR_MODEL = DEDICATED_MODELS_DIR / "scoreboard_ocr.onnx"
MANIFEST_PATH = DEDICATED_MODELS_DIR / "manifest.json"

# Fixed GPU batch buckets prevent cuDNN autotune stalls across varying blank-filtered batch sizes on T4
_GPU_BATCH_BUCKETS = (1, 8, 16, 32, 64, 128, 256)


def __getattr__(name: str):
    if name == "ScoreboardOcrNet":
        from .models_torch import ScoreboardOcrNet

        return ScoreboardOcrNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def default_ocr_model_path() -> Path:
    override = os.environ.get("SCORESIGHT_OCR_MODEL", "").strip()
    return Path(override) if override else DEFAULT_OCR_MODEL


def verify_bundled_sha256(path: Path, key: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.parent == DEDICATED_MODELS_DIR and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf8"))
        expected = manifest.get(key, {}).get("sha256")
        if expected and expected != digest:
            raise RuntimeError(
                f"{path.name} SHA-256 mismatch: expected {expected}, got {digest}"
            )
    return digest


def _softmax_np(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def encode_ctc_target(text: str, mapping: dict[str, int]) -> list[int]:
    return [mapping[c] for c in text.strip().upper() if c in mapping]


def period_text_to_class(period_text: str) -> int:
    t = period_text.strip().upper().replace(" ", "")
    if t in ("1ST", "IST", "LST"):
        return 1
    if t == "2ND":
        return 2
    if t == "3RD":
        return 3
    if t in ("OT", "1OT"):
        return 4
    if t == "2OT":
        return 5
    if t in ("3OT", "4OT", "5OT"):
        return 6
    if t == "SO":
        return 7
    return 0


def class_to_period_text(cls_id: int) -> str:
    if 1 <= cls_id < len(PERIOD_CLASSES):
        return PERIOD_CLASSES[cls_id]
    return ""


def prepare_crop(
    crop: np.ndarray,
    *,
    pad_ratio_y: float = 0.10,
    pad_ratio_x: float = 0.08,
    preserve_aspect: bool = True,
) -> np.ndarray:
    """Convert a BGR or grayscale crop into a (3, 32, 96) uint8 CHW array with replicate border margin."""
    if crop is None or crop.size == 0:
        return np.zeros((3, CROP_H, CROP_W), dtype=np.uint8)
    if crop.ndim == 2:
        bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    elif crop.shape[2] == 1:
        bgr = cv2.cvtColor(crop[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif crop.shape[2] == 4:
        bgr = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
    else:
        bgr = crop

    h, w = bgr.shape[:2]
    py = max(1, int(round(h * pad_ratio_y))) if pad_ratio_y > 0 else 0
    px = max(1, int(round(w * pad_ratio_x))) if pad_ratio_x > 0 else 0
    if py > 0 or px > 0:
        bgr = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_REPLICATE)
        h, w = bgr.shape[:2]

    if not preserve_aspect:
        resized = cv2.resize(bgr, (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(resized.transpose(2, 0, 1))

    scale = CROP_H / max(1, h)
    new_w = max(8, min(CROP_W, int(round(w * scale))))
    resized = cv2.resize(bgr, (new_w, CROP_H), interpolation=cv2.INTER_LINEAR)
    if new_w < CROP_W:
        left_pad = (CROP_W - new_w) // 2
        right_pad = CROP_W - new_w - left_pad
        resized = cv2.copyMakeBorder(
            resized, 0, 0, left_pad, right_pad, cv2.BORDER_REPLICATE
        )
    return np.ascontiguousarray(resized.transpose(2, 0, 1))


def prepare_npz_gray_pairs(
    images: np.ndarray, pad_period: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Convert stored (N, 2, 32, 96) uint8 grayscale pairs into (N, 3, 32, 96) CHW arrays."""
    clk = images[:, 0]
    per = images[:, 1]
    if pad_period:
        padded_per = np.empty_like(per)
        for i in range(len(per)):
            p_img = cv2.copyMakeBorder(per[i], 3, 3, 4, 4, cv2.BORDER_REPLICATE)
            padded_per[i] = cv2.resize(
                p_img, (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR
            )
        per = padded_per
    clk_3 = np.repeat(clk[:, None, :, :], 3, axis=1)
    per_3 = np.repeat(per[:, None, :, :], 3, axis=1)
    return clk_3, per_3


def decode_ctc_batch(
    probs: np.ndarray, vocab: tuple[str, ...]
) -> list[tuple[str, float, float]]:
    """Vectorized greedy CTC decode on (B, T, V) probabilities.

    Returns list of (decoded_text, mean_kept_char_prob, mean_step_max_prob).
    """
    best_ids = probs.argmax(axis=2)
    best_probs = probs.max(axis=2)
    mean_step_conf = best_probs.mean(axis=1)
    out: list[tuple[str, float, float]] = []
    for b in range(probs.shape[0]):
        seq_ids = best_ids[b]
        seq_p = best_probs[b]
        chars: list[str] = []
        char_probs: list[float] = []
        prev = -1
        for t_idx in range(seq_ids.shape[0]):
            cid = int(seq_ids[t_idx])
            if cid != 0 and cid != prev:
                chars.append(vocab[cid])
                char_probs.append(float(seq_p[t_idx]))
            prev = cid
        if not chars:
            out.append(("", 0.0, float(mean_step_conf[b])))
        else:
            out.append(
                ("".join(chars), float(np.mean(char_probs)), float(mean_step_conf[b]))
            )
    return out


@dataclass
class OcrThresholds:
    accept_conf: float = 0.82
    valid_prob: float = 0.88
    blank_valid_max: float = 0.05
    blank_cls_min: float = 0.93


@dataclass
class PairPrediction:
    clock_text: str
    period_text: str
    seconds: float
    period: int
    confidence: float
    valid_prob: float
    accepted: bool
    confident_blank: bool


def apply_temporal_consistency(
    readings: np.ndarray,
    confidences: np.ndarray,
    pts: np.ndarray,
    *,
    strict_conf: float = 0.992,
) -> tuple[np.ndarray, np.ndarray]:
    """Flag isolated 1-frame implausible jumps without EVER inventing or modifying readings."""
    n = len(readings)
    cleaned = readings.copy()
    flagged = np.zeros(n, dtype=bool)
    if n < 3:
        return cleaned, flagged

    for i in range(1, n - 1):
        s_prev, p_prev = cleaned[i - 1]
        s_curr, p_curr = cleaned[i]
        s_next, p_next = cleaned[i + 1]
        if s_curr < 0 or confidences[i] >= strict_conf:
            continue
        dt_span = float(pts[i + 1] - pts[i - 1])
        if dt_span <= 0 or dt_span > 2.5:
            continue
        if s_prev >= 0 and s_next >= 0 and p_prev == p_next:
            neighbor_drop = s_prev - s_next
            if -0.1 <= neighbor_drop <= dt_span + 1.2:
                bad_period = p_curr != p_prev
                bad_clock = (s_curr > s_prev + 0.5) or (s_curr < s_next - 0.5)
                if bad_period or bad_clock:
                    flagged[i] = True
                    cleaned[i] = (-1.0, -1.0)
        elif (
            s_prev < 0
            and s_next < 0
            and confidences[i - 1] >= strict_conf
            and confidences[i + 1] >= strict_conf
        ):
            if confidences[i] < 0.96:
                flagged[i] = True
                cleaned[i] = (-1.0, -1.0)
    return cleaned, flagged


def _next_bucket(n: int) -> int:
    for b in _GPU_BATCH_BUCKETS:
        if n <= b:
            return b
    return n


class DedicatedScoreboardOcr:
    """High-throughput ONNX Runtime (and optional PyTorch .pt) scoreboard OCR engine."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device: str | None = None,
        thresholds: OcrThresholds | None = None,
        fallback=None,
        use_fp16: bool = False,
    ):
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_ocr_model_path()
        )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Dedicated OCR model not found: {self.checkpoint_path}"
            )

        self.thresholds = thresholds if thresholds is not None else OcrThresholds()
        self.fallback = fallback
        self.attempted_pairs = 0
        self.accepted_positive = 0
        self.accepted_blank = 0
        self.fallback_pairs = 0

        self._session = None
        self.model = None
        self._is_cuda = os.environ.get("SCORESIGHT_DEVICE", "cpu").lower() == "cuda"

        if self.checkpoint_path.suffix.lower() == ".onnx":
            self.sha256 = verify_bundled_sha256(self.checkpoint_path, "ocr_model")
            self._session = create_t4_session(self.checkpoint_path)
            self.providers = self._session.get_providers()
            self._is_cuda = "CUDAExecutionProvider" in self.providers
            # Warm up standard T4 batch=64 and probe batch=16 shapes once at load
            if self._is_cuda:
                z = np.zeros((64, 3, CROP_H, CROP_W), dtype=np.float32)
                self._session.run(None, {"clock_bgr": z, "period_bgr": z})
        else:
            # Lazy PyTorch path for local training validation & .pt unit tests
            import torch
            from .models_torch import ScoreboardOcrNet

            self.sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._torch_device = torch.device(device)
            self._use_fp16 = bool(use_fp16 and self._torch_device.type == "cuda")
            self.model = ScoreboardOcrNet()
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
            self._is_cuda = self._torch_device.type == "cuda"

    def _run_raw_batch(
        self, c_float: np.ndarray, p_float: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(c_float)
        if self._session is not None:
            if self._is_cuda and n not in _GPU_BATCH_BUCKETS and n < 64:
                b_pad = _next_bucket(n)
                c_pad = np.zeros((b_pad, 3, CROP_H, CROP_W), dtype=np.float32)
                p_pad = np.zeros((b_pad, 3, CROP_H, CROP_W), dtype=np.float32)
                c_pad[:n] = c_float
                p_pad[:n] = p_float
                outs = self._session.run(
                    None, {"clock_bgr": c_pad, "period_bgr": p_pad}
                )
                return tuple(np.asarray(o[:n], dtype=np.float32) for o in outs)  # type: ignore[return-value]
            outs = self._session.run(
                None, {"clock_bgr": c_float, "period_bgr": p_float}
            )
            return tuple(np.asarray(o, dtype=np.float32) for o in outs)  # type: ignore[return-value]

        import torch

        with torch.inference_mode():
            ct = torch.from_numpy(c_float).to(self._torch_device)
            pt = torch.from_numpy(p_float).to(self._torch_device)
            with torch.amp.autocast(
                "cuda", enabled=self._use_fp16, dtype=torch.float16
            ):
                c_ctc, p_ctc, p_cls, c_val, j_val = self.model(ct, pt)
            return (
                c_ctc.float().cpu().numpy(),
                p_ctc.float().cpu().numpy(),
                p_cls.float().cpu().numpy(),
                c_val.float().cpu().numpy(),
                j_val.float().cpu().numpy(),
            )

    def _forward_tensors(
        self, clk_chw: np.ndarray, per_chw: np.ndarray, batch_size: int = 64
    ) -> list[PairPrediction]:
        n = len(clk_chw)
        predictions: list[PairPrediction] = []
        th = self.thresholds
        inv255 = np.float32(1.0 / 255.0)

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            c_f = clk_chw[start:end].astype(np.float32) * inv255
            p_f = per_chw[start:end].astype(np.float32) * inv255
            c_ctc, p_ctc, p_cls, c_val, j_val = self._run_raw_batch(c_f, p_f)

            c_probs = _softmax_np(c_ctc)
            p_ctc_probs = _softmax_np(p_ctc)
            p_cls_probs = _softmax_np(p_cls)
            val_probs = _sigmoid_np(j_val)
            c_val_probs = _sigmoid_np(c_val)

            c_decoded = decode_ctc_batch(c_probs, CLOCK_VOCAB)
            p_decoded = decode_ctc_batch(p_ctc_probs, PERIOD_VOCAB)

            for i in range(end - start):
                c_txt, c_char_p, c_step_p = c_decoded[i]
                p_txt, p_char_p, p_step_p = p_decoded[i]
                cls_row = p_cls_probs[i]
                cls_id = int(cls_row.argmax())
                cls_conf = float(cls_row[cls_id])
                v_prob = float(val_probs[i])
                cv_prob = float(c_val_probs[i])

                is_blank = (
                    v_prob <= th.blank_valid_max
                    and cv_prob <= th.blank_valid_max * 2.0
                    and cls_id == 0
                    and cls_conf >= th.blank_cls_min
                    and c_txt == ""
                )
                if is_blank:
                    b_conf = float(min(1.0 - v_prob, cls_conf, c_step_p))
                    predictions.append(
                        PairPrediction("", "", -1.0, -1, b_conf, v_prob, False, True)
                    )
                    continue

                cls_period_txt = class_to_period_text(cls_id)
                seconds_ctc, p_from_ctc, ok_ctc = parse_reading(c_txt, p_txt, 1.0, 0.5)
                seconds_cls, p_from_cls, ok_cls = parse_reading(
                    c_txt, cls_period_txt, 1.0, 0.5
                )

                if (
                    ok_ctc
                    and ok_cls
                    and p_from_ctc == p_from_cls
                    and seconds_ctc == seconds_cls
                ):
                    c_conf = min(c_char_p, c_step_p)
                    p_conf = min(p_char_p, p_step_p, cls_conf)
                    joint_conf = float(min(c_conf, p_conf, v_prob))
                    accepted = joint_conf >= th.accept_conf and v_prob >= th.valid_prob
                    predictions.append(
                        PairPrediction(
                            c_txt,
                            p_txt,
                            float(seconds_ctc),
                            int(p_from_ctc),
                            joint_conf,
                            v_prob,
                            accepted,
                            False,
                        )
                    )
                else:
                    predictions.append(
                        PairPrediction(
                            c_txt, p_txt, -1.0, -1, 0.0, v_prob, False, False
                        )
                    )

        return predictions

    def predict_bgr_pairs(
        self,
        crops: list[np.ndarray],
        *,
        preserve_aspect: bool = True,
        batch_size: int = 64,
    ) -> list[PairPrediction]:
        """Predict on alternating [clock_bgr_0, period_bgr_0, ...]."""
        if len(crops) % 2 != 0:
            raise ValueError("Expected alternating clock and period crops")
        n = len(crops) // 2
        if n == 0:
            return []
        clk_chw = np.stack(
            [
                prepare_crop(
                    crops[2 * i],
                    pad_ratio_y=0.08,
                    pad_ratio_x=0.06,
                    preserve_aspect=preserve_aspect,
                )
                for i in range(n)
            ]
        )
        per_chw = np.stack(
            [
                prepare_crop(
                    crops[2 * i + 1],
                    pad_ratio_y=0.14,
                    pad_ratio_x=0.10,
                    preserve_aspect=preserve_aspect,
                )
                for i in range(n)
            ]
        )
        return self._forward_tensors(clk_chw, per_chw, batch_size=batch_size)

    def predict_npz_pairs(
        self, images: np.ndarray, *, batch_size: int = 128
    ) -> list[PairPrediction]:
        """Predict directly on stored (N, 2, 32, 96) uint8 grayscale benchmark arrays."""
        clk_chw, per_chw = prepare_npz_gray_pairs(images, pad_period=True)
        return self._forward_tensors(clk_chw, per_chw, batch_size=batch_size)

    def recognize(
        self, crops: list[np.ndarray], whitelists: list[str | None] | None = None
    ):
        """Drop-in Recognizer interface for extract.py and AutoReader."""
        if (
            not whitelists
            or len(crops) != len(whitelists)
            or len(crops) % 2 != 0
            or any(
                whitelists[2 * i] != CLOCK_CHARACTERS
                or whitelists[2 * i + 1] != PERIOD_CHARACTERS
                for i in range(len(crops) // 2)
            )
        ):
            if self.fallback is not None:
                return self.fallback.recognize(crops, whitelists)
            return [("", 0.0)] * len(crops)

        preds = self.predict_bgr_pairs(crops, preserve_aspect=True, batch_size=64)
        n_pairs = len(preds)
        self.attempted_pairs += n_pairs
        out: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        uncertain_pair_ids: list[int] = []

        for i, pr in enumerate(preds):
            if pr.accepted:
                self.accepted_positive += 1
                out[2 * i] = (pr.clock_text, pr.confidence)
                out[2 * i + 1] = (pr.period_text, pr.confidence)
            elif pr.confident_blank:
                self.accepted_blank += 1
                out[2 * i] = ("", 0.0)
                out[2 * i + 1] = ("", 0.0)
            elif self.fallback is not None:
                uncertain_pair_ids.append(i)
            else:
                out[2 * i] = (pr.clock_text, 0.0)
                out[2 * i + 1] = (pr.period_text, 0.0)

        if uncertain_pair_ids and self.fallback is not None:
            self.fallback_pairs += len(uncertain_pair_ids)
            fb_crops = [crops[2 * i + j] for i in uncertain_pair_ids for j in (0, 1)]
            fb_roles = [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * len(uncertain_pair_ids)
            fb_vals = self.fallback.recognize(fb_crops, fb_roles)
            _retry_period_crops_outward(self.fallback, fb_crops, fb_vals)
            for k, pair_idx in enumerate(uncertain_pair_ids):
                out[2 * pair_idx] = fb_vals[2 * k]
                out[2 * pair_idx + 1] = fb_vals[2 * k + 1]

        return out


def _retry_period_crops_outward(
    reader, crops: list[np.ndarray], values: list[tuple[str, float | None]]
) -> None:
    """Re-read weak but plausible period crops using outward replicate border padding."""
    indices: list[int] = []
    variants: list[np.ndarray] = []
    for i in range(1, len(values), 2):
        clock_txt, cc = values[i - 1]
        period_txt, pc = values[i]
        _, _, plausible = parse_reading(clock_txt, period_txt, cc or 0.0, 0.95)
        if not plausible or (pc or 0.0) >= 0.90:
            continue
        img = crops[i]
        if img is None or img.size == 0:
            continue
        indices.append(i)
        for py, px in ((3, 3), (5, 5), (4, 0), (0, 4)):
            variants.append(
                cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)
            )
    if not indices:
        return
    retried = reader.recognize(variants, [PERIOD_CHARACTERS] * len(variants))
    for j, idx in enumerate(indices):
        target_p = parse_reading("1:00", values[idx][0], 1.0, 0.9)[1]
        confident = [
            (t, c) for t, c in retried[4 * j : 4 * j + 4] if (c or 0.0) >= 0.90
        ]
        if confident and all(
            parse_reading("1:00", t, c, 0.9)[1] == target_p for t, c in confident
        ):
            values[idx] = max(confident, key=lambda item: item[1] or 0.0)
