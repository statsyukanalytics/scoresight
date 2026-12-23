"""Synthetic hockey broadcast scorebug and OCR crop generator for layout + OCR training.

Generates both:
1. Full 16:9 broadcast frames (640x360) with exact (board, clock, period, penalty) boxes
   across diverse topologies (top-left, top-center, top-right, bottom-bar, vertical stack,
   horizontal bar, with/without power-play or 4-on-4 secondary timers) composited over real
   or procedural rink/crowd backgrounds.
2. High-diversity (clock_crop, period_crop) pairs covering whole seconds (20:00..0:00),
   fractional tenths (59.9..0.0, :49.7, 0:18.8), regulation/overtime/shootout periods
   (1ST, IST, 2ND, 3RD, superscript 1st/2nd/3rd, OT, 2OT, 3OT, SO), compression/blur/jitter,
   and hard negatives (penalty timers, shot counters, period-end banners, partial wipes, ads).
"""

from __future__ import annotations

from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


TEAM_TRIGRAMS = (
    "ANA",
    "BOS",
    "BUF",
    "CAR",
    "CBJ",
    "CGY",
    "CHI",
    "COL",
    "DAL",
    "DET",
    "EDM",
    "FLA",
    "LAK",
    "MIN",
    "MTL",
    "NJD",
    "NSH",
    "NYI",
    "NYR",
    "OTT",
    "PHI",
    "PIT",
    "SEA",
    "SJS",
    "STL",
    "TBL",
    "TOR",
    "UTA",
    "VAN",
    "VGK",
    "WPG",
    "WSH",
)

# Color themes: (bg_rgb, accent_rgb, text_rgb, subtext_rgb)
BROADCAST_THEMES = (
    (
        (22, 25, 29),
        (200, 30, 35),
        (248, 250, 252),
        (215, 222, 230),
    ),  # TSN / dark charcoal
    (
        (52, 56, 62),
        (30, 90, 175),
        (245, 247, 250),
        (210, 216, 224),
    ),  # ESPN medium slate
    ((14, 16, 20), (180, 140, 30), (235, 238, 242), (195, 200, 208)),  # TNT deep black
    (
        (15, 31, 64),
        (195, 24, 45),
        (250, 252, 255),
        (225, 232, 245),
    ),  # Monumental / MSG navy
    (
        (28, 38, 54),
        (0, 110, 185),
        (252, 252, 252),
        (210, 225, 240),
    ),  # Sportsnet blue-slate
    (
        (38, 18, 24),
        (165, 25, 40),
        (250, 248, 248),
        (228, 215, 218),
    ),  # Burgundy / regional
    (
        (18, 42, 34),
        (20, 130, 75),
        (246, 252, 248),
        (212, 230, 218),
    ),  # Dark green / regional
    (
        (238, 241, 246),
        (25, 55, 115),
        (20, 24, 32),
        (48, 56, 72),
    ),  # Light/white scorebug pill
    (
        (245, 245, 242),
        (185, 25, 35),
        (18, 20, 24),
        (55, 60, 68),
    ),  # White high-contrast pill
    (
        (32, 34, 40),
        (235, 180, 20),
        (255, 246, 210),
        (235, 225, 190),
    ),  # Warm gold-tinted text
)

NEGATIVE_TEXTS = (
    "POWER PLAY",
    "4 ON 4",
    "5 ON 3",
    "PENALTY",
    "DELAYED",
    "EMPTY NET",
    "END 1ST",
    "END 2ND",
    "END 3RD",
    "FINAL",
    "FINAL/OT",
    "FINAL/SO",
    "SHOTS",
    "SOG",
    "14",
    "28",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "87.7 MPH",
    "94.2 MPH",
    "FACEOFF",
    "TIMEOUT",
    "CHALLENGE",
    "GMC",
    "BELL",
    "ROGERS",
    "FANDUEL",
    "BET365",
    "HONDA",
    "TOYOTA",
)


def discover_fonts() -> list[str]:
    """Return usable sans-serif / condensed broadcast-like system TTF paths."""
    candidates = []
    win_fonts = Path("C:/Windows/Fonts")
    preferred = (
        "bahnschrift.ttf",
        "arialbd.ttf",
        "arial.ttf",
        "impact.ttf",
        "segoeuib.ttf",
        "segoeui.ttf",
        "segoeuisl.ttf",
        "calibrib.ttf",
        "calibri.ttf",
        "trebucbd.ttf",
        "trebuc.ttf",
        "tahomabd.ttf",
        "tahoma.ttf",
        "verdanab.ttf",
        "verdana.ttf",
        "consolab.ttf",
        "frankamd.ttf",
        "framd.ttf",
        "agencyfb.ttf",
        "agencyr.ttf",
    )
    if win_fonts.is_dir():
        existing = {p.name.lower(): str(p) for p in win_fonts.glob("*.tt*")}
        for name in preferred:
            if name in existing:
                candidates.append(existing[name])
        if not candidates:
            candidates.extend(str(p) for p in list(win_fonts.glob("*.ttf"))[:15])
    return candidates


class BroadcastSynthesizer:
    """Fast randomized renderer for hockey broadcast clocks, periods, and scorebugs."""

    def __init__(self, backgrounds: list[np.ndarray] | None = None, seed: int = 42):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.font_paths = discover_fonts()
        self._font_cache: dict[
            tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont
        ] = {}
        self.backgrounds = backgrounds or []

    def _font(self, path: str | None, size: int):
        key = (path or "default", max(8, int(size)))
        cached = self._font_cache.get(key)
        if cached is not None:
            return cached
        if path:
            try:
                font = ImageFont.truetype(path, key[1])
                self._font_cache[key] = font
                return font
            except OSError:
                pass
        font = ImageFont.load_default()
        self._font_cache[key] = font
        return font

    def _pick_font_path(self) -> str | None:
        return self.rng.choice(self.font_paths) if self.font_paths else None

    def _sample_background(self, h: int, w: int) -> np.ndarray:
        if self.backgrounds and self.rng.random() < 0.80:
            bg = self.rng.choice(self.backgrounds)
            bh, bw = bg.shape[:2]
            if bh >= h and bw >= w:
                y0 = self.rng.randint(0, bh - h)
                x0 = self.rng.randint(0, bw - w)
                patch = bg[y0 : y0 + h, x0 : x0 + w].copy()
                return patch
            return cv2.resize(bg, (w, h))
        # Procedural rink ice / crowd / dark broadcast backdrop
        mode = self.rng.random()
        if mode < 0.45:
            # Ice-like bright gray/blue with subtle streaks
            base = np.full((h, w, 3), (self.rng.randint(185, 238),) * 3, dtype=np.uint8)
            base[:, :, 0] = np.clip(
                base[:, :, 0].astype(np.int16) + self.rng.randint(0, 15), 0, 255
            )
        elif mode < 0.80:
            # Crowd-like textured mid-dark background
            small = self.np_rng.integers(
                20, 150, size=(max(2, h // 6), max(2, w // 6), 3), dtype=np.uint8
            )
            base = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            # Solid dark / bright studio graphic
            c = self.rng.randint(5, 245)
            base = np.full((h, w, 3), (c, c, c), dtype=np.uint8)
        return base

    def sample_clock_value(self) -> tuple[str, float]:
        """Sample a realistic hockey clock text and exact seconds."""
        r = self.rng.random()
        if r < 0.62:
            # Standard whole-second clock 1:00 .. 20:00
            sec_total = self.rng.randint(60, 1200)
            if sec_total == 1200:
                text = "20:00"
            else:
                m, s = divmod(sec_total, 60)
                if m < 10 and self.rng.random() < 0.12:
                    text = f"0{m}:{s:02d}"
                else:
                    text = f"{m}:{s:02d}"
            return text, float(sec_total)
        elif r < 0.80:
            # Whole-second sub-minute clock 0:00 .. 0:59
            s = self.rng.randint(0, 59)
            fmt = self.rng.random()
            if fmt < 0.72:
                text = f"0:{s:02d}"
            elif fmt < 0.88:
                text = f"00:{s:02d}"
            else:
                text = f":{s:02d}"
            return text, float(s)
        else:
            # Fractional tenths in final minute: 59.9 .. 0.0
            tenths = self.rng.randint(0, 599)
            val = round(tenths / 10.0, 1)
            whole, dec = divmod(tenths, 10)
            fmt = self.rng.random()
            if fmt < 0.70:
                text = f"{whole}.{dec}"
            elif fmt < 0.86:
                text = f":{whole:02d}.{dec}" if whole >= 10 else f":{whole}.{dec}"
            else:
                text = f"0:{whole:02d}.{dec}"
            return text, val

    def sample_period_value(self) -> tuple[str, int, bool]:
        """Return (canonical_text, period_int, use_superscript)."""
        r = self.rng.random()
        if r < 0.28:
            p, txt = 1, ("IST" if self.rng.random() < 0.18 else "1ST")
        elif r < 0.54:
            p, txt = 2, "2ND"
        elif r < 0.80:
            p, txt = 3, "3RD"
        elif r < 0.91:
            p, txt = 4, ("1OT" if self.rng.random() < 0.15 else "OT")
        elif r < 0.96:
            p = self.rng.choice([5, 6])
            txt = f"{p - 3}OT"
        else:
            p, txt = 5, "SO"  # Note: parse_reading maps 'SO' -> 5, '2OT' -> 5
        superscript = p in (1, 2, 3) and txt != "IST" and self.rng.random() < 0.38
        return txt, p, superscript

    def _draw_text_box(
        self,
        text: str,
        box_w: int,
        box_h: int,
        theme: tuple,
        font_path: str | None,
        *,
        superscript: bool = False,
        bg_patch: np.ndarray | None = None,
        horiz_scale: float = 1.0,
    ) -> np.ndarray:
        """Render a single clock or period field onto a realistic scorebug patch (BGR)."""
        bg_rgb, accent_rgb, fg_rgb, _ = theme
        canvas = (
            self._sample_background(box_h + 24, box_w + 24)
            if bg_patch is None
            else cv2.resize(bg_patch, (box_w + 24, box_h + 24))
        )
        overlay = canvas.copy()
        alpha = self.rng.uniform(0.76, 1.0)
        bg_bgr = (bg_rgb[2], bg_rgb[1], bg_rgb[0])
        cv2.rectangle(overlay, (0, 0), (box_w + 24, box_h + 24), bg_bgr, -1)
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)

        # Optional adjacent divider lines / colored accent strips (like ESPN, WSH, TSN)
        if self.rng.random() < 0.50:
            line_c = tuple(int(min(255, c + self.rng.randint(30, 95))) for c in bg_bgr)
            side = self.rng.choice(["top", "bottom", "left", "right"])
            if side == "top":
                cv2.line(
                    canvas, (4, 11), (box_w + 20, 11), line_c, self.rng.randint(1, 2)
                )
            elif side == "bottom":
                cv2.line(
                    canvas,
                    (4, box_h + 12),
                    (box_w + 20, box_h + 12),
                    line_c,
                    self.rng.randint(1, 2),
                )
            elif side == "left":
                cv2.line(
                    canvas, (11, 4), (11, box_h + 20), line_c, self.rng.randint(1, 2)
                )
            else:
                cv2.line(
                    canvas,
                    (box_w + 12, 4),
                    (box_w + 12, box_h + 20),
                    line_c,
                    self.rng.randint(1, 2),
                )

        if self.rng.random() < 0.22:
            # Adjacent team/power-play accent bar just outside the box edge
            acc_bgr = (accent_rgb[2], accent_rgb[1], accent_rgb[0])
            if self.rng.random() < 0.5:
                cv2.rectangle(
                    canvas, (0, box_h + 13), (box_w + 24, box_h + 24), acc_bgr, -1
                )
            else:
                cv2.rectangle(canvas, (0, 0), (10, box_h + 24), acc_bgr, -1)

        # Render crisp text on a high-res PIL RGBA layer so we can apply horizontal condensation cleanly
        render_w = max(24, int(round((box_w + 24) / horiz_scale)))
        render_h = box_h + 24
        txt_layer = Image.new("RGBA", (render_w, render_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(txt_layer)

        font_px = max(13, int(round(box_h * self.rng.uniform(0.64, 0.82))))
        main_font = self._font(font_path, font_px)

        if superscript and len(text) == 3 and text[0] in "123":
            digit_ch = text[0]
            suf_ch = text[1:] if self.rng.random() < 0.75 else text[1:].lower()
            sub_font = self._font(
                font_path, max(8, int(round(font_px * self.rng.uniform(0.52, 0.66))))
            )
            db = draw.textbbox((0, 0), digit_ch, font=main_font)
            sb = draw.textbbox((0, 0), suf_ch, font=sub_font)
            dw, dh = db[2] - db[0], db[3] - db[1]
            sw, sh = sb[2] - sb[0], sb[3] - sb[1]
            gap = max(1, int(round(font_px * 0.05)))
            tot_w = dw + gap + sw
            cx = (render_w - tot_w) // 2 + self.rng.randint(-3, 3)
            cy = (render_h - dh) // 2 + self.rng.randint(-2, 2)
            dx = cx - db[0]
            dy = cy - db[1]
            sx = cx + dw + gap - sb[0]
            sy = (
                cy - sb[1] + max(0, int(round((dh - sh) * self.rng.uniform(0.0, 0.22))))
            )
            if self.rng.random() < 0.35:
                draw.text(
                    (dx + 1, dy + 1), digit_ch, font=main_font, fill=(0, 0, 0, 160)
                )
                draw.text((sx + 1, sy + 1), suf_ch, font=sub_font, fill=(0, 0, 0, 160))
            draw.text((dx, dy), digit_ch, font=main_font, fill=(*fg_rgb, 255))
            draw.text((sx, sy), suf_ch, font=sub_font, fill=(*fg_rgb, 255))
        else:
            tb = draw.textbbox((0, 0), text, font=main_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            # Fit inside box if font rendered too wide
            while tw > render_w * 0.84 and font_px > 10:
                font_px -= 2
                main_font = self._font(font_path, font_px)
                tb = draw.textbbox((0, 0), text, font=main_font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            align_r = self.rng.random()
            if align_r < 0.72:
                tx = (render_w - tw) // 2 + self.rng.randint(-3, 3)
            elif align_r < 0.86:
                tx = max(8, int(render_w * 0.14))
            else:
                tx = max(8, render_w - tw - int(render_w * 0.14))
            ty = (render_h - th) // 2 + self.rng.randint(-2, 2)
            dx, dy = tx - tb[0], ty - tb[1]
            if self.rng.random() < 0.35:
                draw.text((dx + 1, dy + 1), text, font=main_font, fill=(0, 0, 0, 160))
            draw.text((dx, dy), text, font=main_font, fill=(*fg_rgb, 255))

        if render_w != box_w + 24:
            txt_layer = txt_layer.resize(
                (box_w + 24, box_h + 24), resample=Image.Resampling.BICUBIC
            )

        rgba = np.asarray(txt_layer, dtype=np.float32)
        a = rgba[:, :, 3:4] / 255.0
        txt_bgr = rgba[:, :, [2, 1, 0]]
        comp = (canvas.astype(np.float32) * (1.0 - a) + txt_bgr * a).astype(np.uint8)

        # Apply bounding-box crop jitter around the nominal [12 : 12+box_h, 12 : 12+box_w] box
        jx1 = max(0, min(20, 12 + self.rng.randint(-5, 4)))
        jy1 = max(0, min(20, 12 + self.rng.randint(-4, 4)))
        jx2 = max(jx1 + 12, min(box_w + 24, 12 + box_w + self.rng.randint(-4, 6)))
        jy2 = max(jy1 + 10, min(box_h + 24, 12 + box_h + self.rng.randint(-3, 4)))
        crop = comp[jy1:jy2, jx1:jx2]
        return self.degrade_crop(crop)

    def degrade_crop(self, crop: np.ndarray) -> np.ndarray:
        """Broadcast-realistic blur, rescale, noise, gamma, and JPEG/H.264 block artifacts."""
        out = crop
        if self.rng.random() < 0.35:
            # Sub-resolution broadcast downscale/upscale
            h, w = out.shape[:2]
            scale = self.rng.uniform(0.65, 0.92)
            small = cv2.resize(
                out,
                (max(8, int(w * scale)), max(6, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.rng.random() < 0.30:
            k = self.rng.choice([3, 3, 5])
            if self.rng.random() < 0.5:
                out = cv2.GaussianBlur(out, (k, k), self.rng.uniform(0.4, 1.1))
            else:
                # Slight horizontal motion blur
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0 / k
                out = cv2.filter2D(out, -1, kernel)
        if self.rng.random() < 0.45:
            # JPEG / macroblock quantization artifact
            q = self.rng.randint(38, 88)
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    out = dec
        if self.rng.random() < 0.45:
            gain = self.rng.uniform(0.80, 1.18)
            bias = self.rng.uniform(-16.0, 16.0)
            noise = self.np_rng.normal(0.0, self.rng.uniform(1.0, 5.5), size=out.shape)
            out = np.clip(out.astype(np.float32) * gain + bias + noise, 0, 255).astype(
                np.uint8
            )
        return out

    def generate_ocr_pair(self, positive: bool = True) -> dict:
        """Generate one training pair: clock_bgr, period_bgr, clock_str, period_str, seconds, period_int, valid."""
        theme = self.rng.choice(BROADCAST_THEMES)
        font_path = self._pick_font_path()
        horiz_scale = self.rng.uniform(0.76, 1.18)
        cw = self.rng.randint(52, 96)
        ch = self.rng.randint(22, 36)
        pw = self.rng.randint(38, 62)
        ph = self.rng.randint(20, 35)

        if positive:
            clock_str, seconds = self.sample_clock_value()
            period_str, period_int, sup = self.sample_period_value()
            clock_img = self._draw_text_box(
                clock_str, cw, ch, theme, font_path, horiz_scale=horiz_scale
            )
            period_img = self._draw_text_box(
                period_str,
                pw,
                ph,
                theme,
                font_path,
                superscript=sup,
                horiz_scale=horiz_scale,
            )
            # Canonicalize CTC targets: strip leading ':' if desired? NO — keep exact visible string
            # so CTC aligns 1-to-1 with visible glyphs (':49.7' has ':' on screen, '49.7' does not!).
            # For period CTC, uppercase '1st' -> '1ST' since PERIOD_CHARACTERS shares glyph identity.
            return {
                "clock_img": clock_img,
                "period_img": period_img,
                "clock_text": clock_str,
                "period_text": period_str.upper(),
                "seconds": seconds,
                "period": period_int,
                "valid": 1,
            }

        # Hard negatives: missing scoreboard, ads, team/score boxes, partial wipe, OR valid clock + garbage period
        neg_type = self.rng.random()
        if neg_type < 0.35:
            # Pure background (ice, crowd, commercial, dark fade)
            clock_img = self.degrade_crop(self._sample_background(ch, cw))
            period_img = self.degrade_crop(self._sample_background(ph, pw))
        elif neg_type < 0.65:
            # Distractor scoreboard text (SOG, SHOTS, END 1ST, POWER PLAY, team trigram, MPH)
            t1 = self.rng.choice(NEGATIVE_TEXTS + TEAM_TRIGRAMS)
            t2 = self.rng.choice(NEGATIVE_TEXTS + TEAM_TRIGRAMS)
            clock_img = self._draw_text_box(
                t1, cw, ch, theme, font_path, horiz_scale=horiz_scale
            )
            period_img = self._draw_text_box(
                t2, pw, ph, theme, font_path, horiz_scale=horiz_scale
            )
        elif neg_type < 0.85:
            # Penalty clock without a valid period (e.g. '1:36' beside 'POWER PLAY' or '4 ON 4' or blank!)
            pen_sec = self.rng.randint(1, 120)
            pen_txt = (
                f"{pen_sec // 60}:{pen_sec % 60:02d}"
                if pen_sec >= 60
                else (
                    f":{pen_sec:02d}" if self.rng.random() < 0.5 else f"0:{pen_sec:02d}"
                )
            )
            p_bad = self.rng.choice(["PP", "4ON4", "5ON3", "PEN", "PLAY", ""])
            clock_img = self._draw_text_box(
                pen_txt, cw, ch, theme, font_path, horiz_scale=horiz_scale
            )
            period_img = (
                self._draw_text_box(
                    p_bad, pw, ph, theme, font_path, horiz_scale=horiz_scale
                )
                if p_bad
                else self.degrade_crop(self._sample_background(ph, pw))
            )
        else:
            # Partial graphic wipe / heavily occluded clock & period (must be rejected, not guessed!)
            clock_str, _ = self.sample_clock_value()
            period_str, _, sup = self.sample_period_value()
            clock_img = self._draw_text_box(
                clock_str, cw, ch, theme, font_path, horiz_scale=horiz_scale
            )
            period_img = self._draw_text_box(
                period_str,
                pw,
                ph,
                theme,
                font_path,
                superscript=sup,
                horiz_scale=horiz_scale,
            )
            # Cover >= 55% of clock or period with an opaque graphic wipe bar
            wipe_c = tuple(self.rng.randint(0, 255) for _ in range(3))
            if self.rng.random() < 0.5:
                cv2.rectangle(
                    clock_img,
                    (0, 0),
                    (int(clock_img.shape[1] * 0.65), clock_img.shape[0]),
                    wipe_c,
                    -1,
                )
            else:
                cv2.rectangle(
                    clock_img,
                    (int(clock_img.shape[1] * 0.35), 0),
                    (clock_img.shape[1], clock_img.shape[0]),
                    wipe_c,
                    -1,
                )
            cv2.rectangle(
                period_img,
                (0, 0),
                (int(period_img.shape[1] * 0.65), period_img.shape[0]),
                wipe_c,
                -1,
            )

        return {
            "clock_img": clock_img,
            "period_img": period_img,
            "clock_text": "",
            "period_text": "",
            "seconds": -1.0,
            "period": 0,
            "valid": 0,
        }

    def generate_layout_frame(self, width: int = 1280, height: int = 720) -> dict:
        """Render a full broadcast frame with a multi-cell scorebug + optional penalty bar.

        Renders at canonical 1280x720 broadcast scale and downscales to (width, height)
        if requested so field proportions match real downscaled 720p/1080p frames 1-to-1.
        """
        if (width, height) != (1280, 720):
            out1280 = self.generate_layout_frame(1280, 720)
            sx, sy = width / 1280.0, height / 720.0
            scaled_img = cv2.resize(
                out1280["image"], (width, height), interpolation=cv2.INTER_AREA
            )
            scaled_boxes = {}
            for k, r in out1280["boxes"].items():
                if r is None:
                    scaled_boxes[k] = None
                else:
                    scaled_boxes[k] = (
                        int(round(r[0] * sx)),
                        int(round(r[1] * sy)),
                        max(4, int(round(r[2] * sx))),
                        max(4, int(round(r[3] * sy))),
                    )
            return {"image": scaled_img, "boxes": scaled_boxes}

        frame = self._sample_background(height, width)
        if self.rng.random() < 0.18:
            # Negative frame: no scoreboard (commercial, closeup, or intermission banner without game clock)
            if self.rng.random() < 0.4:
                theme = self.rng.choice(BROADCAST_THEMES)
                banner = self._draw_text_box(
                    self.rng.choice(
                        ["END OF 1ST", "INTERMISSION", "SHOTS ON GOAL 18 - 14"]
                    ),
                    340,
                    48,
                    theme,
                    self._pick_font_path(),
                )
                bx = self.rng.randint(80, max(81, width - 450))
                by = self.rng.randint(40, max(41, height - 120))
                bh, bw = banner.shape[:2]
                frame[by : by + bh, bx : bx + bw] = banner
            return {
                "image": frame,
                "boxes": {
                    "board": None,
                    "clock": None,
                    "period": None,
                    "penalty": None,
                },
            }

        theme = self.rng.choice(BROADCAST_THEMES)
        bg_rgb, acc_rgb, fg_rgb, _ = theme
        bg_bgr = (bg_rgb[2], bg_rgb[1], bg_rgb[0])
        acc_bgr = (acc_rgb[2], acc_rgb[1], acc_rgb[0])
        font_path = self._pick_font_path()
        horiz_scale = self.rng.uniform(0.80, 1.12)

        t_away, t_home = self.rng.sample(TEAM_TRIGRAMS, 2)
        s_away, s_home = str(self.rng.randint(0, 7)), str(self.rng.randint(0, 7))
        clock_str, _ = self.sample_clock_value()
        period_str, _, sup = self.sample_period_value()

        # Choose topology across all real broadcast styles:
        # 0: vertical teams + clock/period stack on left (TSN / ESPN / MSG)
        # 1: vertical teams + clock/period stack on right (TNT / WSH / PIT / Sportsnet)
        # 2: wide horizontal single-row bar (NJD / Tampa / NHL Network / Sportsnet classic)
        topology = self.rng.choice([0, 1, 2])
        clock_above_period = self.rng.random() < 0.5

        if topology in (0, 1):
            bug_w = self.rng.randint(215, 340)
            bug_h = self.rng.randint(56, 84)
            cp_w = self.rng.randint(58, 82)
            # Position anywhere: mostly top band, sometimes bottom band or top-center/top-right
            pos_r = self.rng.random()
            if pos_r < 0.55:
                bx = self.rng.randint(30, 320)
                by = self.rng.randint(24, 90)
            elif pos_r < 0.82:
                bx = self.rng.randint(350, width - bug_w - 40)
                by = self.rng.randint(24, 90)
            else:
                bx = self.rng.randint(40, width - bug_w - 40)
                by = self.rng.randint(height - bug_h - 90, height - bug_h - 24)

            ov = frame.copy()
            cv2.rectangle(ov, (bx, by), (bx + bug_w, by + bug_h), bg_bgr, -1)
            frame = cv2.addWeighted(ov, self.rng.uniform(0.82, 0.98), frame, 0.1, 0)

            cp_x = bx + 4 if topology == 0 else bx + bug_w - cp_w - 4
            team_x = bx + cp_w + 10 if topology == 0 else bx + 8
            team_w = bug_w - cp_w - 16

            # Draw teams + scores
            half_h = bug_h // 2
            team_top = self._draw_text_box(
                f"{t_away}  {s_away}",
                team_w,
                half_h - 2,
                theme,
                font_path,
                bg_patch=frame[by : by + half_h, team_x : team_x + team_w],
            )
            team_bot = self._draw_text_box(
                f"{t_home}  {s_home}",
                team_w,
                half_h - 2,
                theme,
                font_path,
                bg_patch=frame[by + half_h : by + bug_h, team_x : team_x + team_w],
            )
            frame[by + 1 : by + half_h, team_x : team_x + team_w] = cv2.resize(
                team_top, (team_w, half_h - 1)
            )
            frame[by + half_h : by + bug_h - 1, team_x : team_x + team_w] = cv2.resize(
                team_bot, (team_w, bug_h - half_h - 1)
            )

            top_h = bug_h // 2
            bot_h = bug_h - top_h
            c_img = self._draw_text_box(
                clock_str,
                cp_w,
                top_h if clock_above_period else bot_h,
                theme,
                font_path,
                horiz_scale=horiz_scale,
            )
            p_img = self._draw_text_box(
                period_str,
                cp_w - 8,
                bot_h if clock_above_period else top_h,
                theme,
                font_path,
                superscript=sup,
                horiz_scale=horiz_scale,
            )

            if clock_above_period:
                c_rect = (cp_x, by + 1, cp_w, top_h - 1)
                p_rect = (cp_x + 4, by + top_h, cp_w - 8, bot_h - 1)
            else:
                p_rect = (cp_x + 4, by + 1, cp_w - 8, top_h - 1)
                c_rect = (cp_x, by + top_h, cp_w, bot_h - 1)

            frame[
                c_rect[1] : c_rect[1] + c_rect[3], c_rect[0] : c_rect[0] + c_rect[2]
            ] = cv2.resize(c_img, (c_rect[2], c_rect[3]))
            frame[
                p_rect[1] : p_rect[1] + p_rect[3], p_rect[0] : p_rect[0] + p_rect[2]
            ] = cv2.resize(p_img, (p_rect[2], p_rect[3]))
            board_rect = [bx, by, bug_w, bug_h]
        else:
            # Horizontal single-row scoreboard bar
            bug_w = self.rng.randint(360, 560)
            bug_h = self.rng.randint(30, 44)
            bx = self.rng.randint(36, width - bug_w - 36)
            by = (
                self.rng.randint(22, 95)
                if self.rng.random() < 0.8
                else self.rng.randint(height - 90, height - 45)
            )
            ov = frame.copy()
            cv2.rectangle(ov, (bx, by), (bx + bug_w, by + bug_h), bg_bgr, -1)
            frame = cv2.addWeighted(ov, 0.90, frame, 0.10, 0)

            cw = self.rng.randint(68, 92)
            pw = self.rng.randint(44, 58)
            tw = bug_w - cw - pw - 16
            team_bar = self._draw_text_box(
                f"{t_away} {s_away}   {t_home} {s_home}",
                tw,
                bug_h - 2,
                theme,
                font_path,
            )
            frame[by + 1 : by + bug_h - 1, bx + 4 : bx + 4 + tw] = cv2.resize(
                team_bar, (tw, bug_h - 2)
            )

            if clock_above_period:
                # clock left of period
                c_rect = (bx + 8 + tw, by + 2, cw, bug_h - 4)
                p_rect = (bx + 12 + tw + cw, by + 2, pw, bug_h - 4)
            else:
                # period left of clock
                p_rect = (bx + 8 + tw, by + 2, pw, bug_h - 4)
                c_rect = (bx + 12 + tw + pw, by + 2, cw, bug_h - 4)
            c_img = self._draw_text_box(
                clock_str,
                c_rect[2],
                c_rect[3],
                theme,
                font_path,
                horiz_scale=horiz_scale,
            )
            p_img = self._draw_text_box(
                period_str,
                p_rect[2],
                p_rect[3],
                theme,
                font_path,
                superscript=sup,
                horiz_scale=horiz_scale,
            )
            frame[
                c_rect[1] : c_rect[1] + c_rect[3], c_rect[0] : c_rect[0] + c_rect[2]
            ] = cv2.resize(c_img, (c_rect[2], c_rect[3]))
            frame[
                p_rect[1] : p_rect[1] + p_rect[3], p_rect[0] : p_rect[0] + p_rect[2]
            ] = cv2.resize(p_img, (p_rect[2], p_rect[3]))
            board_rect = [bx, by, bug_w, bug_h]

        # 45% of active scorebugs have an active POWER PLAY or 4 ON 4 timer attached below or beside!
        pen_rect = None
        if self.rng.random() < 0.45:
            pen_s = self.rng.randint(1, 120)
            pen_clock = (
                f"{pen_s // 60}:{pen_s % 60:02d}" if pen_s >= 60 else f":{pen_s:02d}"
            )
            pen_label = self.rng.choice(
                [f"{t_away} POWER PLAY", "POWER PLAY", "4 ON 4", "5 ON 3"]
            )
            if self.rng.random() < 0.72 and board_rect[1] + board_rect[3] + 28 < height:
                # Below board (like PIT, WSH, TSN 4-on-4)
                py = board_rect[1] + board_rect[3]
                ph = self.rng.randint(20, 26)
                pw_bar = board_rect[2]
                cv2.rectangle(
                    frame,
                    (board_rect[0], py),
                    (board_rect[0] + pw_bar, py + ph),
                    acc_bgr,
                    -1,
                )
                lbl_w = pw_bar - 56
                lbl_img = self._draw_text_box(
                    pen_label,
                    lbl_w,
                    ph,
                    (acc_rgb, bg_rgb, (255, 255, 255), (255, 255, 255)),
                    font_path,
                )
                pclk_img = self._draw_text_box(
                    pen_clock,
                    50,
                    ph,
                    (acc_rgb, bg_rgb, (255, 255, 255), (255, 255, 255)),
                    font_path,
                )
                frame[py : py + ph, board_rect[0] + 2 : board_rect[0] + 2 + lbl_w] = (
                    cv2.resize(lbl_img, (lbl_w, ph))
                )
                pen_rect = (board_rect[0] + pw_bar - 52, py, 50, ph)
                frame[
                    pen_rect[1] : pen_rect[1] + pen_rect[3],
                    pen_rect[0] : pen_rect[0] + pen_rect[2],
                ] = cv2.resize(pclk_img, (pen_rect[2], pen_rect[3]))
                board_rect[3] += ph
            elif board_rect[0] + board_rect[2] + 90 < width:
                # Right side pill (like TSN white POWER PLAY block)
                px = board_rect[0] + board_rect[2]
                pw_pill = 74
                ph_pill = board_rect[3]
                white_theme = ((242, 244, 248), acc_rgb, (20, 22, 26), (40, 44, 50))
                top_lbl = self._draw_text_box(
                    "PP", pw_pill, ph_pill // 2, white_theme, font_path
                )
                bot_clk = self._draw_text_box(
                    pen_clock, pw_pill, ph_pill - ph_pill // 2, white_theme, font_path
                )
                frame[
                    board_rect[1] : board_rect[1] + ph_pill // 2, px : px + pw_pill
                ] = cv2.resize(top_lbl, (pw_pill, ph_pill // 2))
                pen_rect = (
                    px,
                    board_rect[1] + ph_pill // 2,
                    pw_pill,
                    ph_pill - ph_pill // 2,
                )
                frame[
                    pen_rect[1] : pen_rect[1] + pen_rect[3],
                    pen_rect[0] : pen_rect[0] + pen_rect[2],
                ] = cv2.resize(bot_clk, (pen_rect[2], pen_rect[3]))
                board_rect[2] += pw_pill

        return {
            "image": frame,
            "boxes": {
                "board": tuple(board_rect),
                "clock": c_rect,
                "period": p_rect,
                "penalty": pen_rect,
            },
        }
