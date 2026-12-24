"""Unit and regression tests for dedicated scoreboard layout detection and CRNN-CTC OCR."""

import os
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import torch

from studio.scoreboard.dedicated_ocr import (
    CLOCK_VOCAB,
    PERIOD_VOCAB,
    DedicatedScoreboardOcr,
    ScoreboardOcrNet,
    apply_temporal_consistency,
    decode_ctc_batch,
    period_text_to_class,
    prepare_crop,
)
from studio.scoreboard.fast_layout import (
    FastLayoutDetector,
    LayoutBox,
    ScoreboardLayoutNet,
    build_edge_profile,
    decode_layout_batch,
    discover_layout_from_frames,
    generate_candidate_pairs,
    select_video_decode_command,
    track_jitter_offset,
)
from studio.scoreboard.field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS
from studio.scoreboard.readings import parse_reading
from studio.scoreboard.synthetic_broadcast import BroadcastSynthesizer


class DedicatedScoreboardTests(unittest.TestCase):
    def test_synthetic_generator_covers_formats_and_scales_layouts(self):
        syn = BroadcastSynthesizer(seed=7)
        seen_frac = False
        seen_ot = False
        for _ in range(80):
            pos = syn.generate_ocr_pair(positive=True)
            sec, per, ok = parse_reading(
                pos["clock_text"], pos["period_text"], 1.0, 0.9
            )
            self.assertTrue(
                ok,
                f"Unparseable synthetic pair: {pos['clock_text']} / {pos['period_text']}",
            )
            self.assertAlmostEqual(sec, pos["seconds"], places=1)
            self.assertEqual(per, pos["period"])
            if sec < 60 and sec % 1 != 0:
                seen_frac = True
            if per >= 4:
                seen_ot = True
        self.assertTrue(seen_frac)
        self.assertTrue(seen_ot)

        neg = syn.generate_ocr_pair(positive=False)
        self.assertEqual(neg["valid"], 0)

        for w, h in ((1280, 720), (640, 360)):
            lf = syn.generate_layout_frame(w, h)
            self.assertEqual(lf["image"].shape, (h, w, 3))
            for rect in lf["boxes"].values():
                if rect is not None:
                    x, y, bw, bh = rect
                    self.assertTrue(0 <= x < x + bw <= w)
                    self.assertTrue(0 <= y < y + bh <= h)

    def test_prepare_crop_replicates_border_without_black_padding(self):
        patch = np.full((24, 48, 3), 180, dtype=np.uint8)
        out = prepare_crop(patch, preserve_aspect=True)
        self.assertEqual(out.shape, (3, 32, 96))
        # Uniform non-black input should remain uniform 180 across letterbox borders (no zero bars)
        self.assertTrue(np.all(out == 180))

        empty = prepare_crop(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertEqual(empty.shape, (3, 32, 96))

    def test_ocr_net_forward_and_ctc_greedy_decode(self):
        net = ScoreboardOcrNet().eval()
        c_in = torch.full((2, 3, 32, 96), 0.5)
        p_in = torch.full((2, 3, 32, 96), 0.5)
        c_ctc, p_ctc, p_cls, c_val, j_val = net(c_in, p_in)
        self.assertEqual(c_ctc.shape, (2, 24, len(CLOCK_VOCAB)))
        self.assertEqual(p_ctc.shape, (2, 24, len(PERIOD_VOCAB)))
        self.assertEqual(p_cls.shape, (2, 8))
        self.assertEqual(c_val.shape, (2,))
        self.assertEqual(j_val.shape, (2,))

        # Construct synthetic probability sequence for "11:04" (with blank between repeated '1's)
        probs = np.zeros((1, 8, len(CLOCK_VOCAB)), dtype=np.float32)
        seq = [2, 2, 0, 2, 11, 1, 5, 0]  # '1','1',blank,'1',':','0','4',blank
        for t, cid in enumerate(seq):
            probs[0, t, cid] = 0.98
            probs[0, t, (cid + 1) % len(CLOCK_VOCAB)] = 0.02
        decoded = decode_ctc_batch(probs, CLOCK_VOCAB)
        self.assertEqual(decoded[0][0], "11:04")
        self.assertAlmostEqual(decoded[0][1], 0.98, places=5)
        self.assertEqual(period_text_to_class("1ST"), 1)
        self.assertEqual(period_text_to_class("IST"), 1)
        self.assertEqual(period_text_to_class("2OT"), 5)
        self.assertEqual(period_text_to_class("SO"), 7)

    def test_hybrid_routing_skips_fallback_on_confident_blanks_and_positives(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "dummy_ocr.pt"
            net = ScoreboardOcrNet().eval()
            torch.save({"model_state_dict": net.state_dict()}, ckpt)

            fallback = Mock()
            fallback.recognize.return_value = [("9:45", 0.99), ("2ND", 0.95)]
            engine = DedicatedScoreboardOcr(ckpt, device="cpu", fallback=fallback)

            # Stub _forward_tensors to test routing deterministically:
            # Pair 0: confident positive -> direct
            # Pair 1: confident blank -> direct abstention (no fallback!)
            # Pair 2: uncertain -> routed to PP-OCR fallback
            from studio.scoreboard.dedicated_ocr import PairPrediction

            engine._forward_tensors = Mock(
                return_value=[
                    PairPrediction("14:20", "1ST", 860.0, 1, 0.97, 0.98, True, False),
                    PairPrediction("", "", -1.0, -1, 0.99, 0.005, False, True),
                    PairPrediction("9:45", "", -1.0, -1, 0.0, 0.55, False, False),
                ]
            )
            crops = [np.zeros((20, 50, 3), np.uint8) for _ in range(6)]
            roles = [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * 3
            res = engine.recognize(crops, roles)

            self.assertEqual(res[0], ("14:20", 0.97))
            self.assertEqual(res[1], ("1ST", 0.97))
            self.assertEqual(res[2], ("", 0.0))
            self.assertEqual(res[3], ("", 0.0))
            self.assertEqual(res[4], ("9:45", 0.99))
            self.assertEqual(res[5], ("2ND", 0.95))
            self.assertEqual(engine.accepted_positive, 1)
            self.assertEqual(engine.accepted_blank, 1)
            self.assertEqual(engine.fallback_pairs, 1)
            self.assertEqual(len(fallback.recognize.call_args.args[0]), 2)

    def test_temporal_consistency_rejects_isolated_blip_without_fabricating(self):
        pts = np.array([10.0, 10.5, 11.0, 11.5, 12.0, 12.5])
        # Frame 1 (10.5s) has a borderline-confidence penalty-clock jump (95s instead of ~599.5s)
        # Frames 3..5 jump to a genuine multi-frame replay at 820s -> must NOT be suppressed!
        readings = np.array(
            [
                [600.0, 2.0],
                [95.0, 2.0],
                [599.0, 2.0],
                [820.0, 1.0],
                [819.0, 1.0],
                [819.0, 1.0],
            ]
        )
        confs = np.array([0.998, 0.93, 0.998, 0.95, 0.996, 0.997])
        cleaned, flagged = apply_temporal_consistency(readings, confs, pts)

        self.assertTrue(flagged[1])
        # Frame 1 must become (-1, -1) abstention, NEVER an invented/interpolated 599.5 value!
        self.assertEqual(cleaned[1].tolist(), [-1.0, -1.0])
        # Genuine multi-frame replay frames 3..5 remain completely intact
        self.assertFalse(any(flagged[3:]))
        np.testing.assert_array_equal(cleaned[3:], readings[3:])

    def test_layout_discovery_excludes_penalty_timers_and_adds_companions(self):
        net = ScoreboardLayoutNet().eval()
        hm, wh, off = net(torch.zeros((1, 3, 360, 640)))
        self.assertEqual(hm.shape, (1, 4, 90, 160))
        decoded = decode_layout_batch(hm, wh, off, 1280, 720, min_score=0.99)
        self.assertEqual(decoded, [[]])

        # Lone clock box + penalty box -> penalty excluded from clocks, companion periods generated
        boxes = [
            LayoutBox("clock", (100, 60, 64, 28), 0.85),
            LayoutBox("clock", (240, 110, 50, 22), 0.70),
            LayoutBox("penalty", (238, 108, 54, 24), 0.80),
        ]
        pairs, pen_rects = generate_candidate_pairs(boxes, 1280, 720)
        self.assertEqual(len(pen_rects), 1)
        self.assertTrue(len(pairs) >= 2)
        self.assertTrue(all(c[0] == 100 for c, _ in pairs))

        # Same-frame competition: game clock (14:20) vs secondary minor penalty clock (1:30)
        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        fast_det = Mock()
        fast_det.detect_many.return_value = [
            [
                LayoutBox("clock", (100, 60, 64, 28), 0.9),
                LayoutBox("period", (106, 90, 48, 24), 0.9),
                LayoutBox("clock", (300, 60, 64, 28), 0.85),
                LayoutBox("period", (306, 90, 48, 24), 0.85),
            ]
        ] * 3

        def fake_recognize(crops, roles):
            out = []
            for i in range(0, len(crops), 2):
                is_game = int(crops[i][5, 5, 0]) == 200
                out.extend(
                    [("14:20", 0.99), ("2ND", 0.98)]
                    if is_game
                    else [("1:30", 0.99), ("2ND", 0.98)]
                )
            return out

        frame[60:88, 100:164] = 200
        frame[60:88, 300:364] = 90
        ocr_mock = Mock()
        ocr_mock.recognize.side_effect = fake_recognize
        probed = [(100.0, frame), (500.0, frame), (900.0, frame)]
        found = discover_layout_from_frames(probed, ocr_mock, fast_detector=fast_det)
        self.assertIsNotNone(found)
        # Winning primary clock must be the >5:00 game clock at x~100, NOT the 1:30 penalty box at x~300
        self.assertLess(abs(found.primary[0][0] - 100), 10)

        dx, dy, has_c = track_jitter_offset(np.zeros((60, 120, 3), np.uint8), None)
        self.assertFalse(has_c)

    def test_builtin_layout_beats_a_wide_box_that_reads_a_false_leading_one(self):
        from studio.scoreboard.fast_layout import _settle_same_clock

        def cluster(clock, seconds, builtin=False):
            hits = [(clock, (620, 32, 48, 19), float(s), 1, 0.95, 0.0, i) for i, s in enumerate(seconds)]
            return {"c_rep": clock, "p_rep": (620, 32, 48, 19), "hits": hits, "builtin": builtin}

        probed = [(t, None) for t in (100.0, 500.0, 900.0, 1300.0)]
        wide, tight = (602, 53, 76, 25), (612, 52, 58, 24)
        # 12:45, 10:32, then 7:39 and 4:57 read as 17:39 and 14:57.
        misread = cluster(wide, [765, 632, 1059, 897])
        clusters = [misread, cluster(tight, [765, 632, 459, 297], builtin=True)]
        self.assertEqual(_settle_same_clock(clusters, probed)["c_rep"], tight)
        self.assertEqual([cl["c_rep"] for cl in clusters], [tight])
        # A wide box not caught misreading still goes when it reads nothing the built-in one misses.
        some = cluster(wide, [765, 632])
        clusters = [cluster(tight, [765, 632, 459, 297], builtin=True), some]
        _settle_same_clock(clusters, probed)
        self.assertEqual([cl["c_rep"] for cl in clusters], [tight])
        clusters = [cluster(wide, [765, 632, 459, 297]), cluster(tight, [765, 632, 459, 297], builtin=True)]
        self.assertEqual(_settle_same_clock(clusters, probed)["c_rep"], tight)
        self.assertEqual(len(clusters), 1)
        # It stays when it reads frames the built-in one can't, as on Vegas's board.
        clusters = [cluster(wide, [765, 632, 459]), cluster(tight, [765, 632, 459, 297], builtin=True)]
        clusters[1]["hits"] = clusters[1]["hits"][2:]
        self.assertEqual(_settle_same_clock(clusters, probed)["c_rep"], wide)
        self.assertEqual(len(clusters), 2)
        # A built-in box that cuts the 1 off 12:45 and 10:32 must not win.
        right = cluster(wide, [765, 632, 459, 297])
        clipped = cluster(tight, [165, 32, 459, 297], builtin=True)
        self.assertEqual(_settle_same_clock([right, clipped], probed)["c_rep"], wide)

    def test_period_box_called_a_penalty_timer_still_pairs_with_the_clock(self):
        # Sportsnet's 1ST box under the clock, as the detector scored it on a real frame.
        clock, period = (304, 47, 61, 30), (314, 77, 50, 24)
        boxes = [
            LayoutBox("penalty", period, 0.42),
            LayoutBox("clock", clock, 0.41),
            LayoutBox("period", period, 0.20),
        ]
        pairs, _ = generate_candidate_pairs(boxes, 1280, 720)
        self.assertIn((clock, period), pairs)

    def test_frame_by_frame_search_lets_go_of_a_spot_that_stops_reading(self):
        from studio.scoreboard.extract import _DedicatedStreamAutoReader

        graphic, board = (900, 600, 60, 30), (300, 50, 60, 30)
        below = lambda c: (c[0] + 6, c[1] + 32, 48, 24)

        def frame(spot):
            f = np.zeros((720, 1280, 3), np.uint8)
            for x, y, w, h in (spot, below(spot)):
                f[y : y + h, x : x + w] = 200
            return f

        # A pre-game graphic reads like a clock for 5 frames, then only the board does.
        frames = [frame(graphic)] * 5 + [frame(board)] * 60
        det = Mock()
        det.detect_many.side_effect = lambda fs, min_score: [
            [LayoutBox("clock", s, 0.9), LayoutBox("period", below(s), 0.9)]
            for s in (graphic if int(f[605, 905, 0]) else board for f in fs)
        ]
        ocr = Mock()
        ocr.recognize.side_effect = lambda crops, roles: [
            (("12:00", 0.99) if i % 2 == 0 else ("1ST", 0.99)) if crop.mean() > 100 else ("", 0.0)
            for i, crop in enumerate(crops)
        ]
        reader = _DedicatedStreamAutoReader(det, ocr, 0.82)
        out = []
        for i in range(0, len(frames), 16):
            out += reader.read_many(frames[i : i + 16])
        self.assertEqual(out[0][1][0], graphic)
        self.assertEqual(out[-1][1][0], board)

    def test_pure_onnx_default_models_run_dynamic_batches_without_pytorch(self):
        syn = BroadcastSynthesizer(seed=42)
        pair_samples = [syn.generate_ocr_pair(positive=(i % 2 == 0)) for i in range(17)]
        frame_samples = [syn.generate_layout_frame(640, 360)["image"] for _ in range(5)]

        # Block `import torch` completely to simulate the slim T4 Batch container
        with (
            patch.dict(os.environ, {"SCORESIGHT_DEVICE": "cpu"}),
            patch.dict(sys.modules, {"torch": None}),
        ):
            ocr = DedicatedScoreboardOcr()
            det = FastLayoutDetector()
            self.assertIsNotNone(ocr._session)
            self.assertIsNotNone(det._session)

            for bsz in (1, 5, 17):
                crops = []
                for s in pair_samples[:bsz]:
                    crops.extend([s["clock_img"], s["period_img"]])
                res = ocr.recognize(crops, [CLOCK_CHARACTERS, PERIOD_CHARACTERS] * bsz)
                self.assertEqual(len(res), 2 * bsz)

            boxes_batch = det.detect_many(frame_samples[:3], min_score=0.20)
            self.assertEqual(len(boxes_batch), 3)

    def test_separable_edge_tracker_and_nvdec_fallback(self):
        base = np.full((80, 160, 3), 25, dtype=np.uint8)
        base[24:52, 36:110] = 220
        base[30:46, 55:65] = 40
        prof = build_edge_profile(base, max_shift=2)
        self.assertIsNotNone(prof)

        shifted = np.roll(np.roll(base, 2, axis=1), -1, axis=0)
        dx, dy, has_c = track_jitter_offset(
            shifted, prof, max_shift=2, local_boxes=[(30, 20, 90, 36)]
        )
        self.assertTrue(has_c)
        self.assertEqual((dx, dy), (2, -1))

        blank = np.full((80, 160, 3), 25, dtype=np.uint8)
        _, _, blank_c = track_jitter_offset(
            blank, prof, max_shift=2, local_boxes=[(30, 20, 90, 36)]
        )
        self.assertFalse(blank_c)

        with patch.dict(os.environ, {"SCORESIGHT_DEVICE": "cpu"}):
            cmd, mode = select_video_decode_command(
                "ffmpeg", "game.mp4", [], "h264", 1280, 720, (40, 20, 200, 80), 2.0
            )
            self.assertEqual(mode, "cpu_mt")
            self.assertIn("-threads", cmd)


if __name__ == "__main__":
    unittest.main()
