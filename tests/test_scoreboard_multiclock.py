"""Regression tests for the offline clock benchmark, without GPU or game files."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from scripts.multiclock import BOXES, GAMES, inputs, retry_periods, score, timestamps


class ClockBenchmarkTests(unittest.TestCase):
    def test_profiles_fit_source_and_splits_are_disjoint(self):
        sources = [key for key, _, _ in GAMES.values()]
        self.assertEqual(len(sources), len(set(sources)))
        layouts = {layout for _, layout, split in GAMES.values() if split == "train"}
        held_out = {layout for _, layout, split in GAMES.values() if split == "test"}
        self.assertTrue(held_out - layouts)
        self.assertTrue(held_out & layouts)
        for name in layouts | held_out:
            for x, y, w, h in BOXES[name]:
                self.assertTrue(0 <= x < x + w <= 1280)
                self.assertTrue(0 <= y < y + h <= 720)

    def test_pairs_are_in_time_then_clock_period_order(self):
        batch = inputs([np.full((10, 12, 3), i, np.uint8) for i in range(4)])
        self.assertEqual(batch.shape, (2, 2, 32, 96))
        self.assertEqual(batch[:, :, 0, 0].tolist(), [[0, 1], [2, 3]])

    def test_time_alignment_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ffmpeg.log"
            path.write_text("pts_time:1 pts_time:2")
            self.assertEqual(timestamps(path, 2).tolist(), [1.0, 2.0])
            with self.assertRaises(ValueError):
                timestamps(path, 3)
            path.write_text("pts_time:2 pts_time:2")
            with self.assertRaises(ValueError):
                timestamps(path, 2)

    def test_conflicts_missing_and_extra_are_separate(self):
        labels = np.array([[1199, 1], [120, 2], [-1, -1], [59.3, 3], [33, 3]])
        pred = np.array(
            [
                [1199, 1, 1, 1],
                [120, 3, 1, 1],
                [60, 2, 1, 1],
                [59, 3, 1, 0],
                [33, 3, 0.5, 1],
            ]
        )
        self.assertEqual(
            score(labels, pred, 0.99),
            dict(
                samples=5,
                teacher_valid=4,
                proposals=3,
                matches=1,
                conflicts=1,
                extra=1,
                missed=2,
            ),
        )

    def test_period_retry_keeps_only_consistent_high_scores(self):
        reader = Mock()
        images = [np.zeros((20, 40, 3), np.uint8)] * 2
        original = [("13:33", 0.999), ("1ST", 0.84)]
        for variants in [[("1ST", 0.89)] * 4, [("1ST", 0.95), ("2ND", 0.99)] * 2]:
            values = list(original)
            reader.recognize.return_value = variants
            retry_periods(reader, images, values)
            self.assertEqual(values, original)
        reader.recognize.return_value = [("IST", 0.96)] * 4
        retry_periods(reader, images, values)
        self.assertEqual(values, [original[0], ("IST", 0.96)])

    def test_period_retry_skips_weak_clocks_and_accepted_periods(self):
        reader = Mock()
        retry_periods(
            reader, [], [("13:33", 0.97), ("1ST", 0.87), ("13:32", 1), ("1ST", 0.9)]
        )
        reader.recognize.assert_not_called()
