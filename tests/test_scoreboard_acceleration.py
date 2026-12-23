import io
import unittest
from unittest.mock import Mock

import numpy as np

from studio.scoreboard.acceleration import RoleReader, frame_stream
from studio.scoreboard.auto_fields import AutoReader
from studio.scoreboard.field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS


class AccelerationTests(unittest.TestCase):
    def test_prefetch_preserves_order_and_partial_frame_for_validation(self):
        for depth in (0, 2):
            proc = Mock(stdout=io.BytesIO(b"abcdefg"))
            self.assertEqual(
                list(frame_stream(proc, 2, depth)), [b"ab", b"cd", b"ef", b"g"]
            )

    def test_prefetch_surfaces_pipe_errors(self):
        proc = Mock()
        proc.stdout.read.side_effect = OSError("decode")
        with self.assertRaisesRegex(OSError, "decode"):
            list(frame_stream(proc, 2, 2))

    def test_cache_respects_roles_and_bypasses_discovery(self):
        rec = Mock()
        rec.recognize.return_value = [("12:34", 1), ("1ST", 1)]
        reader = RoleReader(rec, cache=True)
        image = np.zeros((2, 2, 3), np.uint8)
        roles = [CLOCK_CHARACTERS, PERIOD_CHARACTERS, CLOCK_CHARACTERS]
        for _ in range(2):
            self.assertEqual(
                reader.recognize([image] * 3, roles),
                [("12:34", 1), ("1ST", 1), ("12:34", 1)],
            )
        self.assertEqual(rec.recognize.call_count, 1)
        reader.recognize([image])
        self.assertEqual(rec.recognize.call_count, 2)

    def test_stable_layout_only_defers_one_search(self):
        reader = AutoReader(Mock(), Mock(), adaptive=True)
        fields = [(0, 0, 2, 2), (2, 2, 2, 2)]
        reader.fields = fields
        reader.streak = 19
        reader.until_search = 1
        reader._known = Mock(return_value=((("12:34", 1), ("1ST", 1)), fields))
        reader._search = Mock(return_value=None)
        reader.read(None)
        reader._search.assert_not_called()
        for _ in range(18):
            reader.read(None)
        reader._search.assert_called_once()

    def test_prefetch_cancels_blocked_writer_on_early_exit(self):
        proc = Mock(stdout=io.BytesIO(b"abcdefgh"))
        proc.poll.return_value = None
        frames = frame_stream(proc, 1, 1)
        self.assertEqual(next(frames), b"a")
        frames.close()
        proc.kill.assert_called_once()

    def test_compact_probabilities_keep_blank_and_aliases(self):
        from studio.scoreboard.ppocr_engine import Recognizer, SMALL, class_groups

        chars = ["", "1", "x", "\uff11", ":", "T", "Z"]
        ids = {0}
        for role in (CLOCK_CHARACTERS, PERIOD_CHARACTERS):
            ids.update(class_groups(chars, role).columns)
        ids = sorted(ids)
        self.assertEqual(ids, [0, 1, 3, 4, 5])
        probs = np.array([[0.1, 0.25, 0.3, 0.2, 0.05, 0.05, 0.05]], dtype=np.float32)
        for role in (CLOCK_CHARACTERS, PERIOD_CHARACTERS):
            original = Recognizer(SMALL).decode(probs, chars, role)
            filtered = Recognizer(SMALL).decode(
                probs[:, ids], [chars[i] for i in ids], role
            )
            self.assertEqual(original, filtered)
            self.assertAlmostEqual(original[1], 0.45)
