"""The scanner build check: what it takes for a known game to pass."""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_scanner_build", ROOT / "scripts/check_scanner_build.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def timeline(clocks, linked=80, plays=100):
    return json.dumps({
        "clock_intervals": [{"period": p, "video": [at, at + 0.5], "elapsed": [1200 - c, 1200 - c]} for at, p, c in clocks],
        "coverage": {"events": {"candidate": linked, "ambiguous": plays - linked, "unmatched": 0}},
    })


class BuildCheckTests(unittest.TestCase):
    game = {"min_linked": 0.7, "clock": [[100.0, "12:45 1ST"], [900.0, "7:39 1ST"], [2000.0, ":57.2 2ND"]]}

    def test_right_clocks_pass(self):
        passed, linked, plays, read, wrong = check.score(self.game, timeline([(100, 1, 765), (900, 1, 459), (2000, 2, 57)]))
        self.assertTrue(passed)
        self.assertEqual((linked, plays, read, wrong), (80, 100, 3, []))

    def test_a_false_leading_one_fails_even_when_enough_plays_link(self):
        passed, *_, wrong = check.score(self.game, timeline([(100, 1, 765), (900, 1, 1059), (2000, 2, 57)]))
        self.assertFalse(passed)
        self.assertEqual(wrong, ["15:00 shows 7:39 1ST, read 17:39 P1"])

    def test_missing_clocks_or_too_few_plays_fail(self):
        self.assertFalse(check.score(self.game, timeline([(100, 1, 765)]))[0])
        self.assertFalse(check.score(self.game, timeline([(100, 1, 765), (900, 1, 459), (2000, 2, 57)], linked=60))[0])

    def test_a_short_scan_is_scored_on_clocks_alone(self):
        right = {"clock": [[100, 1, 765], [900, 1, 459], [2000, 2, 57]]}
        self.assertEqual(check.score_short(self.game, json.dumps(right)), (True, None, None, 3, []))
        self.assertFalse(check.score_short(self.game, json.dumps({"clock": right["clock"][:1]}))[0])
        self.assertFalse(check.score_short(self.game, json.dumps({"clock": [[100, 1, 765], [900, 1, 1059], [2000, 2, 57]]}))[0])

    def test_a_short_scan_keeps_only_the_video_around_the_known_clocks(self):
        spec = importlib.util.spec_from_file_location("short_scan", ROOT / "scripts/short_scan.py")
        short = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(short)
        segments = [(at, 6.0, f"{at}.ts") for at in range(0, 3000, 6)]
        kept = [s[0] for s in short.keep(segments, [100.0, 900.0])]
        self.assertEqual((kept[0], kept[-1], len(kept)), (84, 912, 12))

    def test_known_games_are_well_formed(self):
        games = json.loads((ROOT / "scripts/known_games.json").read_text())
        for game in games:
            self.assertTrue(game["source"].startswith("scoreboard/sources/") and game["id"] in game["source"])
            for _, known in game["clock"]:
                clock, period = known.split()
                self.assertIn(period, check.PERIODS)
                self.assertLessEqual(check.seconds(clock), 1200)
