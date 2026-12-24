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

    def test_known_games_are_well_formed(self):
        games = json.loads((ROOT / "scripts/known_games.json").read_text())
        for game in games:
            self.assertTrue(game["source"].startswith("scoreboard/sources/") and game["id"] in game["source"])
            for _, known in game["clock"]:
                clock, period = known.split()
                self.assertIn(period, check.PERIODS)
                self.assertLessEqual(check.seconds(clock), 1200)
