import json
import unittest
from unittest.mock import Mock, patch

from studio.scoreboard.league import league_timeline
from studio.scoreboard.flo import import_replay


class LeagueTests(unittest.TestCase):
    def setUp(self):
        details = dict(
            period=dict(id="1"),
            time="4:53",
            homeWin="0",
            visitingPlayer=dict(id=13, jerseyNumber=7),
            homePlayer=dict(id=14),
        )
        self.data = dict(
            league="ohl",
            game_id=7,
            flo_event_id="123",
            home=dict(id=1, abbrev="H"),
            away=dict(id=2, abbrev="A"),
            events=[
                dict(event="goal", details={**details, "scoredBy": dict(id=13)}),
                dict(event="faceoff", details=details),
            ],
        )
        self.rows = [
            dict(valid=True, period=1, clock_seconds=908 - i, video_seconds=i)
            for i in range(3)
        ]

    def test_elapsed_to_countdown_and_winner(self):
        for league in ["ahl", "ohl", "qmjhl", "whl"]:
            result = league_timeline(
                self.rows, dict(self.data, league=league), league, 7
            )
            goal, draw = result["events"]
            self.assertEqual(goal["record"]["time_remaining"], "15:07")
            self.assertEqual(goal["occurrences"], [[0.0, 2.0]])
            self.assertEqual(draw["record"]["winningPlayerId"], 13)
            self.assertEqual(draw["record"]["eventOwnerTeamId"], 2)

    def test_unsupported_clock_does_not_invent_timestamp(self):
        for d in [
            dict(time="4:60", period=dict(id="1")),
            dict(time="4:53", period=dict(id="4")),
        ]:
            self.data["events"][0]["details"] = d
            self.assertEqual(
                league_timeline(self.rows, self.data, "ohl", 7)["events"][0]["status"],
                "unmatched",
            )
        with self.assertRaises(ValueError):
            league_timeline([], self.data, "ahl", 7)

    def test_repeat_is_ambiguous(self):
        rows = self.rows + [
            dict(r, video_seconds=r["video_seconds"] + 30) for r in self.rows
        ]
        self.assertEqual(
            league_timeline(rows, self.data, "ohl", 7)["events"][0]["status"],
            "ambiguous",
        )

    @patch("studio.scoreboard.flo.subprocess.check_output", return_value=b"60.0")
    @patch("studio.scoreboard.flo.subprocess.run")
    def test_media_bound_to_log(self, run, probe):
        bucket, blob = Mock(), Mock()
        blob.name = "scoreboard/sources/5100/game/id-flo-44.mp4.flo.json"
        data = dict(
            id="44",
            eventId="123",
            playlist="https://d17cyqyz9yhmep.cloudfront.net/us-east-1/streams/1/playlist_2000_62000.m3u8",
        )
        metadata = dict(flovideoid="44", filmleague="ohl", nhlgameid="7")
        bucket.blob.return_value.exists.return_value = False
        bucket.blob.return_value.download_as_text.return_value = json.dumps(self.data)
        for entry in [
            dict(data, eventId="456"),
            dict(data, playlist="https://example.com"),
        ]:
            blob.download_as_text.return_value = json.dumps(entry)
            with self.assertRaises(ValueError):
                import_replay(bucket, blob, metadata)
        run.assert_not_called()
        blob.download_as_text.return_value = json.dumps(data)
        import_replay(bucket, blob, metadata)
        run.assert_called_once()
        probe.return_value = b"15.0"
        with self.assertRaises(ValueError):
            import_replay(bucket, blob, metadata)
        bucket.blob.return_value.upload_from_filename.assert_called_once()
        self.assertEqual(
            bucket.blob.return_value.upload_from_filename.call_args.kwargs[
                "if_generation_match"
            ],
            0,
        )
