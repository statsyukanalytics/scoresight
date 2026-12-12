"""Materialize a provisioned Flo replay once, then let normal MP4 finalization start OCR."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from google.api_core.exceptions import PreconditionFailed


def import_replay(bucket, blob, metadata):
    name = blob.name.removesuffix(".flo.json")
    video_id = metadata["flovideoid"]
    if not (
        name.startswith("scoreboard/sources/5100/")
        and re.fullmatch(r"\d+", video_id)
        and name.endswith(f"-flo-{video_id}.mp4")
    ):
        raise ValueError("Invalid Flo source name")
    entry = json.loads(blob.download_as_text())
    log = json.loads(bucket.blob(name + ".events.json").download_as_text())
    if (
        entry["id"] != video_id
        or entry["eventId"] != log["flo_event_id"]
        or metadata["filmleague"] != log["league"]
        or metadata["nhlgameid"] != str(log["game_id"])
    ):
        raise ValueError("Flo replay does not match the Game Center log")
    playlist = entry["playlist"]
    if not re.fullmatch(
        r"https://d17cyqyz9yhmep\.cloudfront\.net/us-east-1/streams/\d+/playlist_\d+_\d+\.m3u8",
        playlist,
    ):
        raise ValueError("Unrecognized Flo playlist")
    target = bucket.blob(name)
    if target.exists():
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-protocol_whitelist",
                "https,tls,tcp",
                "-rw_timeout",
                "30000000",
                "-i",
                playlist,
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
            timeout=4800,
        )
        # A truncated playlist can still produce a playable MP4.
        start, end = map(int, re.search(r"playlist_(\d+)_(\d+)", playlist).groups())
        duration = float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                timeout=60,
            )
        )
        if not 0 < duration or abs(duration - (end - start) / 1000) > 30:
            raise ValueError("Flo import duration differs from the selected replay")
        target.metadata = metadata
        try:
            target.upload_from_filename(
                str(path), content_type="video/mp4", if_generation_match=0
            )
        except PreconditionFailed:
            pass  # Another delivery created this exact immutable source first.
