"""Runs inside the scanner image: scan only the video around each known clock reading, for several games.

The clock box is still picked from the whole game, exactly as a real scan picks it. Then only the video
around the known readings is downloaded and read. Sent to the job as text, so it works on any build.
"""
import csv
import dataclasses
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

AROUND = 15  # seconds read either side of a known clock


def keep(segments, times):
    return tuple(s for s in segments if any(s[0] <= at + AROUND and s[0] + s[1] >= at - AROUND for at in times))


def scan(replay_id, times, folder):
    from studio.scoreboard import extract, fast_layout, hls_stream
    from studio.scoreboard.clock_repair import repair

    first = []
    writer, command = hls_stream.HlsPipeWriter, fast_layout.select_video_decode_command

    def short_writer(playlist, stdin, **options):
        segments = keep(playlist.segments, times)
        first.append(segments[0][0])
        return writer(dataclasses.replace(playlist, segments=segments), stdin, **options)

    def real_times(*args, **options):
        cmd, mode = command(*args, **options)
        return [cmd[0], "-copyts", "-start_at_zero", *cmd[1:]], mode

    hls_stream.HlsPipeWriter, fast_layout.select_video_decode_command = short_writer, real_times
    os.environ["SCORESIGHT_LINKED_REPLAY"] = replay_id
    (folder / "video").write_bytes(b"linked")
    sys.argv = ["extract", "--video", str(folder / "video"), "--output", str(folder / "out")]
    try:
        extract.main()
    finally:
        hls_stream.HlsPipeWriter, fast_layout.select_video_decode_command = writer, command
    if not first:
        raise RuntimeError("the video was not read in parts")
    rows = list(csv.DictReader((folder / "out/observations.csv").open(newline="", encoding="utf8")))
    for row in rows:
        row["video_seconds"] = float(row["video_seconds"]) + first[0]
    rows, _ = repair(rows)
    config = json.loads((folder / "out/summary.json").read_text(encoding="utf8"))
    return {
        "clock": [[round(float(r["video_seconds"]), 1), int(float(r["period"])), float(r["clock_seconds"])] for r in rows if str(r["valid"]) == "True"],
        "wall_seconds": config["wall_seconds"], "samples": len(rows),
    }


def main():
    from google.cloud import storage

    bucket, prefix = storage.Client().bucket(os.environ["VIDEO_BUCKET"]), os.environ["TEST_PREFIX"].rstrip("/")
    if not prefix.startswith("scoreboard/test-runs/"):
        raise SystemExit("TEST_PREFIX must be under scoreboard/test-runs/")
    games = json.loads(os.environ["TEST_GAMES"])
    for game in games[int(os.environ.get("BATCH_TASK_INDEX", 0))::int(os.environ.get("BATCH_TASK_COUNT", 1))]:
        blob = bucket.blob(game["source"])
        blob.reload()
        for wait in (15, 45, 0):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    result = scan(blob.metadata["replayid"], game["times"], Path(tmp))
            except (Exception, SystemExit):
                result = {"error": traceback.format_exc()[-1500:]}
            # OK.ru's lookup fails now and then and works a moment later.
            if "Unable to extract" not in result.get("error", ""):
                break
            time.sleep(wait)
        bucket.blob(f"{prefix}/{game['id']}.json").upload_from_string(json.dumps(result), content_type="application/json")
        print(json.dumps({"game": game["id"], "samples": result.get("samples"), "error": result.get("error")}), flush=True)


if __name__ == "__main__":
    main()
