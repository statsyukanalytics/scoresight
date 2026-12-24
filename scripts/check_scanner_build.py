"""Scan known games with a scanner build, and switch the live scanner to it only if they all read right.

    python scripts/check_scanner_build.py <image tag>            # scan and report
    python scripts/check_scanner_build.py <image tag> --switch   # and switch if every game passes
    python scripts/check_scanner_build.py --live                 # score the results on the site now

Results go to scoreboard/test-runs/, never to a game. Clock readings in known_games.json were read off
the video by eye. Uses your gcloud login; one T4 job a game, about 15 minutes.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT, REGION, BUCKET = "statsyuk-external", "us-central1", "statsyuk-nhl-scans"
IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT}/nhl/scoreboard-ocr"
SCOPE = [f"--project={PROJECT}", f"--location={REGION}"]
MIN_READ = 0.85  # share of the known clock readings the scan must have
PERIODS = {"1ST": 1, "2ND": 2, "3RD": 3, "OT": 4}


def gcloud(*args, check=True):
    done = subprocess.run(["gcloud", *args], capture_output=True, text=True)
    if check and done.returncode:
        raise SystemExit(done.stderr.strip()[-600:])
    return done.stdout.strip()


def seconds(clock):
    minutes, _, rest = clock.rpartition(":")
    return 60 * int(minutes or 0) + float(rest)


def score(game, timeline):
    """(passed, linked, plays, read, wrong) for one scan, on the repaired clock the site links plays with.

    A clock within 3 s of the known one is right.
    """
    result = json.loads(timeline)
    rows = [
        (at, i["period"], (1200 if i["period"] < 4 else 300) - gone)
        for i in result["clock_intervals"]
        for at, gone in zip(i["video"], i["elapsed"])
    ]
    read, wrong = 0, []
    for at, known in game["clock"]:
        clock, period = known.split()
        near = min((r for r in rows if abs(r[0] - at) <= 2), key=lambda r: abs(r[0] - at), default=None)
        if near is None:
            continue
        if near[1] == PERIODS[period] and abs(near[2] - seconds(clock)) <= 3:
            read += 1
        else:
            wrong.append(f"{int(at) // 60}:{int(at) % 60:02} shows {known}, read {int(near[2]) // 60}:{int(near[2]) % 60:02} P{near[1]}")
    events = result["coverage"]["events"]
    linked, plays = events["candidate"], sum(events.values())
    passed = not wrong and read >= MIN_READ * len(game["clock"]) and linked / plays >= game["min_linked"]
    return passed, linked, plays, read, wrong


def job(image, game, prefix):
    task = {
        "maxRunDuration": "5400s",
        "maxRetryCount": 0,
        "runnables": [{"container": {"imageUri": image, "entrypoint": "python", "commands": ["-m", "studio.scoreboard.test_run"]}}],
        "environment": {"variables": {
            "TEST_SOURCE": game["source"], "TEST_PREFIX": prefix, "VIDEO_BUCKET": BUCKET,
            "SCORESIGHT_DEVICE": "cuda", "SCORESIGHT_ENGINE": "dedicated",
            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,video",
            "OCR_DATABASE_SECRET": f"projects/{PROJECT}/secrets/nhl-scoreboard-database-url/versions/1",
        }},
    }
    policy = {
        "machineType": "n1-standard-4", "provisioningModel": "STANDARD",
        "accelerators": [{"type": "nvidia-tesla-t4", "count": 1}], "bootDisk": {"sizeGb": 50, "type": "pd-balanced"},
    }
    network = {"noExternalIpAddress": True, "network": f"projects/{PROJECT}/global/networks/default",
               "subnetwork": f"projects/{PROJECT}/regions/{REGION}/subnetworks/default"}
    return {
        "taskGroups": [{"taskCount": 1, "taskSpec": task}],
        "allocationPolicy": {"instances": [{"policy": policy, "installGpuDrivers": True}],
                             "network": {"networkInterfaces": [network]},
                             "serviceAccount": {"email": f"scoreboard-ocr@{PROJECT}.iam.gserviceaccount.com"}},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def scan(image, name, games):
    """Run every game at once and return {game id: result folder}, None where the scan failed."""
    run = re.sub(r"[^a-z0-9]+", "-", name.lower())[:30].strip("-") + time.strftime("-%m%d%H%M")
    jobs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for game in games:
            path = Path(tmp) / f"{game['id']}.json"
            path.write_text(json.dumps(job(image, game, f"scoreboard/test-runs/{run}/{game['id']}")))
            jobs[game["id"]] = f"check-{run}-{game['id']}"
            gcloud("batch", "jobs", "submit", jobs[game["id"]], *SCOPE, f"--config={path}")
    print(f"Scanning {len(jobs)} games into scoreboard/test-runs/{run}/", flush=True)
    state, told = {}, None
    while len([s for s in state.values() if s in ("SUCCEEDED", "FAILED")]) < len(jobs):
        time.sleep(20)
        with ThreadPoolExecutor(12) as pool:
            found = pool.map(lambda n: gcloud("batch", "jobs", "describe", n, *SCOPE, "--format=value(status.state)", check=False), jobs.values())
        state = dict(zip(jobs, found))
        line = ", ".join(f"{list(state.values()).count(s)} {s.lower()}" for s in sorted(set(state.values())) if s)
        if line != told:
            print(time.strftime("%H:%M"), line, flush=True)
            told = line
    return {g: f"gs://{BUCKET}/scoreboard/test-runs/{run}/{g}/" if s == "SUCCEEDED" else None for g, s in state.items()}


def live_folder(game):
    meta = json.loads(gcloud("storage", "objects", "describe", f"gs://{BUCKET}/{game['source']}", "--format=json"))
    return (meta.get("custom_fields") or {}).get("nhltimeline", "").removesuffix("nhl-timeline.json") or None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", nargs="?")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    if bool(args.tag) == args.live or (args.live and args.switch):
        parser.error("Give an image tag, or --live on its own")
    games = json.loads(Path(__file__).with_name("known_games.json").read_text())
    if args.live:
        with ThreadPoolExecutor(12) as pool:
            folders = dict(zip((g["id"] for g in games), pool.map(live_folder, games)))
    else:
        digest = gcloud("artifacts", "docker", "images", "describe", f"{IMAGE}:{args.tag}", f"--project={PROJECT}", "--format=value(image_summary.digest)")
        folders = scan(f"{IMAGE}@{digest}", args.tag, games)

    def result(game):
        folder = folders[game["id"]]
        return folder and score(game, gcloud("storage", "cat", folder + "nhl-timeline.json"))

    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(result, games))
    for game, res in zip(games, results):
        if res is None:
            print(f"NO SCAN  {game['name']} ({game['board']}): the scan failed, so this build is not checked on it")
            continue
        passed, linked, plays, read, wrong = res
        print(f"{'PASS' if passed else 'FAIL':7}  {game['name']} ({game['board']}): {linked} of {plays} plays linked "
              f"(needs {game['min_linked']:.0%}), {read} of {len(game['clock'])} known clocks right, {len(wrong)} wrong")
        for line in wrong[:4]:
            print("            at", line)
    if not all(res and res[0] for res in results):
        print("Not every game passed." + ("" if args.live else " The live scanner was not changed."))
        return 1
    print("Every game passed.")
    if args.switch:
        gcloud("run", "services", "update", "scoreboard-ocr", f"--project={PROJECT}", f"--region={REGION}", "--update-env-vars", f"OCR_WORKER_IMAGE={IMAGE}@{digest}")
        print(f"The live scanner now runs {args.tag}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
