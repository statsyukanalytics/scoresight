"""Scan known games with a scanner build, and switch the live scanner to it only if they all read right.

    python scripts/check_scanner_build.py <image tag>            # short scans, about 10 minutes and $0.35
    python scripts/check_scanner_build.py <image tag> --switch   # and switch if every game passes
    python scripts/check_scanner_build.py <image tag> --full     # whole games, about 16 minutes and $3.40
    python scripts/check_scanner_build.py --live                 # score the results on the site now

A short scan picks the clock box from the whole game, then reads only the video around the known clocks.
It can't count plays linked, so use --full when a change goes beyond how the box is picked or read.

Results go to scoreboard/test-runs/, never to a game. Clock readings in known_games.json were read off
the video by eye. Uses your gcloud login.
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
MACHINES = 3  # for a short check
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
    """(passed, linked, plays, read, wrong) for a full scan, on the repaired clock the site links plays with."""
    result = json.loads(timeline)
    read, wrong = compare(game, [
        (at, i["period"], (1200 if i["period"] < 4 else 300) - gone)
        for i in result["clock_intervals"]
        for at, gone in zip(i["video"], i["elapsed"])
    ])
    events = result["coverage"]["events"]
    linked, plays = events["candidate"], sum(events.values())
    passed = not wrong and read >= MIN_READ * len(game["clock"]) and linked / plays >= game["min_linked"]
    return passed, linked, plays, read, wrong


def score_short(game, result):
    """The same for a short scan, which has no plays to count; None if it failed."""
    result = json.loads(result)
    if "error" in result:
        print(result["error"])
        return None
    read, wrong = compare(game, result["clock"])
    return not wrong and read >= MIN_READ * len(game["clock"]), None, None, read, wrong


def compare(game, rows):
    """How many known clocks the scan read right (within 3 s), and the ones it read wrong."""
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
    return read, wrong


def job(image, commands, variables, machines=1):
    task = {
        "maxRunDuration": "5400s",
        "maxRetryCount": 0,
        "runnables": [{"container": {"imageUri": image, "entrypoint": "python", "commands": commands}}],
        "environment": {"variables": {
            **variables, "VIDEO_BUCKET": BUCKET,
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
        "taskGroups": [{"taskCount": machines, "parallelism": machines, "taskSpec": task}],
        "allocationPolicy": {"instances": [{"policy": policy, "installGpuDrivers": True}],
                             "network": {"networkInterfaces": [network]},
                             "serviceAccount": {"email": f"scoreboard-ocr@{PROJECT}.iam.gserviceaccount.com"}},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def run_jobs(jobs):
    """Submit {name: job}, wait for all of them and return {name: state}."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in jobs.items():
            path = Path(tmp) / f"{name}.json"
            path.write_text(json.dumps(body))
            gcloud("batch", "jobs", "submit", name, *SCOPE, f"--config={path}")
    state, told = {}, None
    while len([s for s in state.values() if s in ("SUCCEEDED", "FAILED")]) < len(jobs):
        time.sleep(20)
        with ThreadPoolExecutor(12) as pool:
            found = pool.map(lambda n: gcloud("batch", "jobs", "describe", n, *SCOPE, "--format=value(status.state)", check=False), jobs)
        state = dict(zip(jobs, found))
        line = ", ".join(f"{list(state.values()).count(s)} {s.lower()}" for s in sorted(set(state.values())) if s)
        if line != told:
            print(time.strftime("%H:%M"), line, flush=True)
            told = line
    return state


def scan_full(image, run, games):
    """Scan whole games, one machine each, and return {game id: timeline file}, None where the scan failed."""
    prefix = f"scoreboard/test-runs/{run}"
    jobs = {f"check-{run}-{g['id']}": job(image, ["-m", "studio.scoreboard.test_run"], {"TEST_SOURCE": g["source"], "TEST_PREFIX": f"{prefix}/{g['id']}"}) for g in games}
    state = run_jobs(jobs)
    return {g["id"]: f"gs://{BUCKET}/{prefix}/{g['id']}/nhl-timeline.json" if state[f"check-{run}-{g['id']}"] == "SUCCEEDED" else None for g in games}


def scan_short(image, run, games):
    """Scan only the video around each known clock, a few games to a machine."""
    prefix = f"scoreboard/test-runs/{run}"
    # Longest first, so dealing them out one at a time keeps the machines even.
    dealt = sorted(({"id": g["id"], "source": g["source"], "times": [at for at, _ in g["clock"]]} for g in games), key=lambda g: -len(g["times"]))
    code = Path(__file__).with_name("short_scan.py").read_text()
    run_jobs({f"check-{run}": job(image, ["-c", code], {"TEST_GAMES": json.dumps(dealt), "TEST_PREFIX": prefix}, min(MACHINES, len(games)))})
    return {g["id"]: f"gs://{BUCKET}/{prefix}/{g['id']}.json" for g in games}


def live_timeline(game):
    meta = json.loads(gcloud("storage", "objects", "describe", f"gs://{BUCKET}/{game['source']}", "--format=json"))
    return (meta.get("custom_fields") or {}).get("nhltimeline")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", nargs="?")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--switch", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--only", help="part of a game's name, to check just that one")
    args = parser.parse_args()
    if bool(args.tag) == args.live or (args.live and args.switch):
        parser.error("Give an image tag, or --live on its own")
    if args.only and args.switch:
        parser.error("The live scanner is only switched after every game is checked")
    games = json.loads(Path(__file__).with_name("known_games.json").read_text())
    games = [g for g in games if not args.only or args.only.lower() in g["name"].lower()]
    if args.live:
        with ThreadPoolExecutor(12) as pool:
            files = dict(zip((g["id"] for g in games), pool.map(live_timeline, games)))
    else:
        digest = gcloud("artifacts", "docker", "images", "describe", f"{IMAGE}:{args.tag}", f"--project={PROJECT}", "--format=value(image_summary.digest)")
        run = re.sub(r"[^a-z0-9]+", "-", args.tag.lower())[:30].strip("-") + time.strftime("-%m%d%H%M%S")
        print(f"Scanning {len(games)} games into scoreboard/test-runs/{run}/", flush=True)
        files = (scan_full if args.full else scan_short)(f"{IMAGE}@{digest}", run, games)

    def result(game):
        text = files[game["id"]] and gcloud("storage", "cat", files[game["id"]], check=False)
        return (score if args.live or args.full else score_short)(game, text) if text else None

    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(result, games))
    for game, res in zip(games, results):
        if res is None:
            print(f"NO SCAN  {game['name']} ({game['board']}): the scan failed, so this build is not checked on it")
            continue
        passed, linked, plays, read, wrong = res
        share = f"{linked} of {plays} plays linked (needs {game['min_linked']:.0%}), " if plays else ""
        print(f"{'PASS' if passed else 'FAIL':7}  {game['name']} ({game['board']}): {share}{read} of {len(game['clock'])} known clocks right, {len(wrong)} wrong")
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
