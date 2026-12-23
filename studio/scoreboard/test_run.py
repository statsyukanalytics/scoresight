"""Scan one NHL replay with this build and save the result under scoreboard/test-runs/, leaving the live result alone."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import google.auth
from google.auth.transport.requests import AuthorizedSession
from google.cloud import storage


def main():
    bucket_name = os.environ['VIDEO_BUCKET']
    name = os.environ['TEST_SOURCE']
    prefix = os.environ['TEST_PREFIX'].rstrip('/')
    if not name.startswith('scoreboard/sources/') or not prefix.startswith('scoreboard/test-runs/'):
        raise SystemExit('TEST_SOURCE must be a scan source and TEST_PREFIX must be under scoreboard/test-runs/')
    credentials, _ = google.auth.default()
    with AuthorizedSession(credentials) as session:
        response = session.get(f"https://secretmanager.googleapis.com/v1/{os.environ['OCR_DATABASE_SECRET']}:access", timeout=20)
        response.raise_for_status()
        os.environ['NHL_DATABASE_URL'] = base64.b64decode(response.json()['payload']['data']).decode()
    bucket = storage.Client().bucket(bucket_name)
    blob = bucket.blob(name)
    blob.reload()
    metadata = blob.metadata or {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        video = folder / 'video'
        blob.download_to_filename(video)
        output = folder / 'output'
        env = os.environ.copy()
        env['SCORESIGHT_LINKED_REPLAY'] = metadata['replayid']
        subprocess.run([sys.executable, '-m', 'studio.scoreboard', '--video', str(video),
                        '--game', metadata['nhlgameid'], '--output', str(output)], check=True, env=env)
        timeline = json.loads((output / 'nhl-timeline.json').read_text(encoding='utf8'))
        timeline['source'] = {'uri': f'gs://{bucket_name}/{name}', 'generation': str(blob.generation)}
        for filename in ('observations.csv', 'summary.json', 'layout-observations.json'):
            bucket.blob(f'{prefix}/{filename}').upload_from_filename(output / filename)
        bucket.blob(f'{prefix}/nhl-timeline.json').upload_from_string(
            json.dumps(timeline, default=str), content_type='application/json')
    print(json.dumps({'stage': 'saved', 'prefix': prefix}), flush=True)


if __name__ == '__main__':
    main()
