# Scoreboard OCR and NHL timing

The pipeline reads the broadcast clock and period with the existing ScoreSight PP-OCR recognizer, keeps decoded frame timestamps, and joins them to CapAngry's `expanded_play_by_play` and `player_shifts` tables. It keeps every fetched record, including events that do not appear in the uploaded clip.

## Local run

Install `requirements-scoreboard.txt` and put FFmpeg and FFprobe on PATH. Download the pinned models with `python -m studio.scoreboard.fetch_models`. Set `NHL_DATABASE_URL` to the NHL database connection string through your environment. Queries run in a read-only transaction.

```powershell
python -m studio.scoreboard --video game.mp4 --config studio/scoreboard/profiles/tsn-2026-720p.json --game 2026020292 --output clips/game/scoreboard
```

Use a new output directory for each run. The profile must match both the broadcast layout and video resolution. Existing profiles are copied from `nhl-tracking-data/configs/scoreboards`. Different layouts need measured clock and period rectangles. No automatic broadcast-layout detector is claimed.

Outputs include raw OCR, `observations.csv`, a runtime summary, and `nhl-timeline.json`. Each event and shift retains its original database record and gains candidate video intervals. Missing or low-confidence clocks break continuity. No interpolation crosses an unreadable sample or a large clock jump. Stopped clocks and repeated footage can match multiple intervals. These are clock candidates requiring review, not verified live-play timestamps or frame-exact event locations. Shootouts are left unmatched.

## Clip uploads

The companion app changes are in `statsyukanalytics/statsyukreactv2` (PR #225): `NhlClipForm.tsx`, the clips API route, and `packages/domain/src/clips/nhl-clip.ts`. The form asks for a scoreboard layout and includes `scoreboardprofile` in the uploaded object's metadata, alongside the existing NHL game ID.

`studio.scoreboard.service` receives a Google Cloud Storage finalized event. It processes only objects in `videos/` with the NHL clip marker and a supported scoreboard profile. It reads the exact object generation, runs OCR and alignment, and saves results under `scoreboard/<nhl-game>/<generation>/<source-name>/`. It sets `nhltimeline` on the source object's metadata to the result's GCS URI. A completed result makes delivery retries skip processing. It does not start another tracking run or change NHL database records.

The worker image is defined in `scoreboard.Dockerfile`. Deploy it to `grounded-jetty-485516-r2` as an authenticated Cloud Run service, with concurrency 1, maximum instances 1, a 3600-second request timeout, and adequate memory for the source video (temporary storage uses instance memory). Use an Eventarc `google.cloud.storage.object.v1.finalized` trigger for `statsyuk-game-videos`. Grant its trigger identity Cloud Run invoker; the worker identity needs source-object read/update, result-object create/read, and access to the secret containing `NHL_DATABASE_URL`. Do not enable unauthenticated invocation. Deploy the companion app changes as well.

The worker is deployed as `scoreboard-ocr` in `grounded-jetty-485516-r2/us-central1`; Eventarc trigger `scoreboard-ocr-upload` receives finalized uploads from the video bucket. The service is private, uses the dedicated `scoreboard-ocr` service account, and reads secret version `nhl-scoreboard-database-url:1`. Its bucket role allows object get/create/update only under `videos/` and `scoreboard/`. The trigger subscription has a 600-second acknowledgement deadline. The companion app integration is [PR #225](https://github.com/statsyukanalytics/statsyukreactv2/pull/225), on the isolated `codex/scoreboard-ocr` branch. The upload selector integration was merged in PR #225. The new film review interface is pending review in PR #227. The worker image is `us-central1-docker.pkg.dev/grounded-jetty-485516-r2/statsyuk/scoreboard-ocr:20261111-retry` (Cloud Build `d2a40afc-81cf-4f28-b8d3-4b653a2f0e26`). Results are created with generation preconditions so partial retries do not require object overwrite/delete permission. The source object's `nhltimeline` metadata points to the result; PR #227 adds its film review interface.

## Changing the live scanner

Every NHL replay scan runs on whatever image the `scoreboard-ocr` service in `statsyuk-external` points at. Commit first, build from the commit, and let the check do the switch:

```
gcloud builds submit --project=statsyuk-external --region=us-central1 --config=deploy/scoreboard-batch/build.yaml .
python scripts/check_scanner_build.py worker-<build id> --switch
```

The check scans twelve known games on different scoreboards into `scoreboard/test-runs/`, never a game's own result, and compares them with clock readings taken from the video by eye. If any game misreads or misses clocks, it says which and leaves the live scanner alone. By default it picks the clock box from the whole game but reads only 30 seconds around each known clock (about 10 minutes and $0.35). Add `--full` to scan whole games and count plays linked too (about 16 minutes and $3.40) when a change goes beyond how the box is picked or read. When a new board breaks, add that game to `scripts/known_games.json` with the fix. `--live` scores the results already on the site.

## Provenance and checks

The recognizer and model-fetch script come from ScoreSight commit `90b9d92be9afd45eeee916219973dab621d4f5ab`; its license is preserved in `SCORESIGHT-LICENSE`, and model license/notice are under `ocr_models/ppocr/`. The recognizer uses standard logging and configurable resource paths instead of desktop-app logging. The extraction script is ported from `nhl-tracking-data/scripts/ocr/extract_clock.py` and uses ScoreSight's CPU runtime rather than requiring CUDA.

`python -m unittest discover -s tests -p test_scoreboard.py -v` checks missing readings, clock stoppages, repeated footage, regular/playoff overtime, shift boundaries, and low-confidence parsing. A three-second video fixture produced six valid OCR observations with frame timestamps. A read-only database smoke check loaded 318 events and 740 shifts for game 2026020292. Cloud verification on 2026-11-11 also passed: a synthetic 720p upload automatically produced six valid observations, five clock intervals, 318 events and 740 shifts. The fixture matched two start-of-game events and twelve shifts; these verify the join mechanism, not real broadcast accuracy. The generated fixture and result objects were removed after verification. Domain and web TypeScript checks passed.

## Repository ownership

This fork owns the Statsyuk OCR worker, profiles, extraction, NHL alignment, tests, and deployment configuration. They were migrated from clip-studio commits `3b6bb69` and `7f12756` without changing runtime behavior. The `studio.scoreboard` package name is retained for compatibility with the deployed worker. Clip-studio contains no OCR runtime. The web app only supplies upload metadata; the bucket event invokes this worker independently.

The headless recognizer is pinned to the upstream revision documented above; upstream desktop code remains available separately. Updating the upstream desktop code does not automatically update the pinned headless copy. Model weights are fetched during image build and are not committed. Credentials remain in Secret Manager.

Build from this repository root with `docker build -f scoreboard.Dockerfile -t scoreboard-ocr .`. The existing deployment continues to run its verified image; this source relocation does not require a redeployment.

## Full-game timeline v2

Schema version 2 retains every event and shift with candidate, ambiguous (separated video occurrences), or unmatched status. Each clock interval carries event and shift indexes for reverse lookup while scrubbing. Held clocks are not proof of a stoppage: integer clock quantization also repeats readings. Same-clock boundary groups retain NHL sort order and distinguish stop/restart roles without inventing exact video frames. Gaps cover unobserved video, clock reversals (possible replay), period transitions (possible intermission), and the unsampled tail. Shootout clocks remain unsupported; multiple playoff overtimes are parsed. A single occurrence is still only a candidate, never verified live footage.

Game-scoped enrichment includes raw event payloads, shot context, goal visualizer rows when present, player identities, teams, season rosters, skater/goalie game logs, player game xG, season statistics, draft picks, and contracts. Enrichment failures are reported by source and SQLSTATE; empty sources stay empty. Season/player context is not itself timestamped. The GAR join view is deliberately not used because it restricts season, game type, shots, and goalies.

The companion app adds /internal/clips/[gameId]/film, reusing GameReportShell and VideoSlot. Staff can filter events/shifts, choose among separated candidates, inspect unmatched records and database context, and see candidate on-ice players at the playhead. Source URI, object generation, and NHL game identity must match before a result is displayed. Existing tracking film routes remain available. Results v2 use scoreboard/v2/<game>/<generation>/<filename>/ to avoid reusing old v1 outputs. Old uploads need a new worker invocation or reupload; a source relocation alone does not rerun them.

Validation: ten alignment unit tests; read-only enrichment for game 2026020292 (318 events, 740 shifts, 95 shot-context records, 38 players; no failed enrichment queries); a three-second synthetic video through the full OCR/database CLI (six valid observations, five intervals, explicit 0.5-second unsampled tail). Real full-broadcast accuracy and long-video resource usage still require validation. The Cloud Run worker retains its existing execution/time/memory limits.

The shift table also contains type-505 zero-duration goal markers. These are aligned as point records and indexed separately from on-ice shifts. A full three-period simulated clock matched all 318 events, 738 actual shifts, and two goal markers for the test game; eleven unit tests pass. This is a database/clock coverage check, not broadcast accuracy evidence.

Deployment receipt: v2 source commit `8548d0d`, Cloud Build `601f4c3c-6a85-4518-b58d-bbe8fbddf4be`, image `us-central1-docker.pkg.dev/grounded-jetty-485516-r2/statsyuk/scoreboard-ocr:timeline-v2-markers-20261111`, Cloud Run revision `scoreboard-ocr-00002-cxk` (Ready, 2026-11-11). The real bucket trigger produced schema v2 with six valid readings, five intervals, 318 events, 740 shift-chart records including two goal markers, and no enrichment failures. The synthetic source and three result objects were removed afterward. Film interface: https://github.com/statsyukanalytics/statsyukreactv2/pull/227 (requires review/merge); TypeScript passed against the current workspace sources. No signed-in browser or real full-broadcast accuracy validation is claimed.

## Automatic scoreboard discovery

The CLI defaults to automatic discovery when --config is omitted. NHL uploads default to scoreboardprofile=auto; the upload form no longer asks for a layout. Existing explicit profiles remain available for manual CLI/API overrides. The worker packages ScoreSight's hash-pinned D-FINE-S layout model. It searches the full picture and quadrants to resolve small broadcast overlays, reads candidate fields with PP-OCR, and identifies clock/period by valid text instead of trusting detector role labels. Competing clock candidates or missing fields remain unreadable. Detected boxes are re-read every sample and rediscovered every ten seconds. Unreadable samples stay empty; the recovery update below retains geometry between rechecks. Before first discovery, failed searches retry after two seconds at 2 Hz. Full-video detection is not a guarantee of broadcast coverage or live/replay classification.

Per-sample detected boxes are stored in layout-observations.json. The artifact prefix is scoreboard/v2-auto/<game>/<generation>/<filename> so older results are not silently reused. Model provenance and license are included beside the worker.

Validation: four automatic-field tests cover missing/low-confidence periods, competing clocks, semantic field assignment, and disappearing scoreboards. A local 46.21-second 1920x1080 TSN WSH/OTT broadcast clip produced 49 accepted readings from 93 samples without a layout. A frame at five seconds visibly showed 7:34 / 3RD and OCR agreed; a frame at twelve seconds had no scoreboard and was left unreadable. Local execution took about 13 seconds. This is one broadcast example, not a broad accuracy evaluation.

Automatic-discovery deployment receipt: source `4ffe1ce`, Cloud Build `18ba81e6-65a8-4d1b-b9e4-f35c61433363`, image `us-central1-docker.pkg.dev/grounded-jetty-485516-r2/statsyuk/scoreboard-ocr:auto-layout-20261111`, Ready revision `scoreboard-ocr-00003-pvw`. A four-second broadcast excerpt through the actual bucket trigger yielded nine of nine accepted readings (7:39 down to 7:35, 3RD) in auto mode. This checked detection and the pipeline only: its database game ID was the known smoke-test fixture, not a claimed identity for the broadcast. The source and four result objects were removed after verification. Picker removal is PR #228 in statsyukanalytics/statsyukreactv2; web TypeScript passed, production activation awaits review/merge.

## OCR-only game library

New uploads use `scoreboard/sources/<team>/<game>/<video>-<filename>`. The deployed tracking validator returns before doing any work for paths outside `videos/`; OCR sources therefore cannot dispatch tracking. The OCR receiver accepts this new prefix and legacy `videos/` sources, but ignores its result prefix. Existing full-game source generations remain unchanged. The companion app moves upload and Gemini tools to `/internal/clips/dashboard` and makes `/internal/clips` the game picker, initially including only the Minnesota–Montreal test game. New OCR uploads join that library. Upload completion verifies the finalized source before marking it uploaded; tracking is never invoked.

Validation: web TypeScript check and 14 alignment/service tests passed. Routing tests cover new and legacy sources, exact-generation reads, non-NHL uploads, result recursion, and unrelated buckets. Worker build `fbbe44dc-2775-48ae-810a-3d97185e77f2` uses the prior deployed image pinned at `us-central1-docker.pkg.dev/grounded-jetty-485516-r2/statsyuk/scoreboard-ocr@sha256:f442c1f12ba052783ed10089e07cb0a26466367044963e121bdd3350428ca06f` and replaces only `studio/scoreboard/service.py`. Image `us-central1-docker.pkg.dev/grounded-jetty-485516-r2/statsyuk/scoreboard-ocr:ocr-only-20261111`, Ready revision `scoreboard-ocr-00004-8hj`. The original full-game tracking job was cancelled before task execution; its VM is gone.

Live isolated-path smoke verification: a four-second broadcast excerpt under `scoreboard/sources/` produced schema-v2 output containing 328 events and 647 shift-chart records for fixture game 2026020287. The excerpt is a routing fixture, not evidence of full-game alignment accuracy or broadcast identity. The video signer accepted the new path (HTTP 200). The source and four result artifacts were removed afterward. App PR: https://github.com/statsyukanalytics/statsyukreactv2/pull/229.

## GPU execution and batching

`SCORESIGHT_DEVICE=cuda` enables CUDA for both automatic layout detection and PP-OCR. A missing or failed CUDA provider raises an error; it never silently continues the full run on CPU. The default remains `cpu` for CPU installations. The GPU Dockerfile pins `onnxruntime-gpu==1.21.1` with CUDA 12/cuDNN 9 runtime libraries; the CPU image is unchanged.

Automatic mode batches up to 16 frames (32 clock/period crops) between layout checks. Every frame still has its own OCR result. An invalid reading discards speculative later crops and triggers the same sequential rediscovery behavior; no clock is carried across missing frames. OCR sample counts and elapsed time are logged every ten seconds.

Build `scoreboard-gpu.Dockerfile`; deploy to Cloud Run with one L4, at least 4 CPU and 16 GiB memory, concurrency 1, max instances 1, min instances 0, no CPU throttling, and no GPU zonal redundancy. Keep the existing private service identity, bucket trigger, and database secret. See [Cloud Run GPU configuration](https://docs.cloud.google.com/run/docs/configuring/services/gpu) and [ONNX CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

Local runs use an isolated `.venv-gpu` with a compatible GPU runtime; install the CPU requirements without their `onnxruntime` entry, then install the GPU package. Download the pinned models with the existing fetch scripts. Set `SCORESIGHT_DEVICE=cuda` and `NHL_DATABASE_URL`, then run `python -m studio.scoreboard --video game.mp4 --game NHL_GAME_ID --output output/new-run`. For Windows environments with a compatible CUDA-enabled PyTorch installation, ONNX preloads its CUDA libraries.

Regression checks: 22 alignment, routing, provider-selection, and automatic-field tests pass. Batched and sequential readers agree across disappearing/moved boards and scheduled rechecks; requested CUDA cannot silently fall back. Published local timelines with matching game ID, source URI and generation are preserved on event redelivery.

### Full-game GPU receipt (2026-11-11)

Source: Minnesota at Montreal, NHL game 2026020287; application game `cmwcq25l20002l008o0w9jden`. Local source MD5 `gsd3zOQ0F8v3u3Gn9p7feA==` matches GCS generation `1794438081965608`, 3,055,795,051 bytes. RTX 4060 Laptop GPU, ONNX Runtime 1.21.1, automatic detection, 2 Hz, 1280x720. The completed run took 653.479 seconds (10m53s): 312.186 seconds in layout discovery and 286.102 seconds in OCR, plus decode/other overhead. The earlier two-minute configured-ROI run is not equivalent to automatic discovery.

Processed 15,349 observations; 4,056 passed confidence/parsing checks. Accepted period counts: P1 241, P2 2,497, P3 1,265, OT 53. Coverage is incomplete, especially P1. Alignment preserves all 328 events (106 candidate, 34 ambiguous, 188 unmatched) and 647 shift-chart records (113 candidate, 402 ambiguous, 132 unmatched), with 3,875 clock intervals and 163 gaps. No enrichment queries failed. These are candidate matches, not verified event timestamps.

Artifacts: `gs://statsyuk-game-videos/scoreboard/local-gpu/2026020287/1794438081965608/min-mtl-20261110/`. The source metadata points to `nhl-timeline.json`. `retriedby` was changed to `nhl-clip-local-complete` after publication so old CPU event redeliveries ignore this already-completed source. Existing in-flight writes use metageneration preconditions and cannot overwrite the newer metadata. The live signed-in film page was verified displaying all 328 events, 647 shifts and 163 gaps. Local output is ignored under `output/min-mtl-20261110-gpu-r2/`.

GPU code commit `57422f2`. Base GPU build `bb57010f-920f-4c04-889b-9ee87753d3ab` succeeded. Final build `cff6d804-a904-4f26-80cf-a2f30f7ae541` adds the published-result safeguard, image `us-central1-docker.pkg.dev/grounded-jetty-485516-r2/statsyuk/scoreboard-ocr:cuda-57422f2`, digest `sha256:6e5e646fbb9fa1f650773da3ecd3cb1a44dd3441701750836f8f6f32b93d39d4`. GPU deployment was rejected for zero Cloud Run GPU quota. Project-scoped request `scoreboard-ocr-l4-us-central1` for one non-zonally-redundant L4 was submitted after enabling Cloud Quotas API, then denied by Google; granted value remains zero. The live service therefore remains CPU revision `scoreboard-ocr-00004-8hj`. No cloud GPU benchmark or activation is claimed.

## Automatic discovery recovery (CPU)

First-period ordinal aliases IST/LST are normalized to 1ST without relaxing the 0.90 confidence threshold or clock syntax. Low-confidence ordinal crops get one vertical-inset retry; only agreement on the same period can improve confidence. Known geometry survives unreadable frames, while each frame still requires a fresh reading. Discovery runs on the ten-second schedule after a location is known, and every two seconds until initial discovery. Missing samples remain empty. New worker artifacts use scoreboard/v2-auto-r2. Completed published results remain protected.

A 30-second excerpt from the previously missed Minnesota–Montreal first period produced 51 accepted readings in 61 CPU samples, in 7.87 seconds. This is a targeted regression example, not full-game accuracy. Eight automatic-field and seventeen alignment/runtime/service tests pass, covering ordinal confidence, conflicting retries, disappearance/recovery, competing clocks, and moved boards. GPU deployment remains disabled; CPU is the selected execution device.

CPU deployment receipt: source `9edc654`, Cloud Build `851b2890-e6bf-4240-98d4-998bf97c8e72`, image `auto-cpu-9edc654` at digest `sha256:50f0ca7f532a6fd484c6c2b8cd71337e38b2a251dfdf1692356a5bfb3f45c787`, Ready revision `scoreboard-ocr-00005-s2x`. The live service retains 2 CPU and 8 GiB, with SCORESIGHT_DEVICE=cpu. The actual bucket trigger processed the 30.054-second first-period excerpt with CPUExecutionProvider: 51/61 readings, 21.32 seconds of extraction, all 328 events and 647 shift-chart records preserved. This excerpt is only a short detector/pipeline check. Companion explorer: https://github.com/statsyukanalytics/statsyukreactv2/pull/230 (review required).

## Integrated layouts, boundaries and strength windows

The integration ports the local nhl-tracking-data alternate-layout merge policy, clock audit, start/stop evidence and extended regulation penalty scheduler into this fork. All runtime imports are local to studio.scoreboard; the worker does not import or run tracking code.

Automatic discovery first identifies clock/period geometry. Matching calibrated layouts then supply alternate positions (including power-play banner shifts), scaled only for matching aspect ratios. Known positions use field-specific character decoding. Alternate readings must agree on the parsed clock and period; conflicts stay empty. The manual CLI also processes every configured variant. Both paths retain source PTS and confidence thresholds.

CPU uses eight frames per batch, CUDA retains sixteen, and SCORESIGHT_BATCH_FRAMES allows a bounded 1–32 override. Two full-extraction repetitions for each size (1, 4, 8, 16 frames) on the same 30.054-second clip all produced identical 53/61 accepted counts. CPU wall times were 11.23–11.92 seconds; differences are small, with no large speedup established. Eight frames limits speculative work and memory. One newly recovered frame at 5.506 seconds was visually checked as 16:53 / 1ST. A manual test with an unreadable primary crop recovered 28 readings through the alternate crop. These are targeted checks, not broad broadcast accuracy. Source hashes are captured before extraction so concurrent file edits cannot change the recorded run version at completion.

The additive schema-v2 fields are play_context, strength_context, clock_flags, per-event boundary_evidence, and strength_window_ids on events/shifts. Supported boundary cues require exact clocks, a stopped-clock plateau, countdown evidence and consistent event order. Canonical candidates are retained independently; unsupported or ambiguous boundary cues never silently replace them. Play/stoppage segments cover only adjacent supported boundaries; unobserved spans remain unknown.

Strength windows use the existing validated regulation rules for minors, bench minors, double minors, majors, coincidental penalties and misconducts. Raw event details supply penalty typeCode omitted by the expanded view. Recorded live situations validate counts. Windows retain manpower phases, penalty IDs, linked events/shifts, all viable video boundary pairs, coverage and ambiguity. Multiple pairs are ranked for inspection but none is automatically selected. Penalty manpower and goalie absence remain independent. Unsupported queued/sequential penalties surface a reason without discarding the game timeline. Overtime/shootout scheduling remains unsupported; regulation windows survive and a penalty carrying forward is marked incomplete.

The completed CPU recovery run for Minnesota–Montreal used 15,349 samples with 7,251 accepted (P1 2,185; P2 3,204; P3 1,796; OT 66), taking 3,089.82 seconds locally. Published at scoreboard/local-cpu/2026020287/1794438081965608/auto-recovery-9edc654/. Event coverage: 169 candidate, 86 ambiguous, 73 unmatched. Shift-chart coverage: 19 candidate, 546 ambiguous, 82 unmatched. More observed fragments can increase ambiguity; these remain candidate timestamps. The evidence builder on this saved OCR produces 110 start/stop boundaries, 20 supported play/stoppage segments and five regulation strength windows. The final window explicitly stops short of an unresolved overtime continuation.

New uploads publish under scoreboard/v2-integrated. Completed local timelines remain protected on delivery retries; deleted source generations are acknowledged without retrying. The CPU service retains its current execution and memory limits; full-game cloud throughput has not been established by the short upload smoke test.

Integration deployment receipt: source `086cf4a`, Cloud Build `664eed31-dcdf-4901-9934-903406b9253f`, image `integrated-cpu-086cf4a` at digest `sha256:3a61a32a795464cdbcf53e5eadefa9c0dcab155e0062830dcfae96c957e5411d`, Ready CPU revision `scoreboard-ocr-00006-hpn`. The actual upload trigger returned 53/61 accepted samples in 23.50 seconds with CPUExecutionProvider and eight-frame batches, plus all 328 events, 647 shift records, 110 boundaries and five regulation strength windows. The short fixture cannot establish full-game cloud completion time. Its source and generated result artifacts were removed after verification.

The real game now points to `scoreboard/enriched/2026020287/1794438081965608/evidence-086cf4a/nhl-timeline.json`. This reuses the completed CPU recovery observations (linked explicitly in ocr_provenance) and adds the integrated evidence: 45 supported boundaries, 65 without sufficient evidence, nine play segments and eleven stoppage segments. New alternate-layout extraction is deployed for subsequent runs; no claim is made that the full game was re-extracted with that later version. Backend checks: 55 tests. Web checks: eight tests and TypeScript. Companion interface: https://github.com/statsyukanalytics/statsyukreactv2/pull/231, requiring review before merge. Browser verification was blocked because the computer-use tool could not reliably establish Chrome's URL.

## Production T4 upload worker (2026-11-18)

The private scoreboard-ocr Cloud Run service receives the existing finalized-object event. It checks the exact source and existing timeline, submits a regional Batch job, then acknowledges the event. The job ID is derived from bucket, object name and generation. Batch runs the current CUDA OCR pipeline on one on-demand T4 attached to an n1-standard-4, with a 90-minute task limit. Set OCR_PROVISIONING_MODEL=SPOT on the dispatcher to opt into Spot with one retry on preemption. Batch removes the VM afterward. The worker writes the existing film timeline format and updates the source metadata with a metageneration precondition.

Cloud Build configuration lives in deploy/scoreboard-batch/build.yaml. Supply a small build context containing tracked studio/scoreboard files and deploy/scoreboard-batch. The build produces worker and dispatcher images tagged by build ID. The dispatcher requires OCR_WORKER_IMAGE and OCR_WORKER_ACCOUNT. The worker reads the database credential directly from Secret Manager inside its process. Batch receives only the secret resource name. Look up the scoresight- job ID in the dispatcher logs, then use Batch task logs to inspect GPU progress or errors.

Production deployment uses Cloud Build 3548298e-4085-4d77-a8a5-3213fd2141f8 and Cloud Run revision scoreboard-ocr-00011-mpm on the default private us-central1 subnet. The short GPU verification produced 26 accepted readings from 30 samples. The previous CPU revision was scoreboard-ocr-00007-9n7.

## Local RTX comparison (2026-12-17)

Run from the ScoreSight checkout with the GPU environment, downloaded model files, FFmpeg and ffprobe. Use fresh output directories. The worker keeps its existing defaults. The local experiments use ONNX Runtime GPU 1.21.1 and onnx 1.22.0. In PowerShell run

```powershell
$env:SCORESIGHT_DEVICE = 'cuda'
$video = 'output/pit-ana-20261116-recovery/source.mp4'
$window = @('--video', $video, '--ffmpeg', 'C:/ffmpeg/ffmpeg.exe', '--start-seconds', '344', '--seconds', '240')
.venv-gpu/Scripts/python.exe -m studio.scoreboard.extract @window --output output/control
.venv-gpu/Scripts/python.exe -m studio.scoreboard.extract @window --gather --prefetch --output output/filtered
.venv-gpu/Scripts/python.exe scripts/compare_scoreboard_runs.py output/control output/filtered
```

- `--gather` keeps the full softmax denominator, then returns the blank and all classes that can decode as clock or period characters. Layout discovery keeps the original unrestricted reader. `--prefetch` buffers up to eight frames while OCR runs.
- `--cache-crops` reuses exact pixels within a role. Changed batch sizes can change scores. `--adaptive` delays one layout search after 19 successful readings and can change crops. Compare geometry and confidence as well as the parsed timeline.
- `--trt-cache output/trt-engines` includes gathering and uses FP16 on 320-wide inputs. Put the TensorRT 10.8.0.43 and CUDA runtime DLL directories on PATH. This checkout has the TensorRT libraries under `output/rtx-trt/tensorrt_libs` and CUDA DLLs under the installed `torch/lib` directory. Use a trusted local cache specific to this GPU and software stack. Measure build time separately from reuse. The RTX engine cannot be copied to a T4.
- For the experimental clock reader, run `python scripts/benchmark_clock_student.py VIDEO SAVED_RESULT NEW_DIR --ffmpeg FFMPEG` with CUDA PyTorch 2.5.1. Use an existing complete auto scan at the original resolution. Pass the resulting trusted local TorchScript file with `--experimental-clock NEW_DIR/clock.pt`. It covers whole-second regulation clocks only. It delegates low scores, minutes zero and twenty, period reads and discovery to PP-OCR. It cannot reliably reject unrelated images. Keep its output out of published timelines.
- The student uses accepted clock crops with at least 0.99 teacher confidence after 650 seconds for training and before 600 seconds for evaluation. Pittsburgh–Anaheim supplied 8,526 training and 503 evaluation crops. All 503 matched the teacher. This measures agreement on one layout and excludes unreadable frames. Check other broadcasts, stoppages, tenths and missing overlays against human labels before rollout.

Compare extractor `wall_seconds` within the same video window. It includes the recognizer and any engine build, and excludes Python startup, ffprobe, layout model loading, upload and alignment. The comparison script checks timestamps and counts changes to CSV rows, layouts and parsed values separately.

## Multi-game clock benchmark (2026-12-17)

Run `scripts/multiclock.py` from this checkout with the local CUDA environment described above and an NVDEC-enabled FFmpeg. This offline experiment uses 1280×720 H.264 recordings with a 90 kHz time base. It expects a known clock and period rectangle for each feed. Check the feed on screen before reusing a profile. A game can have multiple broadcasts. Its teams alone do not identify the layout.

Use a fresh output folder and the same source files for all stages. Each command takes `--directory DIR --output OUT --ffmpeg FFMPEG`. Supply `--pittsburgh PATH` if the local Pittsburgh–Anaheim replay is elsewhere.

1. Run `baseline col-tor fla-cbj det-stl min-mtl pit-ana njd-wpg nsh-lak wsh-ott`. This saves the sampled pairs, timestamps and fixed PP-OCR reads. The two samples per second use the same FFmpeg selection as the extractor.
2. Run `train`. The five training games are explicit in `GAMES`. The model sees clock and period as separate grayscale channels. A positive example needs a whole second from 1:00 through 19:59, regulation period, clock confidence at least 0.98 and period confidence at least 0.90. Other frames train the rejection output. The trained file has a different interface from the earlier single-game model.
3. Run `scan GAME` and `scan GAME --retry` separately for each of `njd-wpg`, `nsh-lak` and `wsh-ott`. A student proposal needs all six confidence scores at or above 0.9999. Treat the score as a selection rule, not a measured probability of correctness. The first scan only falls back on uncertain pairs. The revised scan keeps the entire PP-OCR batch when any pair is uncertain and gives accepted PP-OCR reads priority. It retries a weak but parseable period beside a high-confidence clock using four padded crops. Confident retries must agree with the original period. `--verify-all` is a separate shadow run.
4. Run `evaluate njd-wpg nsh-lak wsh-ott` for model agreement and `audit njd-wpg nsh-lak wsh-ott` for 12 short automatic-layout windows per game. The automatic reader starts cold in each window. It can miss clocks a continuous scan would remember. Raw clock time, registration and publication are separate work. Scan timers include model loading, decoding, OCR, timestamp checks and saving the predictions, excluding Python and module startup. The fixed preprocessing timer excludes model loading and writing its dataset.
5. To compare the revised run, save independently reviewed samples as `GAME-visual.csv` and `GAME-extra.csv` under OUT with headers `index,pts,clock,seconds,period`. Use zero-based sample indexes and -1 in both numeric fields when no clock and period are readable. Run `python scripts/compare_multiclock.py OUT njd-wpg nsh-lak wsh-ott`. Keep the first set used to diagnose misses separate from fresh checks. A match to PP-OCR is agreement with a model, not a human label.

The scan outputs are experimental. They do not write game metadata or production timelines.

## Dedicated pure-ONNX T4 production engine (2026-12-17)

`studio.scoreboard.extract` (and `studio.scoreboard`, `studio.scoreboard.service`, `studio.scoreboard.t4_batch`) now defaults to `--engine dedicated` (`SCORESIGHT_ENGINE=dedicated`), replacing frame-by-frame D-FINE-S + PP-OCRv6 Small with bundled pure-ONNX dedicated hockey models (`studio/scoreboard/models/dedicated/{scoreboard_layout.onnx, scoreboard_ocr.onnx, manifest.json}`, 10.5 MB total, SHA-256 verified at load and Docker build time). No PyTorch runtime is imported or installed in the production worker container.

- **Engine selection:**
  - `--engine dedicated` (default, `SCORESIGHT_ENGINE=dedicated`): pure ONNX `FastLayoutDetector` (`ScoreboardLayoutNet`, 0.62M parameters) + `DedicatedScoreboardOcr` (`ScoreboardOcrNet`, 2.0M parameters), 0% PP-OCR, 0% D-FINE.
  - `--engine hybrid` (`SCORESIGHT_ENGINE=hybrid`): dedicated ONNX primary with selective PP-OCRv6 Small fallback on uncertain pairs.
  - `--engine legacy` (`SCORESIGHT_ENGINE=legacy`): original D-FINE-S + PP-OCRv6 Small pipeline.
- **T4 (`n1-standard-4`, 4 vCPUs + 1 NVIDIA T4) runtime optimizations:**
  - `t4_batch.py`, `scoreboard-gpu.Dockerfile`, and `deploy/scoreboard-batch/Dockerfile` set `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` so Cloud Batch exposes `libnvcuvid.so.1` for hardware NVDEC cropping (`h264_cuvid` / `hevc_cuvid -crop`). `select_video_decode_command` probes hardware crop in `<100 ms` and falls back cleanly to `-hwaccel cuda` or 4-thread CPU decode (`-threads 4`) on HLS streams or CPU workers.
  - Early layout discovery (`discover_video_layout`) runs 4-thread parallel two-stage keyframe probing (`~1.7–2.5 s` cold start) with batched candidate OCR and outward-padded period margin refinement.
  - Per-frame ROI tracking (`build_edge_profile` + `track_jitter_offset`) uses clock/period peak-to-peak contrast pre-screening plus separable 1D horizontal/vertical edge correlation (`<0.004 ms/frame`).
  - `create_t4_session` (`studio/scoreboard/runtime.py`) disables ORT intra-op busy-spinning (`session.intra_op.allow_spinning=0`) so 4-vCPU workers do not starve FFmpeg, pins `cudnn_conv_algo_search=HEURISTIC`, and buckets partial CUDA batches to `{1, 8, 16, 32, 64}` while accumulating full 64-active-frame batches across blank frames.
- **Training hygiene:** Trained strictly on the 5 training games (`col-tor`, `fla-cbj`, `det-stl`, `min-mtl`, `pit-ana`), `ocr_eval` dev splits, and procedural multi-font synthetic scorebugs (`studio/scoreboard/synthetic_broadcast.py`). Held-out games (`njd-wpg`, `nsh-lak`, `wsh-ott`, and `min-wsh` Monumental) and all `*-visual.csv` / `*-extra.csv` human review sets remain strictly excluded from training.
- **Default pure-ONNX CLI (`python -m studio.scoreboard.extract --video ... --output ...`, `SCORESIGHT_DEVICE=cuda`) held-out full-game benchmarks (0% PP-OCR, 0% PyTorch):**
  - `wsh-ott` (unseen Washington Monumental layout, 13,222 samples): **205.78 s** wall time (`2.41 s` discovery, `14.58 s` ONNX GPU OCR), **10,286 / 10,287 (99.99%)** agreement vs `--retry` (**0 conflicts**), **80 / 80 (100.0%)** on human review (`64/64` visible, `16/16` blank, `0` FP).
  - `njd-wpg` (TSN layout with 4 standard/power-play variants, 13,744 samples): **217.80 s** wall time (`2.53 s` discovery, `29.85 s` ONNX GPU OCR across 53,995 pairs), **9,489 / 9,493 (99.96%)** agreement vs `--retry` (**0 conflicts**), **80 / 80 (100.0%)** on human review (`54/54` visible, `26/26` blank, `0` FP).
  - Additional PyTorch `.pt` held-out benchmarks (`scripts/benchmark_dedicated_scoreboard.py`): `nsh-lak` (ESPN+) 262.78 s (`98.16%` vs `--retry`, `0` conflicts, `49/50` visible human review, `0` FP); `min-wsh` (9th unseen Monumental broadcast) 177.49 s (`0.795/0.793` clock/period IoU).

Run locally:

```powershell
$env:SCORESIGHT_DEVICE = 'cuda'
.venv-gpu\Scripts\python.exe -m studio.scoreboard.extract --video game.mp4 --ffmpeg C:/ffmpeg/ffmpeg.exe --output output/run
.venv-gpu\Scripts\python.exe scripts/export_dedicated_onnx.py --layout-pt output/multiclock/scoreboard_layout.pt --ocr-pt output/multiclock/scoreboard_ocr.pt --out-dir studio/scoreboard/models/dedicated
.venv-gpu\Scripts\python.exe scripts/train_scoreboard_models.py --directory "F:\Statsyuk\NHL Goal Tracking Dataset\Full NHL Games - YouTube Playlist" --ffmpeg C:/ffmpeg/ffmpeg.exe --output output/multiclock
.venv-gpu\Scripts\python.exe scripts/benchmark_dedicated_scoreboard.py eval-npz njd-wpg nsh-lak wsh-ott --output output/multiclock
```
