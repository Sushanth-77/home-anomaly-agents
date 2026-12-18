# Progress Log

---

## 2026-11-13 — Task 1: Bootstrap + Runtime + Schemas

**Goal**: Get a working skeleton repo that can be cloned fresh and run end-to-end.

### Done today
- [x] Checked installed tools: `uv` 0.13.8, `git` 2.56.0, `gh` 2.45.0, Python 3.12 (system)
- [x] Installed `gh` via apt; authenticated to GitHub as Sushanth-77
- [x] `uv init --lib` — Python 3.11 (uv-managed), `src/` layout, package `homeguard`
- [x] `pyproject.toml` with full ruff / mypy / pytest config
- [x] `.gitignore` covering footage, weights, secrets, caches
- [x] `.pre-commit-config.yaml` — ruff lint+format + file hygiene; hooks installed
- [x] First commit `b392e58` — all pre-commit hooks passed
- [x] Private GitHub repo created and pushed: https://github.com/Sushanth-77/home-anomaly-agents
- [x] Full folder layout created: configs/, src/homeguard/{core,video,agents,...}, tests/, scripts/, docs/, data/, models/
- [x] `configs/cameras.example.yaml` — 3-camera example with zones, lines, neighbors
- [x] `configs/system.example.yaml` — coordinator, VLM, logging settings
- [x] `docs/decisions.md` — 5 architectural decisions documented
- [x] `AGENTS.md` saved locally (git-ignored)

---

## 2026-11-18 — Task 1: Core implementation (Steps 4–10)

**Goal**: Complete the full runtime: schemas → clock → bus → video → agents → demo.

### Steps completed
- [x] **Step 4**: Core schemas + config models (pydantic v2)
  - `Event`, `Incident`, `Envelope`, `BoundingBox`, `Evidence`
  - `CameraConfig`, `CamerasConfig`, `NightHours`, `Zone`, `TripLine`, `Neighbor`
  - `SystemConfig`, `CoordinatorConfig`, `VlmConfig`
  - Loader: `load_cameras_config()`, `load_system_config()`
  - Review fixes: normalised [0,1] coords, midnight-crossing `is_night()`, UTC datetimes, neighbor graph validation, `SEVERITY_*` constants
  - Tests: 63 (commit `4737c68`)

- [x] **Step 5**: Clock abstraction
  - `Clock` (ABC), `RealClock`, `SimulatedClock` (thread-safe, advanceable)
  - `SimulatedClock.advance(seconds=, minutes=, hours=, ...)` and `set_time()`
  - Tests: 21 (commit `7b9cfd7`)

- [x] **Step 6**: MessageBus
  - `MessageBus` (ABC), `AsyncMessageBus` (asyncio, fnmatch topics, resilient dispatch)
  - `Handler` type alias, idempotent subscribe/unsubscribe
  - Tests: 20 (commit `44b463e`)

- [x] **Step 7**: VideoSource
  - `Frame` (frozen dataclass), `VideoSource` (ABC), `OpenCvVideoSource`
  - `make_video_source()` factory (file / webcam / RTSP routing, loop override)
  - Frame reading in executor thread; timestamps from injected Clock
  - Tests: 21 (commit `3010882`)

- [x] **Step 8**: Agents
  - `BaseAgent` (ABC): start/stop lifecycle, asyncio Task, structured logging
  - `CameraAgent`: VideoSource in thread executor → asyncio.Queue bridge; CAMERA_ONLINE/OFFLINE; `_on_frame()` hook
  - `CoordinatorAgent`: subscribes to `events/*`; same-camera + cross-camera incident linking; ESCALATED state; incident GC; camera health monitor
  - Tests: 19 (commit `c9e147f`)

- [x] **Step 10**: `scripts/run_demo.py` — vertical slice demo
  - Loads any N cameras from YAML (config-driven, not hardcoded)
  - `_NullCameraAgent`: skips VideoCapture until real footage available
  - `SimulatedEventInjector`: random events every 4 s to exercise coordinator
  - Live incident summary table every 10 s with severity label + emoji
  - Graceful SIGINT/SIGTERM shutdown
  - Verified on 3-camera example: cross-camera linking, escalation (commit `190bbf5`)

### Final state: Task 1 DONE ✅
```
ruff check .   → All checks passed
mypy src/ tests/ → Success: no issues found in 25 source files
pytest -q      → 144 passed in 2.62s
uv run python scripts/run_demo.py --duration 22 --no-video → ✅
```

### Notes
- `call_soon_threadsafe()` is the key to safely feeding asyncio.Queue from a blocking thread
- `SimulatedClock` has a `threading.Lock` because asyncio tasks can share it
- Incident GC uses `started_at` as a proxy for last-event-at — Task 7 will improve this
- `--no-video` is now the default since real footage recording starts in ~3 weeks

---

## Next: Task 2 — Perception pipeline
- Person detection (YOLOv8-nano, CPU, 5-10 FPS)
- Tracking (ByteTrack or Simple IoU tracker)
- Pose estimation (optional, MoveNet Lightning)
- Override `CameraAgent._on_frame()` to run detection → publish real events
- Test on public surveillance dataset clips

---

## 2026-12-04 — Task 2: Perception Pipeline (Detection + Tracking)

**Goal**: Add CPU-friendly person detection and tracking behind `PerceptionCameraAgent`.

### Completed
- `src/homeguard/perception/detector.py`: `PersonDetector` wrapping Ultralytics YOLO (COCO class 0 `person`, lazy model load, CPU default, normalised `[0, 1]` `Detection` boxes)
- `src/homeguard/perception/tracker.py`: `IoUTracker` + `Track` (greedy IoU matching, `min_hits` confirmation, `max_misses` pruning)
- `src/homeguard/perception/pipeline.py`: `PerceptionPipeline` chaining detector + tracker with `warmup()` and `reset()`
- `src/homeguard/agents/perception_camera.py`: `PerceptionCameraAgent` running `PerceptionPipeline` in executor and publishing `EventType.PERSON_DETECTED` with `track_id` and `bbox`
- `src/homeguard/agents/coordinator.py`: ignore raw `PERSON_DETECTED` events for incident creation (still updates `camera_last_seen`)
- `tests/test_perception.py` + `tests/test_agents.py`: unit tests for detector, tracker, pipeline, `PerceptionCameraAgent`, and coordinator filtering

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 30 source files
pytest -q         → 176 passed in 3.79s
```

### Deferred / Next
- Pose estimation remains optional/deferred; next up is Task 3 (zone annotation tool) and Task 4 (behavior rule engine).

---

## 2026-12-04 — Task 3: Zone & Trip-Line Annotation Tool

**Goal**: Provide a resolution-independent tool to click polygon zones and trip-lines on any camera frame and export validated `[0, 1]` YAML.

### Completed
- `src/homeguard/tools/zone_annotator.py`: `normalize_point()`, `denormalize_point()`, `build_zone()`, `build_trip_line()`, `format_camera_annotations_yaml()`, `update_camera_in_yaml()`, `grab_frame()`, `draw_annotations()`
- `scripts/annotate_zones.py`: interactive OpenCV UI (`--source` or `--cameras` + `--camera-id`, `--write`, `--preview-only`)
- `tests/test_zone_annotator.py`: 16 unit tests covering normalization, clamping, Pydantic validation, YAML round-trip, frame grabbing, and overlay rendering

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 33 source files
pytest -q         → 192 passed in 3.68s
```

### Next: Task 4 — Behavior rule engine
- Zone membership, dwell-time (loitering), trip-line crossing, wall-climb heuristic, night presence, wrong-route entry

---

## 2026-12-04 — Task 4: Deterministic Behavior Rule Engine

**Goal**: Add auditable, deterministic rules over confirmed person tracks using normalised `[0, 1]` geometry and injected `Clock` timestamps.

### Completed
- `src/homeguard/rules/geometry.py`: `bbox_anchor()`, `point_in_polygon()`, `segments_intersect()`, `crossed_line_in_direction()`
- `src/homeguard/rules/engine.py`: `BehaviorRuleEngine`, `RuleConfig`, `RuleHit` (`NIGHT_PRESENCE`, `LOITERING`, `WALL_CLIMB`, `ENTRY_WRONG_ROUTE`) with per-track dwell timers and cooldowns
- `src/homeguard/agents/perception_camera.py`: optional `rule_engine` hook wired into `_on_frame()` and `reset()`
- `tests/test_rules.py`: 9 unit tests covering geometry, all 4 rule types, cooldowns, and `PerceptionCameraAgent` integration

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 36 source files
pytest -q         → 201 passed in 3.68s
```

### Next: Task 5 — Event simulator
- N virtual cameras with scripted multi-camera burglary sequences for coordinator testing

---

## 2026-12-04 — Task 5: Scripted Multi-Camera Event Simulator

**Goal**: Provide a deterministic, config-driven simulator for any `1..N` cameras to test multi-stage incidents end-to-end.

### Completed
- `src/homeguard/simulator/scenario.py`: `ScenarioStep`, `Scenario`, `build_burglary_scenario()`, `build_benign_traffic_scenario()`, and `EventSimulator` (advances `SimulatedClock` without sleeping or runs in `realtime` mode)
- `tests/test_simulator.py`: 6 unit + end-to-end tests covering 1/3/4/5-camera topologies, chronological sorting, `CoordinatorAgent` cross-camera linking & escalation, and benign traffic filtering

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 38 source files
pytest -q         → 207 passed in 3.93s
```

### Next: Task 6 — Contrastive normality model
- Frozen encoder + contrastive head + time-of-day-conditioned memory bank

---

## 2026-12-04 — Task 6: Contrastive Normality Model & Memory Bank

**Goal**: Learn per-camera normal appearance with a frozen backbone, contrastive projection head, and time-of-day-conditioned memory bank.

### Completed
- `src/homeguard/normality/contrastive.py`: `FrameEncoder` (ABC), `TorchvisionEncoder` (frozen MobileNetV3-Small for CPU), `ContrastiveHead` (L2-normalised 2-layer MLP), `nt_xent_loss()`
- `src/homeguard/normality/memory_bank.py`: `TimeConditionedMemoryBank` (day/night buckets + coreset subsampling + ablation toggle), `ScoreCalibrator` (empirical CDF percentile), `NormalityScorer` (`fit_normal_frames()`, `score_frame()`, `save()`, `load_checkpoint()`)
- `src/homeguard/agents/perception_camera.py`: optional `normality_scorer` hook (tiered cascade: runs when `tracks` are present, publishes `NORMALITY_ANOMALY`)
- `tests/test_normality.py`: 9 unit tests covering head, NT-Xent loss, day/night isolation, ablation mode, calibration, checkpoint round-trip, and agent integration

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 41 source files
pytest -q         → 216 passed in 4.14s
```

### Next: Task 7 — Coordinator logic improvements
- Track `last_event_at` for accurate incident GC, fully-connected fallback when `neighbors` is empty, alert dedupe, and plain-language incident timeline summaries

---

## 2026-12-04 — Task 7: Coordinator Logic Improvements

**Goal**: Upgrade `CoordinatorAgent` with accurate last-event GC, fully-connected fallback, alert deduplication, plain-language incident timelines, and runtime camera join/leave.

### Completed
- `src/homeguard/core/config.py` + `configs/system.example.yaml`: added `dedupe_window_seconds` and `fully_connected_fallback` to `CoordinatorConfig`
- `src/homeguard/agents/coordinator.py`:
  - Track `_last_event_at` per incident for linking and GC (and publish resolved incidents)
  - Optional `fully_connected_fallback` when a camera has no configured neighbors
  - Event deduplication within `dedupe_window_seconds`
  - Plain-language timeline `summary` on `Incident`
  - `register_camera()` / `unregister_camera()` + auto-registration on `CAMERA_ONLINE`
- `tests/test_agents.py`: 5 new tests covering dedupe, fully-connected fallback, timeline summary, runtime join/leave, and `last_event_at` linking

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 41 source files
pytest -q         → 221 passed in 4.55s
```

### Next: Task 8 — Evaluation harness
- Frame/event-level metrics (AUC, detection rate, detection delay, false alarms per camera per day) + deterministic replay harness

---

## 2026-12-04 — Task 8: Evaluation Harness & Metrics

**Goal**: Provide reproducible frame-, event-, and incident-level evaluation plus `FA/cam/day` soak-test metrics and deterministic replay.

### Completed
- `src/homeguard/eval/metrics.py`: `compute_roc_auc()`, `false_alarms_per_camera_per_day()`, `evaluate_events()`, `evaluate_incidents()`, `GroundTruthInterval`, `EventEvalResult`
- `src/homeguard/eval/replay.py`: `ReplayHarness`, `ReplayReport` (replays any `Scenario` over `SimulatedClock` + `CoordinatorAgent` and measures wall-clock latency)
- `tests/test_eval.py`: 10 tests covering ROC-AUC, `FA/cam/day`, detection delay, incident recall, 1/2/4/8-camera scaling replay, and benign soak test

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 44 source files
pytest -q         → 231 passed in 4.75s
```

### Next: Task 9 — Recording protocol & annotation format
- Document custom footage recording checklist, split-by-time protocol, and ground-truth JSON/YAML schema

---

## 2026-12-04 — Task 9: Recording Protocol & Ground-Truth Annotation Format

**Goal**: Define the custom footage recording protocol, chronological split discipline, and validated ground-truth annotation loader.

### Completed
- `docs/recording_protocol.md`: privacy rules, camera setup checklist, day/night calibration + soak + staged abnormal recording plan, chronological split & threshold-freeze protocol, and YAML/JSON schema
- `src/homeguard/eval/annotations.py`: `AnnotationEntry`, `AnnotationFile`, `load_ground_truth()` (YAML/JSON loader with UTC-aware validation)
- `tests/test_eval.py`: tests for YAML/JSON loading, naive timestamp rejection, and reversed interval rejection

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 45 source files
pytest -q         → 233 passed in 4.78s
```

### Next: Later milestones
- VLM verifier (async, configurable local/cloud backend), cross-camera re-ID, scaling experiments, and dashboard

---

## 2026-12-12 — Kaggle Contrastive Training Notebook

**Goal**: Provide an exportable Kaggle GPU notebook to train `ContrastiveHead` on normal-only frames (CUHK Avenue via Drive + ShanghaiTech via Kaggle Input) and benchmark frame-level ROC-AUC.

### Completed
- `notebooks/requirements.txt`: Kaggle/Colab training dependencies
- `notebooks/train_contrastive_head.ipynb`: downloads CUHK Avenue (`gdown`), auto-discovers ShanghaiTech inputs, extracts frozen `MobileNetV3-Small` pairs, trains `ContrastiveHead` with `nt_xent_loss`, evaluates raw vs contrastive ROC-AUC (with per-scene ShanghaiTech memory banks), and exports `contrastive_head.pt`

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 45 source files
pytest -q         → 233 passed in 6.18s
```

---

## 2026-12-14 — Full Real-Video Pipeline Wiring & Queue Pacing

**Goal**: Wire `PerceptionCameraAgent`, `BehaviorRuleEngine`, and `NormalityScorer` into `scripts/run_demo.py` (`--video`) and prevent queue overflow on fast file playback.

### Completed
- `src/homeguard/agents/camera.py`: added backpressure pacing (`qsize >= 60`) and `QueueFull`-safe `_enqueue()` so fast local `.mp4` decoding never crashes
- `src/homeguard/core/config.py`: added optional `normality_checkpoint` field to `CameraConfig`
- `scripts/run_demo.py`: added `--video` and `--normality-ckpt` flags to run `PerceptionCameraAgent` + `BehaviorRuleEngine` + optional `NormalityScorer` (supports both Kaggle `contrastive_head.pt` and full per-camera checkpoints)
- `tests/test_agents.py`: added `test_rapid_frames_do_not_overflow_queue`

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 45 source files
pytest -q         → 234 passed in 4.95s
```

---

## 2026-12-14 — Per-Camera Calibration CLI & UCF-Crime Burglary Eval

**Goal**: Provide a CPU calibration CLI for per-camera memory banks and a Kaggle notebook to evaluate `contrastive_head.pt` on UCF-Crime `Burglary` without needing the 35 GB training zip.

### Completed
- `scripts/calibrate_camera.py`: fits `TimeConditionedMemoryBank` (day/night or ablation `--no-time-conditioning`) and `ScoreCalibrator` from normal `.mp4` footage + `contrastive_head.pt`
- `notebooks/eval_ucf_crime.ipynb`: pulls `Testing_Normal_Videos.zip`, `Burglary/*.mp4`, and `Temporal_Anomaly_Annotation_for_Testing_Videos.txt` via `gdown`, evaluating global vs `2x2` tile + global max ROC-AUC
- `tests/test_normality.py`: added `test_head_only_checkpoint_loads_into_contrastive_head`

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 45 source files
pytest -q         → 235 passed in 5.06s
```

---

## 2026-12-16 — Residual Contrastive Head & Compact UCF Normal Feature Extractor

### Completed
- `src/homeguard/normality/contrastive.py`: added `residual_alpha` support (`F.normalize(F.normalize(x) + alpha * mlp(x))` when `out_dim == in_dim`) and `head_from_checkpoint()` for backward-compatible loading of legacy `128-D` and residual `576-D` checkpoints
- `scripts/extract_ucf_features.py`: streams sampled `.mp4` files from local `Training-Normal-Videos-Part-1.zip` (via temp file per video, avoiding 35 GB extraction/upload) and saves compact float16 `(v1, v2, va, scenes)` tensors to `data/ucf_normal_features.pt`
- `notebooks/train_contrastive_head.ipynb`: added optional `UCF_FEATURES_ID` / `/kaggle/input` loading for `ucf_normal_features.pt` and switched training/export to `ContrastiveHead(in_dim=576, hidden_dim=256, out_dim=576, residual_alpha=0.5)`
- `notebooks/eval_ucf_crime.ipynb`: loads `ContrastiveHead` dimensions and `residual_alpha` dynamically from checkpoint metadata
- `scripts/run_demo.py` & `scripts/calibrate_camera.py`: updated to instantiate `ContrastiveHead` via `head_from_checkpoint()`
- `tests/test_normality.py`: added `test_residual_head_and_head_from_checkpoint`

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 45 source files
pytest -q         → 236 passed in 5.03s
```

---

## 2026-12-18 — 2×2 Tiled Memory Bank in NormalityScorer

### Completed
- `src/homeguard/normality/memory_bank.py`: added `tile_weight: float = 0.5` and a 2×2 quadrant `TimeConditionedMemoryBank` inside `NormalityScorer`, combining global distance and max quadrant distance (backward-compatible with legacy checkpoints lacking `tile_bank_state`)
- `tests/test_normality.py`: added `test_tiled_scorer_catches_localized_quadrant_anomaly`

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 45 source files
pytest -q         → 237 passed in 5.31s
```

---

## 2026-12-18 — HomeGuard Live Camera & Video Upload Web Dashboard

### Completed
- Added `fastapi`, `uvicorn`, and `python-multipart` dependencies via `uv`
- `src/homeguard/agents/perception_camera.py`: exposed `last_tracks` and `last_normality_result` for downstream UI rendering without duplicating detection logic
- `src/homeguard/web/manager.py`: `WebRuntimeManager` + `WebCameraAgent` bridging live webcam/RTSP/uploaded videos with `PerceptionPipeline`, `BehaviorRuleEngine`, `NormalityScorer`, `CoordinatorAgent`, MJPEG frame encoding, and WebSocket event broadcasting
- `src/homeguard/web/app.py` & `src/homeguard/web/static/index.html`: FastAPI dashboard with `GET /`, `GET /api/state`, `POST /api/cameras/live`, `POST /api/cameras/upload`, `DELETE /api/cameras/{id}`, `GET /api/cameras/{id}/stream`, and `WS /ws`
- `scripts/run_web.py`: CLI entrypoint to launch the dashboard
- `tests/test_web.py`: FastAPI `TestClient` tests for dashboard, live camera start/stop, and video upload validation

### Verification
```
ruff check .      → All checks passed
mypy src/ tests/  → Success: no issues found in 49 source files
pytest -q         → 240 passed in 5.41s
```

---
