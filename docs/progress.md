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

### In progress
- [ ] Step 4: Core schemas — Event, Incident, Envelope, CameraConfig (pydantic v2)
- [ ] Step 5: Clock abstraction — RealClock + SimulatedClock
- [ ] Step 6: MessageBus — interface + asyncio implementation
- [ ] Step 7: VideoSource — interface + file-based implementation
- [ ] Step 8: BaseAgent, CameraAgent, CoordinatorAgent
- [ ] Step 9: Tests
- [ ] Step 10: scripts/run_demo.py vertical slice

### Notes
- uv downloaded CPython 3.11.18 automatically — no manual Python install needed
- opencv-python-headless chosen over opencv-python (no GUI deps — headless server friendly)
- pre-commit ran on first commit and passed all checks cleanly

---
