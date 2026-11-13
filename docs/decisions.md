# Design Decisions

One entry per important decision. Format: **date — decision — why**.

---

## 2026-11-13 — `src/` layout for the Python package

**Decision**: Place all source code under `src/homeguard/` rather than a flat `homeguard/` at the root.

**Why**: The `src/` layout prevents Python from accidentally importing the local directory instead of the installed package during tests. This is the [modern Python packaging standard](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) for installable packages and avoids subtle import-shadowing bugs.

---

## 2026-11-13 — `uv` for environment and dependency management

**Decision**: Use `uv` instead of `pip`/`venv`/`conda`.

**Why**: `uv` is 10-100× faster than pip, pins Python version via `.python-version`, produces a reproducible `uv.lock`, and doesn't require activating a venv manually (`uv run` handles it). Solo developer convenience + reproducibility on fresh clone.

---

## 2026-11-13 — Injected `Clock` abstraction (no `time.time()` in agents)

**Decision**: All agent code receives a `Clock` object (interface); `RealClock` wraps `time.time()`, `SimulatedClock` is manually advanceable.

**Why**: Makes tests deterministic — you can replay events at exact timestamps without sleeping. Also essential for the evaluation harness (task 8) which needs to replay recorded incidents at controlled speed.

---

## 2026-11-13 — Abstract `MessageBus` with asyncio backend

**Decision**: Agents communicate via a `MessageBus` interface. The only implementation right now is in-process asyncio queues.

**Why**: Keeps agent logic decoupled from transport. If the project later needs MQTT (for multi-machine deployment) or Redis (for persistence), only the bus implementation changes — zero agent code changes.

---

## 2026-11-13 — Deterministic rules + LLM/VLM only for verification

**Decision**: All threshold-based decisions (dwell time exceeded, zone crossed, severity ranking) are plain Python conditionals. The VLM is only called asynchronously *after* a flag is raised.

**Why**: Auditable and explainable in a viva. LLMs are non-deterministic and slow; they cannot be in the real-time detection loop. This is also the approach used by production CCTV analytics systems.

---

## 2026-11-13 — Contrastive normality model (not reconstruction-based)

**Decision**: Use a frozen encoder + contrastive head + memory bank to learn what is NORMAL, rather than an autoencoder (reconstruction error).

**Why**: Autoencoders can reconstruct anomalies well if they are common patterns. Contrastive/prototype methods learn a compact normal manifold and flag anything far from it. Time-of-day conditioning addresses the fact that "normal" at 2 AM looks different from "normal" at 2 PM.

---
