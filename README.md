# HomeGuard — Multi-Camera Home Anomaly Detection

Final-year B.Tech project. Detects suspicious activity (burglary, loitering, wall-climbing, night presence) across an arbitrary number of home cameras using agentic AI.

## Architecture (brief)
- **Camera Agent** (one per camera): video → detect → track → behavior rules + normality scorer → Events
- **Coordinator Agent**: receives Events from all cameras, links them into Incidents via a camera-topology graph, dedupes alerts, ranks severity
- **VLM Verifier** (optional, async): verifies flagged clips only — never on the hot path

## Quick start

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone and sync
git clone https://github.com/Sushanth-77/home-anomaly-agents.git
cd home-anomaly-agents
uv sync --extra dev

# 3. Run the demo vertical slice
uv run python scripts/run_demo.py --config configs/cameras.example.yaml
```

## Development

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy src/             # type check
uv run pytest                # tests
```

Pre-commit hooks run ruff automatically on `git commit`.

## Project layout

```
src/homeguard/
├── core/        # Clock, config models, Event/Incident schemas, MessageBus
├── video/       # VideoSource interface + file/webcam/RTSP implementations
├── agents/      # BaseAgent, CameraAgent, CoordinatorAgent
├── perception/  # (task 2) detection, tracking, pose
├── rules/       # (task 4) behavior rule engine
├── normality/   # (task 6) contrastive model + memory bank
├── simulator/   # (task 5) synthetic event/track generator
└── eval/        # (task 8) metrics + replay harness
```

## Constraints
- CPU-only inference (Ubuntu 24.04 laptop, no GPU)
- Python 3.11, managed by `uv`
- All video sources behind a single interface (file / webcam / RTSP)
- Privacy: real home footage never committed to git

## Docs
- [Design decisions](docs/decisions.md)
- [Progress log](docs/progress.md)
