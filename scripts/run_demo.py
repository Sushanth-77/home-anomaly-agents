#!/usr/bin/env python3
"""
run_demo.py — HomeGuard Task 1 vertical-slice demo.

Loads cameras.yaml + system.yaml, starts one CameraAgent per camera plus
one CoordinatorAgent, then injects a stream of synthetic anomaly events
so there is something to watch even without a real video file or perception
model. Runs until Ctrl-C, printing a live incident summary every few seconds.

Usage:
    uv run python scripts/run_demo.py                       # defaults
    uv run python scripts/run_demo.py --cameras configs/cameras.example.yaml
    uv run python scripts/run_demo.py --cameras configs/cameras.example.yaml \\
        --system configs/system.example.yaml --duration 60

Arguments:
    --cameras   Path to cameras YAML   (default: configs/cameras.example.yaml)
    --system    Path to system YAML    (default: configs/system.example.yaml)
    --duration  Seconds to run         (default: 0 = run until Ctrl-C)
    --no-video  Skip real VideoSource; inject events only via simulator

Design note:
    Real VideoCapture is skipped by default via --no-video because there are
    no real video files yet (recording starts in ~3 weeks).  The CameraAgents
    still start and publish CAMERA_ONLINE; a lightweight SimulatedEventInjector
    publishes synthetic anomaly events on a timer so the coordinator has
    something to reason about.  Swapping in real cameras later = remove
    --no-video and point sources in cameras.yaml at real files.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Make sure the src/ layout is importable when run directly
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from homeguard.agents.camera import CameraAgent
from homeguard.agents.coordinator import CoordinatorAgent
from homeguard.agents.perception_camera import PerceptionCameraAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import RealClock
from homeguard.core.config import CameraConfig
from homeguard.core.loader import load_cameras_config, load_system_config
from homeguard.core.schemas import (
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_MEDIUM,
    Envelope,
    Event,
    EventType,
    Incident,
    IncidentState,
)
from homeguard.normality import (
    DINOv2AppearanceScorer,
    DINOv2Encoder,
    NormalityScorer,
    TimeConditionedMemoryBank,
    TorchvisionEncoder,
    head_from_checkpoint,
    inspect_dinov2_checkpoint_config,
)
from homeguard.perception import PerceptionPipeline
from homeguard.rules import BehaviorRuleEngine

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("demo")

# ---------------------------------------------------------------------------
# Synthetic event injector
# ---------------------------------------------------------------------------

# Event types that the demo will inject (excludes lifecycle events)
_ANOMALY_TYPES = [
    EventType.LOITERING,
    EventType.WALL_CLIMB,
    EventType.NIGHT_PRESENCE,
    EventType.NORMALITY_ANOMALY,
    EventType.ENTRY_WRONG_ROUTE,
]


class SimulatedEventInjector:
    """Publishes random synthetic anomaly events on behalf of each camera.

    This fills the role that the perception pipeline will play in Task 2.
    One event per camera per interval, chosen randomly from _ANOMALY_TYPES
    with a random score. Use this to verify the full bus → coordinator →
    incident pipeline without needing real footage or detection models.
    """

    def __init__(
        self,
        camera_configs: list[CameraConfig],
        bus: AsyncMessageBus,
        interval_seconds: float = 5.0,
    ) -> None:
        self._cameras = camera_configs
        self._bus = bus
        self._interval = interval_seconds
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._clock = RealClock()

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="event-injector")
        logger.info(
            "SimulatedEventInjector: started — %d camera(s), interval=%.1fs",
            len(self._cameras),
            self._interval,
        )

    async def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _loop(self) -> None:
        await asyncio.sleep(2.0)  # give agents time to start first
        while self._running:
            cam = random.choice(self._cameras)
            event_type = random.choice(_ANOMALY_TYPES)
            score = round(random.uniform(0.3, 1.0), 2)

            event = Event(
                camera_id=cam.id,
                event_type=event_type,
                score=score,
                timestamp=self._clock.now(),
            )
            envelope = Envelope.from_event(event, sender="simulator", sent_at=self._clock.now())
            await self._bus.publish(f"events/{cam.id}", envelope)
            logger.info(
                "SIM  camera=%-10s  type=%-22s  score=%.2f",
                cam.id,
                event_type,
                score,
            )
            await asyncio.sleep(self._interval)


# ---------------------------------------------------------------------------
# Incident summary printer
# ---------------------------------------------------------------------------


def _severity_label(s: float) -> str:
    if s >= SEVERITY_CRITICAL:
        return "CRITICAL"
    if s >= SEVERITY_HIGH:
        return "HIGH    "
    if s >= SEVERITY_MEDIUM:
        return "MEDIUM  "
    return "LOW     "


def _state_symbol(state: IncidentState) -> str:
    return {
        IncidentState.OPEN: "🟡",
        IncidentState.ESCALATED: "🔴",
        IncidentState.RESOLVED: "✅",
        IncidentState.FALSE_ALARM: "⬜",
    }.get(state, "?")


def print_incident_summary(coordinator: CoordinatorAgent) -> None:
    incidents = coordinator.all_incidents
    open_count = sum(
        1 for i in incidents if i.state in (IncidentState.OPEN, IncidentState.ESCALATED)
    )
    resolved = sum(1 for i in incidents if i.state == IncidentState.RESOLVED)

    print(
        f"\n{'─' * 70}\n"
        f"  INCIDENT SUMMARY   total={len(incidents)}  open={open_count}  resolved={resolved}\n"
        f"{'─' * 70}"
    )
    if not incidents:
        print("  (no incidents yet)")
    for inc in incidents[-8:]:  # show last 8
        age = (datetime.now(tz=UTC) - inc.started_at).total_seconds()
        cams = ", ".join(inc.camera_ids)
        print(
            f"  {_state_symbol(inc.state)} [{_severity_label(inc.severity)}] "
            f"id={inc.id[:8]}  cam={cams:<12}  "
            f"events={len(inc.event_ids)}  age={age:.0f}s"
        )
    print(f"{'─' * 70}\n")


# ---------------------------------------------------------------------------
# NullVideoSource — skips frame reading entirely (for --no-video mode)
# ---------------------------------------------------------------------------


class _NullCameraAgent(CameraAgent):
    """CameraAgent that publishes ONLINE/OFFLINE but never reads frames.

    Used in --no-video mode so the demo doesn't need real video files.
    The SimulatedEventInjector provides events instead.
    """

    async def _run(self) -> None:
        await self._publish_camera_online()
        try:
            while self._running:
                await asyncio.sleep(1.0)
        finally:
            self._running = False
            await self._publish_camera_offline()


# ---------------------------------------------------------------------------
# Main demo runner
# ---------------------------------------------------------------------------


def _build_normality_scorer(
    cam: CameraConfig,
    fallback_ckpt: Path | None,
) -> NormalityScorer | None:
    """Create a NormalityScorer if a checkpoint path is configured and exists."""
    import torch

    ckpt_str = cam.normality_checkpoint or (str(fallback_ckpt) if fallback_ckpt else None)
    if not ckpt_str:
        return None
    ckpt_path = Path(ckpt_str)
    if not ckpt_path.exists():
        logger.warning("Normality checkpoint not found for %s: %s", cam.id, ckpt_path)
        return None

    if cam.normality_encoder == "dinov2":
        try:
            ckpt_cfg = inspect_dinov2_checkpoint_config(ckpt_path)
            dino_encoder = DINOv2Encoder(
                device="cpu",
                input_size=ckpt_cfg["input_size"],
                interpolation=ckpt_cfg["interpolation"],
            )
            dino_scorer = DINOv2AppearanceScorer.from_checkpoint(
                ckpt_path,
                encoder=dino_encoder,
                night_hours=cam.night_hours,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to load DINOv2 normality scorer %s for %s (%s). "
                "Normality scoring disabled; rule-based detection remains active.",
                ckpt_path,
                cam.id,
                exc,
            )
            return None
        if not dino_scorer.is_calibrated:
            logger.warning(
                "DINOv2 checkpoint %s for %s is invalid (%s). Normality scoring disabled; "
                "rule-based detection remains active.",
                ckpt_path,
                cam.id,
                dino_scorer.calibration_status.get("reason"),
            )
            return None
        logger.info("Loaded calibrated DINOv2 checkpoint for %s from %s", cam.id, ckpt_path)
        return dino_scorer

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise TypeError(f"expected dict checkpoint, got {type(ckpt).__name__}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load normality checkpoint %s for %s (%s). "
            "Normality scoring disabled; rule-based detection remains active.",
            ckpt_path,
            cam.id,
            exc,
        )
        return None

    if "bank_state" not in ckpt:
        logger.warning(
            "Normality checkpoint %s for %s contains only projection-head weights "
            "(no memory bank or calibration distribution). Normality scoring disabled; "
            "rule-based detection remains active.",
            ckpt_path,
            cam.id,
        )
        return None

    encoder = TorchvisionEncoder(pretrained=True)
    try:
        head = head_from_checkpoint(ckpt)
        bank = TimeConditionedMemoryBank()
        scorer = NormalityScorer(
            encoder=encoder,
            head=head,
            memory_bank=bank,
            night_hours=cam.night_hours,
        )
        scorer.load_checkpoint(ckpt_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Malformed normality checkpoint %s for %s (%s). "
            "Normality scoring disabled; rule-based detection remains active.",
            ckpt_path,
            cam.id,
            exc,
        )
        return None
    if not scorer.is_calibrated:
        logger.warning(
            "Normality checkpoint %s for %s is invalid (%s). Normality scoring disabled; "
            "rule-based detection remains active.",
            ckpt_path,
            cam.id,
            scorer.calibration_status.get("reason"),
        )
        return None
    logger.info("Loaded calibrated normality checkpoint for %s from %s", cam.id, ckpt_path)
    return scorer


async def run_demo(
    cameras_path: Path,
    system_path: Path,
    duration: float,
    no_video: bool,
    normality_ckpt: Path | None = None,
) -> None:
    # --- load config --------------------------------------------------------
    cameras_cfg = load_cameras_config(cameras_path)
    system_cfg = load_system_config(system_path)
    cam_list = cameras_cfg.cameras

    logger.info("Loaded %d camera(s) from %s", len(cam_list), cameras_path.name)
    for c in cam_list:
        logger.info("  camera: id=%-12s  source=%s", c.id, c.source)

    # --- shared infrastructure ----------------------------------------------
    bus = AsyncMessageBus()
    clock = RealClock()

    # --- coordinator --------------------------------------------------------
    coordinator = CoordinatorAgent(
        config=system_cfg.coordinator,
        camera_configs=cam_list,
        bus=bus,
        clock=clock,
    )

    # --- camera agents ------------------------------------------------------
    camera_agents: list[CameraAgent]
    if no_video:
        camera_agents = [
            _NullCameraAgent(
                config=cam,
                bus=bus,
                clock=clock,
                target_fps=system_cfg.target_fps,
            )
            for cam in cam_list
        ]
    else:
        camera_agents = [
            PerceptionCameraAgent(
                config=cam,
                bus=bus,
                clock=clock,
                pipeline=PerceptionPipeline.default(),
                target_fps=system_cfg.target_fps,
                rule_engine=BehaviorRuleEngine(cam),
                normality_scorer=_build_normality_scorer(cam, normality_ckpt),
            )
            for cam in cam_list
        ]

    # --- synthetic event injector (only in --no-video mode) -----------------
    injector = (
        SimulatedEventInjector(
            camera_configs=cam_list,
            bus=bus,
            interval_seconds=4.0,
        )
        if no_video
        else None
    )

    # --- subscribe to incidents for live logging ----------------------------
    async def on_incident(env: Envelope) -> None:
        inc: Incident = env.decode()  # type: ignore[assignment]
        logger.info(
            "INCIDENT %-9s id=%s  cam=%s  severity=%.2f  events=%d",
            inc.state.upper(),
            inc.id[:8],
            inc.camera_ids,
            inc.severity,
            len(inc.event_ids),
        )

    await bus.subscribe("incidents", on_incident)

    # --- start everything ---------------------------------------------------
    await coordinator.start()
    for agent in camera_agents:
        await agent.start()
    if injector is not None:
        await injector.start()

    logger.info(
        "\n%s\n  HomeGuard demo running — %d camera(s)%s\n  Press Ctrl-C to stop\n%s",
        "=" * 60,
        len(cam_list),
        "  (synthetic events only — no-video mode)" if no_video else "",
        "=" * 60,
    )

    # --- run loop -----------------------------------------------------------
    stop_event = asyncio.Event()

    def _handle_signal() -> None:
        logger.info("Shutdown signal received")
        stop_event.set()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _handle_signal)

    summary_interval = 10.0
    elapsed = 0.0

    try:
        while not stop_event.is_set():
            await asyncio.sleep(min(summary_interval, 1.0))
            elapsed += 1.0
            if elapsed % summary_interval == 0:
                print_incident_summary(coordinator)
            if duration > 0 and elapsed >= duration:
                logger.info("Duration %.0fs reached — stopping", duration)
                break
    finally:
        # --- graceful shutdown ----------------------------------------------
        logger.info("Stopping all agents…")
        if injector is not None:
            await injector.stop()
        for agent in camera_agents:
            await agent.stop()
        await coordinator.stop()

        print_incident_summary(coordinator)
        logger.info("Demo finished. Goodbye.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).parent.parent
    parser = argparse.ArgumentParser(
        description="HomeGuard Task 1 — multi-camera agent demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cameras",
        type=Path,
        default=repo_root / "configs" / "cameras.example.yaml",
        help="Path to cameras YAML config",
    )
    parser.add_argument(
        "--system",
        type=Path,
        default=repo_root / "configs" / "system.example.yaml",
        help="Path to system YAML config",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0,
        help="Seconds to run (0 = until Ctrl-C)",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        default=True,
        help="Skip VideoSource; use synthetic events only",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Run real PerceptionCameraAgent + rules + optional normality over video sources",
    )
    parser.add_argument(
        "--normality-ckpt",
        type=Path,
        default=None,
        help="Optional fallback normality checkpoint (.pt) if not set per camera",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        run_demo(
            cameras_path=args.cameras,
            system_path=args.system,
            duration=args.duration,
            no_video=not args.video and args.no_video,
            normality_ckpt=args.normality_ckpt,
        )
    )
