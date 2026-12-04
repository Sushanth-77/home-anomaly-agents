"""
Deterministic replay harness for HomeGuard.

Design rationale:
- Replays a Scenario onto a fresh AsyncMessageBus + SimulatedClock + CoordinatorAgent
  so multi-camera incident linking and evaluation metrics are 100% reproducible.
- Also records wall-clock runtime so 1/2/4/8-camera scaling experiments can
  measure coordinator overhead.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from homeguard.agents.coordinator import CoordinatorAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig, CoordinatorConfig
from homeguard.core.schemas import Event, Incident
from homeguard.eval.metrics import (
    EventEvalResult,
    GroundTruthInterval,
    evaluate_events,
    evaluate_incidents,
)
from homeguard.simulator.scenario import EventSimulator, Scenario


@dataclass(frozen=True)
class ReplayReport:
    """Summary of a deterministic replay evaluation run."""

    scenario_name: str
    num_cameras: int
    published_events: list[Event]
    incidents: list[Incident]
    event_metrics: EventEvalResult
    incident_recall: float
    wall_time_seconds: float


class ReplayHarness:
    """Runs a Scenario deterministically and evaluates events + incidents."""

    def __init__(self, coordinator_config: CoordinatorConfig | None = None) -> None:
        self._coord_cfg = coordinator_config or CoordinatorConfig()

    async def run(
        self,
        scenario: Scenario,
        camera_configs: Sequence[CameraConfig],
        ground_truth_events: Sequence[GroundTruthInterval],
        ground_truth_incidents: Sequence[GroundTruthInterval] = (),
        start_time: datetime | None = None,
        duration_seconds: float | None = None,
    ) -> ReplayReport:
        """Execute scenario with SimulatedClock and score against ground truth."""
        t0 = start_time or datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)
        clock = SimulatedClock(start=t0)
        bus = AsyncMessageBus()
        coord = CoordinatorAgent(
            config=self._coord_cfg,
            camera_configs=list(camera_configs),
            bus=bus,
            clock=clock,
        )

        wall_start = time.perf_counter()
        await coord.start()
        await asyncio.sleep(0.01)

        events = await EventSimulator().run(scenario, bus=bus, clock=clock, realtime=False)
        await asyncio.sleep(0.01)
        incidents = coord.all_incidents
        await coord.stop()
        wall_elapsed = time.perf_counter() - wall_start

        inferred_duration = max(1.0, (clock.now() - t0).total_seconds())
        eval_duration = duration_seconds if duration_seconds is not None else inferred_duration

        event_metrics = evaluate_events(
            predicted_events=events,
            ground_truth=ground_truth_events,
            num_cameras=len(camera_configs),
            duration_seconds=eval_duration,
        )
        incident_recall = evaluate_incidents(
            predicted_incidents=incidents,
            ground_truth_incidents=ground_truth_incidents,
        )

        return ReplayReport(
            scenario_name=scenario.name,
            num_cameras=len(camera_configs),
            published_events=events,
            incidents=incidents,
            event_metrics=event_metrics,
            incident_recall=incident_recall,
            wall_time_seconds=round(wall_elapsed, 4),
        )
