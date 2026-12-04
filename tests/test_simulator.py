"""Tests for the scripted multi-camera EventSimulator and Coordinator integration."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from homeguard.agents.coordinator import CoordinatorAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig, CoordinatorConfig, Neighbor
from homeguard.core.loader import load_cameras_config
from homeguard.core.schemas import EventType, IncidentState
from homeguard.simulator import (
    EventSimulator,
    Scenario,
    ScenarioStep,
    build_benign_traffic_scenario,
    build_burglary_scenario,
)

START = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)


def _cams(n: int) -> list[CameraConfig]:
    """Build a linear chain of n connected cameras."""
    cams = []
    for i in range(n):
        neighbors = [Neighbor(id=f"cam_{i + 1:02d}", transit_seconds=10)] if i + 1 < n else []
        cams.append(CameraConfig(id=f"cam_{i:02d}", source="0", neighbors=neighbors))
    return cams


class TestScenarioBuilders:
    def test_burglary_scenario_adapts_to_single_camera(self) -> None:
        scenario = build_burglary_scenario(_cams(1))
        assert len(scenario.steps) == 4
        assert {s.camera_id for s in scenario.steps} == {"cam_00"}

    def test_burglary_scenario_adapts_to_five_cameras(self) -> None:
        scenario = build_burglary_scenario(_cams(5))
        cam_ids = [s.camera_id for s in scenario.steps]
        assert cam_ids == ["cam_00", "cam_00", "cam_01", "cam_02"]

    def test_empty_cameras_raises(self) -> None:
        with pytest.raises(ValueError):
            build_burglary_scenario([])
        with pytest.raises(ValueError):
            build_benign_traffic_scenario([])


class TestEventSimulator:
    async def test_advances_simulated_clock_and_sorts_steps(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        scenario = Scenario(
            name="out_of_order",
            description="Verifies chronological sorting.",
            steps=(
                ScenarioStep(10.0, "cam_01", EventType.WALL_CLIMB, 0.9),
                ScenarioStep(2.0, "cam_00", EventType.LOITERING, 0.6),
            ),
        )
        events = await EventSimulator().run(scenario, bus=bus, clock=clock)
        assert [e.camera_id for e in events] == ["cam_00", "cam_01"]
        assert (events[1].timestamp - events[0].timestamp).total_seconds() == 8.0
        assert (clock.now() - START).total_seconds() == 10.0


class TestSimulatorCoordinatorEndToEnd:
    async def test_burglary_scenario_links_and_escalates(self) -> None:
        repo_root = Path(__file__).parent.parent
        cameras = load_cameras_config(repo_root / "configs" / "cameras.example.yaml").cameras
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        coord = CoordinatorAgent(
            config=CoordinatorConfig(),
            camera_configs=cameras,
            bus=bus,
            clock=clock,
        )
        await coord.start()
        await asyncio.sleep(0.05)

        scenario = build_burglary_scenario(cameras)
        events = await EventSimulator().run(scenario, bus=bus, clock=clock)
        await asyncio.sleep(0.05)

        assert len(events) == 4
        assert len(coord.all_incidents) == 1
        incident = coord.all_incidents[0]
        assert incident.state == IncidentState.ESCALATED
        assert len(incident.camera_ids) == 3
        assert len(incident.event_ids) == 4
        await coord.stop()

    async def test_benign_traffic_creates_zero_incidents(self) -> None:
        cameras = _cams(4)
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        coord = CoordinatorAgent(
            config=CoordinatorConfig(),
            camera_configs=cameras,
            bus=bus,
            clock=clock,
        )
        await coord.start()
        await asyncio.sleep(0.05)

        scenario = build_benign_traffic_scenario(cameras)
        await EventSimulator().run(scenario, bus=bus, clock=clock)
        await asyncio.sleep(0.05)

        assert coord.all_incidents == []
        await coord.stop()
