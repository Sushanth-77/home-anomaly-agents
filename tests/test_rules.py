"""Unit tests for the deterministic behavior rule engine and geometry helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np

from homeguard.agents.perception_camera import PerceptionCameraAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig, NightHours, TripLine, Zone
from homeguard.core.schemas import Envelope, EventType
from homeguard.perception.pipeline import PerceptionPipeline
from homeguard.perception.tracker import Track
from homeguard.rules.engine import BehaviorRuleEngine, RuleConfig
from homeguard.rules.geometry import (
    bbox_anchor,
    crossed_line_in_direction,
    point_in_polygon,
    segments_intersect,
)
from homeguard.video.source import Frame

DAY_NOON = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
NIGHT_2300 = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)
BLACK = np.zeros((120, 160, 3), dtype=np.uint8)


def _track(
    track_id: str = "t1",
    bbox: tuple[float, float, float, float] = (0.4, 0.4, 0.6, 0.8),
    confidence: float = 0.9,
) -> Track:
    t = Track(track_id=track_id, bbox=bbox, confidence=confidence)
    t.is_confirmed = True
    return t


def _cam(
    zones: list[Zone] | None = None,
    lines: list[TripLine] | None = None,
    night_hours: NightHours | None = None,
) -> CameraConfig:
    return CameraConfig(
        id="cam_01",
        source="0",
        night_hours=night_hours or NightHours(start="22:00", end="06:00"),
        zones=zones or [],
        lines=lines or [],
    )


class TestGeometry:
    def test_bbox_anchor_is_bottom_center(self) -> None:
        assert bbox_anchor((0.2, 0.1, 0.6, 0.9)) == (0.4, 0.9)

    def test_point_in_polygon(self) -> None:
        square = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
        assert point_in_polygon((0.5, 0.5), square) is True
        assert point_in_polygon((0.1, 0.5), square) is False

    def test_segments_intersect(self) -> None:
        assert segments_intersect((0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0)) is True
        assert segments_intersect((0.0, 0.1), (1.0, 0.1), (0.0, 0.9), (1.0, 0.9)) is False

    def test_crossed_line_direction(self) -> None:
        horiz = [[0.0, 0.5], [1.0, 0.5]]
        assert crossed_line_in_direction((0.5, 0.4), (0.5, 0.6), horiz, "top_to_bottom") is True
        assert crossed_line_in_direction((0.5, 0.6), (0.5, 0.4), horiz, "top_to_bottom") is False
        assert crossed_line_in_direction((0.5, 0.6), (0.5, 0.4), horiz, "bottom_to_top") is True
        assert crossed_line_in_direction((0.5, 0.6), (0.5, 0.4), horiz, "") is True


class TestBehaviorRuleEngine:
    def test_night_presence_fires_at_night_only_with_cooldown(self) -> None:
        clock = SimulatedClock(start=DAY_NOON)
        engine = BehaviorRuleEngine(_cam(), RuleConfig(night_cooldown_seconds=30.0))

        # Daytime → no night presence
        assert engine.evaluate([_track()], clock.now()) == []

        # Nighttime → fires once, then suppressed by cooldown
        clock.set_time(NIGHT_2300)
        hits = engine.evaluate([_track()], clock.now())
        assert [h.event_type for h in hits] == [EventType.NIGHT_PRESENCE]

        clock.advance(seconds=10)
        assert engine.evaluate([_track()], clock.now()) == []

        clock.advance(seconds=21)
        hits2 = engine.evaluate([_track()], clock.now())
        assert [h.event_type for h in hits2] == [EventType.NIGHT_PRESENCE]

    def test_loitering_dwell_and_exit_reset(self) -> None:
        zone = Zone(
            name="driveway",
            type="public",
            polygon=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.9], [0.2, 0.9]],
        )
        clock = SimulatedClock(start=DAY_NOON)
        engine = BehaviorRuleEngine(
            _cam(zones=[zone]),
            RuleConfig(loiter_dwell_seconds=10.0, loiter_cooldown_seconds=20.0),
        )
        inside = _track(bbox=(0.4, 0.3, 0.6, 0.7))  # anchor (0.5, 0.7) inside
        outside = _track(bbox=(0.0, 0.0, 0.1, 0.1))  # anchor (0.05, 0.1) outside

        assert engine.evaluate([inside], clock.now()) == []
        clock.advance(seconds=9)
        assert engine.evaluate([inside], clock.now()) == []

        clock.advance(seconds=1)
        hits = engine.evaluate([inside], clock.now())
        assert len(hits) == 1
        assert hits[0].event_type == EventType.LOITERING
        assert hits[0].zone == "driveway"
        assert hits[0].score >= 0.6

        # Leaving zone clears dwell timer
        assert engine.evaluate([outside], clock.now()) == []
        clock.advance(seconds=25)
        assert engine.evaluate([inside], clock.now()) == []

    def test_trip_line_crossing_wall_vs_route(self) -> None:
        wall_line = TripLine(
            name="wall_line",
            points=[[0.0, 0.2], [1.0, 0.2]],
            direction="top_to_bottom",
        )
        perim_line = TripLine(
            name="perimeter",
            points=[[0.0, 0.6], [1.0, 0.6]],
            direction="top_to_bottom",
        )
        clock = SimulatedClock(start=DAY_NOON)
        engine = BehaviorRuleEngine(_cam(lines=[wall_line, perim_line]))

        # Start above wall_line (y2=0.1)
        engine.evaluate([_track(bbox=(0.4, 0.02, 0.6, 0.1))], clock.now())
        # Cross wall_line downward (y2=0.3)
        hits1 = engine.evaluate([_track(bbox=(0.4, 0.1, 0.6, 0.3))], clock.now())
        assert [h.event_type for h in hits1] == [EventType.WALL_CLIMB]
        assert hits1[0].zone == "wall_line"

        # Cross perimeter downward (y2=0.7)
        hits2 = engine.evaluate([_track(bbox=(0.4, 0.4, 0.6, 0.7))], clock.now())
        assert [h.event_type for h in hits2] == [EventType.ENTRY_WRONG_ROUTE]
        assert hits2[0].zone == "perimeter"

    def test_restricted_zone_triggers_wall_or_wrong_route(self) -> None:
        wall_zone = Zone(
            name="wall_top",
            type="restricted",
            polygon=[[0.0, 0.0], [1.0, 0.0], [1.0, 0.2], [0.0, 0.2]],
        )
        garden_zone = Zone(
            name="locked_shed",
            type="restricted",
            polygon=[[0.2, 0.5], [0.8, 0.5], [0.8, 0.9], [0.2, 0.9]],
        )
        clock = SimulatedClock(start=DAY_NOON)
        engine = BehaviorRuleEngine(_cam(zones=[wall_zone, garden_zone]))

        # In wall_top → WALL_CLIMB
        hits1 = engine.evaluate([_track(bbox=(0.4, 0.02, 0.6, 0.15))], clock.now())
        assert [h.event_type for h in hits1] == [EventType.WALL_CLIMB]

        # In locked_shed (not wall, y_top > 0.2) → ENTRY_WRONG_ROUTE
        hits2 = engine.evaluate([_track(track_id="t2", bbox=(0.4, 0.4, 0.6, 0.7))], clock.now())
        assert [h.event_type for h in hits2] == [EventType.ENTRY_WRONG_ROUTE]


class TestPerceptionCameraAgentWithRules:
    async def test_publishes_rule_event_onto_bus(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=NIGHT_2300)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        pipeline = MagicMock(spec=PerceptionPipeline)
        pipeline.process.return_value = [_track()]
        pipeline.warmup.return_value = None

        cam = _cam()
        rule_engine = BehaviorRuleEngine(cam)
        agent = PerceptionCameraAgent(
            config=cam,
            bus=bus,
            clock=clock,
            pipeline=pipeline,
            rule_engine=rule_engine,
        )
        frame = Frame(
            image=BLACK,
            frame_index=0,
            camera_id="cam_01",
            timestamp=clock.now(),
            source="test.mp4",
        )
        await agent._on_frame(frame)  # noqa: SLF001

        event_types = [e.payload["event_type"] for e in received]
        assert "person_detected" in event_types
        assert "night_presence" in event_types
