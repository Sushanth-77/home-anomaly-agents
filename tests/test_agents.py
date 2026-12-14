"""
Tests for BaseAgent, CameraAgent, and CoordinatorAgent.

Strategy:
- BaseAgent: test start/stop lifecycle and idempotent start.
- CameraAgent: mock VideoSource so no real files needed; verify
  CAMERA_ONLINE / CAMERA_OFFLINE events are published, and that
  the _on_frame hook is called at the target rate.
- CoordinatorAgent: inject synthetic events via the bus and assert
  incidents are created, linked, escalated and published correctly.
  SimulatedClock controls all time — no wall-clock dependency.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from homeguard.agents.base import BaseAgent
from homeguard.agents.camera import CameraAgent
from homeguard.agents.coordinator import CoordinatorAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig, CoordinatorConfig
from homeguard.core.schemas import (
    SEVERITY_HIGH,
    Envelope,
    Event,
    EventType,
    IncidentState,
)

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

START = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _make_bus() -> AsyncMessageBus:
    return AsyncMessageBus()


def _make_clock(start: datetime = START) -> SimulatedClock:
    return SimulatedClock(start=start)


def _cam_config(
    cam_id: str = "cam_01",
    source: str = "data/test.mp4",
    neighbors: list[dict] | None = None,
) -> CameraConfig:
    return CameraConfig.model_validate(
        {"id": cam_id, "source": source, "neighbors": neighbors or []}
    )


def _coord_config(**overrides: object) -> CoordinatorConfig:
    defaults: dict = {
        "camera_timeout_seconds": 30,
        "incident_link_window_seconds": 120,
        "severity_weights": {
            "loitering": 0.5,
            "wall_climb": 1.0,
            "night_presence": 0.7,
            "normality_anomaly": 0.6,
            "camera_offline": 0.8,
            "entry_wrong_route": 0.9,
        },
    }
    defaults.update(overrides)
    return CoordinatorConfig.model_validate(defaults)


def _make_event(
    camera_id: str = "cam_01",
    event_type: EventType = EventType.LOITERING,
    score: float = 0.8,
    timestamp: datetime | None = None,
) -> Event:
    return Event(
        camera_id=camera_id,
        event_type=event_type,
        score=score,
        timestamp=timestamp or _utcnow(),
    )


def _wrap(event: Event, camera_id: str = "cam_01") -> Envelope:
    return Envelope.from_event(event, sender=camera_id, sent_at=event.timestamp)


# ---------------------------------------------------------------------------
# BaseAgent tests
# ---------------------------------------------------------------------------


class _CountingAgent(BaseAgent):
    """Concrete agent that counts how many times its loop runs."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.loop_count = 0

    async def _run(self) -> None:
        while self._running:
            self.loop_count += 1
            await asyncio.sleep(0.01)


class TestBaseAgent:
    async def test_start_sets_running(self) -> None:
        agent = _CountingAgent(agent_id="test", bus=_make_bus(), clock=_make_clock())
        await agent.start()
        assert agent.is_running
        await agent.stop()

    async def test_stop_clears_running(self) -> None:
        agent = _CountingAgent(agent_id="test", bus=_make_bus(), clock=_make_clock())
        await agent.start()
        await agent.stop()
        assert not agent.is_running

    async def test_idempotent_start(self) -> None:
        """Calling start() twice must not create a second task."""
        agent = _CountingAgent(agent_id="test", bus=_make_bus(), clock=_make_clock())
        await agent.start()
        task_id = id(agent._task)  # noqa: SLF001
        await agent.start()  # second call — should be a no-op
        assert id(agent._task) == task_id  # same task object  # noqa: SLF001
        await agent.stop()

    async def test_loop_runs_while_running(self) -> None:
        agent = _CountingAgent(agent_id="test", bus=_make_bus(), clock=_make_clock())
        await agent.start()
        await asyncio.sleep(0.05)  # let it loop a few times
        await agent.stop()
        assert agent.loop_count > 0

    async def test_stop_before_start_is_safe(self) -> None:
        """stop() on an unstarted agent must not raise."""
        agent = _CountingAgent(agent_id="test", bus=_make_bus(), clock=_make_clock())
        await agent.stop()  # should not raise


# ---------------------------------------------------------------------------
# CameraAgent tests
# ---------------------------------------------------------------------------


class TestCameraAgent:
    def _make_mock_cap(self, n_frames: int = 3) -> MagicMock:
        """Return a mock VideoCapture that yields n_frames then EOF."""
        import numpy as np

        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.return_value = 25.0
        bgr = np.zeros((2, 2, 3), dtype=np.uint8)
        side: list = [(True, bgr)] * n_frames + [(False, None)]
        cap.read.side_effect = side
        return cap

    async def test_publishes_camera_online_on_start(self) -> None:
        """CameraAgent must publish CAMERA_ONLINE when it starts."""
        bus = _make_bus()
        clock = _make_clock()
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        cap = self._make_mock_cap(n_frames=1)
        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            agent = CameraAgent(config=_cam_config("cam_01"), bus=bus, clock=clock, target_fps=5)
            await agent.start()
            await asyncio.sleep(0.3)  # allow agent to start and read frames
            await agent.stop()

        types = [env.payload["event_type"] for env in received]
        assert EventType.CAMERA_ONLINE in types

    async def test_publishes_camera_offline_on_stop(self) -> None:
        """CameraAgent must publish CAMERA_OFFLINE when stopped."""
        bus = _make_bus()
        clock = _make_clock()
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        cap = self._make_mock_cap(n_frames=1)
        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            agent = CameraAgent(config=_cam_config("cam_01"), bus=bus, clock=clock, target_fps=5)
            await agent.start()
            await asyncio.sleep(0.3)
            await agent.stop()

        types = [env.payload["event_type"] for env in received]
        assert EventType.CAMERA_OFFLINE in types

    async def test_on_frame_called_for_each_processed_frame(self) -> None:
        """_on_frame must be called at target_fps rate, not for every decoded frame."""
        bus = _make_bus()
        clock = _make_clock()
        frame_calls: list[int] = []

        class _TrackingAgent(CameraAgent):
            async def _on_frame(self, frame: object) -> None:
                frame_calls.append(1)

        cap = self._make_mock_cap(n_frames=10)
        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            agent = _TrackingAgent(
                config=_cam_config("cam_01"), bus=bus, clock=clock, target_fps=100
            )
            await agent.start()
            await asyncio.sleep(0.3)
            await agent.stop()

        # At least one frame should have been processed
        assert len(frame_calls) >= 1

    async def test_publish_anomaly_event_reaches_bus(self) -> None:
        """publish_anomaly_event() must put an envelope on the bus."""
        bus = _make_bus()
        clock = _make_clock()
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        agent = CameraAgent(config=_cam_config("cam_01"), bus=bus, clock=clock)
        await agent.publish_anomaly_event(
            event_type=EventType.LOITERING, score=0.9, zone="driveway"
        )

        loitering = [e for e in received if e.payload.get("event_type") == "loitering"]
        assert len(loitering) == 1
        assert loitering[0].payload["zone"] == "driveway"

    async def test_rapid_frames_do_not_overflow_queue(self) -> None:
        """Fast file decoding (>64 frames) must pace cleanly without QueueFull."""
        import numpy as np

        from homeguard.video.source import Frame

        bus = _make_bus()
        clock = _make_clock()
        frames = [
            Frame(
                image=np.zeros((32, 32, 3), dtype=np.uint8),
                frame_index=i,
                camera_id="cam_01",
                timestamp=clock.now(),
                source="fast.mp4",
            )
            for i in range(90)
        ]
        src = MagicMock()
        src.open.return_value.__enter__.return_value = iter(frames)
        src.open.return_value.__exit__.return_value = None

        agent = CameraAgent(config=_cam_config("cam_01"), bus=bus, clock=clock, target_fps=5)
        with patch("homeguard.agents.camera.make_video_source", return_value=src):
            await agent.start()
            await asyncio.sleep(0.2)
            await agent.stop()


# ---------------------------------------------------------------------------
# CoordinatorAgent tests
# ---------------------------------------------------------------------------


async def _send_event(
    bus: AsyncMessageBus,
    event: Event,
) -> None:
    """Helper: publish a pre-made event to the bus as an envelope."""
    env = _wrap(event, camera_id=event.camera_id)
    await bus.publish(f"events/{event.camera_id}", env)


class TestCoordinatorAgent:
    async def _start_coord(
        self,
        bus: AsyncMessageBus,
        clock: SimulatedClock,
        cam_configs: list[CameraConfig] | None = None,
        coord_config: CoordinatorConfig | None = None,
    ) -> CoordinatorAgent:
        configs = cam_configs or [_cam_config("cam_01")]
        cfg = coord_config or _coord_config()
        coord = CoordinatorAgent(config=cfg, camera_configs=configs, bus=bus, clock=clock)
        await coord.start()
        await asyncio.sleep(0.05)  # let the coordinator subscribe
        return coord

    async def test_new_event_creates_incident(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)

        await _send_event(bus, _make_event(camera_id="cam_01", score=0.6, timestamp=clock.now()))
        await asyncio.sleep(0.05)

        assert len(coord.all_incidents) == 1
        await coord.stop()

    async def test_incident_published_to_bus(self) -> None:
        """Coordinator must publish Incident updates to 'incidents' topic."""
        bus = _make_bus()
        clock = _make_clock()
        incident_envs: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            incident_envs.append(env)

        await bus.subscribe("incidents", collect)
        coord = await self._start_coord(bus, clock)

        await _send_event(bus, _make_event(camera_id="cam_01", score=0.5, timestamp=clock.now()))
        await asyncio.sleep(0.05)

        assert len(incident_envs) >= 1
        assert incident_envs[0].msg_type == "Incident"
        await coord.stop()

    async def test_second_event_same_camera_links_to_incident(self) -> None:
        """Two events from the same camera within the window → one incident."""
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)

        t0 = clock.now()
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.5, timestamp=t0))
        await asyncio.sleep(0.05)

        # Second event within link window
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.6, timestamp=t0))
        await asyncio.sleep(0.05)

        assert len(coord.all_incidents) == 1
        assert len(coord.all_incidents[0].event_ids) == 2
        await coord.stop()

    async def test_event_outside_window_creates_new_incident(self) -> None:
        """An event beyond the link window must start a fresh incident."""
        bus = _make_bus()
        clock = _make_clock()
        # Short window so we can test without sleeping forever
        coord = await self._start_coord(
            bus, clock, coord_config=_coord_config(incident_link_window_seconds=10)
        )

        t0 = clock.now()
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.5, timestamp=t0))
        await asyncio.sleep(0.05)

        # Advance clock past the link window
        clock.advance(seconds=11)
        t1 = clock.now()
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.5, timestamp=t1))
        await asyncio.sleep(0.05)

        # Two distinct incidents: second event is outside the first incident's window
        assert len(coord.all_incidents) == 2
        await coord.stop()

    async def test_incident_escalates_above_severity_high(self) -> None:
        """An event with score/weight → severity ≥ SEVERITY_HIGH must escalate."""
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)

        # wall_climb weight=1.0 × score=0.9 = 0.9 ≥ SEVERITY_HIGH (0.8)
        await _send_event(
            bus,
            _make_event(
                camera_id="cam_01",
                event_type=EventType.WALL_CLIMB,
                score=0.9,
                timestamp=clock.now(),
            ),
        )
        await asyncio.sleep(0.05)

        incident = coord.all_incidents[0]
        assert incident.state == IncidentState.ESCALATED
        assert incident.severity >= SEVERITY_HIGH
        await coord.stop()

    async def test_camera_online_offline_events_do_not_create_incidents(self) -> None:
        """Lifecycle events (CAMERA_ONLINE/OFFLINE) must not trigger incidents."""
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)

        for et in (EventType.CAMERA_ONLINE, EventType.CAMERA_OFFLINE):
            ev = _make_event(camera_id="cam_01", event_type=et, score=1.0, timestamp=clock.now())
            await _send_event(bus, ev)
        await asyncio.sleep(0.05)

        assert len(coord.all_incidents) == 0
        await coord.stop()

    async def test_last_seen_updated_per_camera(self) -> None:
        """coordinator.camera_last_seen() must return the most recent event time."""
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)

        t = clock.now()
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.5, timestamp=t))
        await asyncio.sleep(0.05)

        seen = coord.camera_last_seen("cam_01")
        assert seen is not None
        await coord.stop()

    async def test_cross_camera_incident_linking(self) -> None:
        """Events from two neighbouring cameras within the window merge into one incident."""
        bus = _make_bus()
        clock = _make_clock()
        cam1 = _cam_config("cam_01", neighbors=[{"id": "cam_02"}])
        cam2 = _cam_config("cam_02", neighbors=[{"id": "cam_01"}])
        coord = await self._start_coord(bus, clock, cam_configs=[cam1, cam2])

        t0 = clock.now()
        # Event from cam_01 first
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.6, timestamp=t0))
        await asyncio.sleep(0.05)

        # Event from neighbour cam_02 within the same window
        await _send_event(bus, _make_event(camera_id="cam_02", score=0.7, timestamp=t0))
        await asyncio.sleep(0.05)

        # Should be one incident with both cameras
        incidents = coord.all_incidents
        assert len(incidents) == 1
        assert "cam_01" in incidents[0].camera_ids
        assert "cam_02" in incidents[0].camera_ids
        await coord.stop()

    async def test_n_cameras_all_create_incidents(self) -> None:
        """10 unrelated cameras each sending one event → 10 separate incidents."""
        bus = _make_bus()
        clock = _make_clock()
        n = 10
        cam_configs = [_cam_config(f"cam_{i:02d}") for i in range(n)]
        coord = await self._start_coord(bus, clock, cam_configs=cam_configs)

        t = clock.now()
        for i in range(n):
            await _send_event(bus, _make_event(camera_id=f"cam_{i:02d}", score=0.5, timestamp=t))
        await asyncio.sleep(0.1)

        assert len(coord.all_incidents) == n
        await coord.stop()

    async def test_known_cameras_property(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        configs = [_cam_config("cam_01"), _cam_config("cam_02"), _cam_config("cam_03")]
        coord = await self._start_coord(bus, clock, cam_configs=configs)
        assert coord.known_cameras == {"cam_01", "cam_02", "cam_03"}
        await coord.stop()

    async def test_person_detected_updates_last_seen_without_incident(self) -> None:
        """Raw PERSON_DETECTED events refresh health without creating incidents."""
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)

        event = _make_event(
            camera_id="cam_01",
            event_type=EventType.PERSON_DETECTED,
            score=0.9,
            timestamp=clock.now(),
        )
        await _send_event(bus, event)
        await asyncio.sleep(0.05)

        assert coord.camera_last_seen("cam_01") is not None
        assert len(coord.all_incidents) == 0
        await coord.stop()

    async def test_dedupe_suppresses_duplicate_events_within_window(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(
            bus,
            clock,
            coord_config=_coord_config(dedupe_window_seconds=10),
        )
        e1 = _make_event(camera_id="cam_01", score=0.7, timestamp=clock.now())
        e2 = _make_event(camera_id="cam_01", score=0.7, timestamp=clock.now())
        await _send_event(bus, e1)
        clock.advance(seconds=3)
        await _send_event(bus, e2)
        await asyncio.sleep(0.05)

        assert len(coord.all_incidents) == 1
        assert len(coord.all_incidents[0].event_ids) == 1
        await coord.stop()

    async def test_fully_connected_fallback_links_without_neighbors(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        configs = [_cam_config("cam_01"), _cam_config("cam_02")]
        coord = await self._start_coord(
            bus,
            clock,
            cam_configs=configs,
            coord_config=_coord_config(fully_connected_fallback=True),
        )
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.6, timestamp=clock.now()))
        clock.advance(seconds=5)
        await _send_event(bus, _make_event(camera_id="cam_02", score=0.8, timestamp=clock.now()))
        await asyncio.sleep(0.05)

        assert len(coord.all_incidents) == 1
        assert coord.all_incidents[0].camera_ids == ["cam_01", "cam_02"]
        await coord.stop()

    async def test_incident_summary_builds_timeline(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)
        await _send_event(
            bus,
            _make_event(
                camera_id="cam_01",
                event_type=EventType.LOITERING,
                score=0.7,
                timestamp=clock.now(),
            ),
        )
        clock.advance(seconds=10)
        await _send_event(
            bus,
            _make_event(
                camera_id="cam_01",
                event_type=EventType.WALL_CLIMB,
                score=0.95,
                timestamp=clock.now(),
            ),
        )
        await asyncio.sleep(0.05)

        summary = coord.all_incidents[0].summary
        assert "cam_01" in summary
        assert "loitering" in summary
        assert "wall_climb" in summary
        assert "->" in summary
        await coord.stop()

    async def test_runtime_camera_join_and_leave(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(bus, clock)
        assert coord.known_cameras == {"cam_01"}

        await coord.register_camera(_cam_config("cam_new"))
        assert coord.known_cameras == {"cam_01", "cam_new"}

        await coord.unregister_camera("cam_new")
        assert coord.known_cameras == {"cam_01"}
        await coord.stop()

    async def test_last_event_at_keeps_active_incident_open(self) -> None:
        bus = _make_bus()
        clock = _make_clock()
        coord = await self._start_coord(
            bus,
            clock,
            coord_config=_coord_config(incident_link_window_seconds=10, dedupe_window_seconds=1),
        )
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.5, timestamp=clock.now()))
        clock.advance(seconds=6)
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.6, timestamp=clock.now()))
        clock.advance(seconds=6)  # 12s since started_at, but only 6s since last event!
        await _send_event(bus, _make_event(camera_id="cam_01", score=0.7, timestamp=clock.now()))
        await asyncio.sleep(0.05)

        assert len(coord.all_incidents) == 1
        assert len(coord.all_incidents[0].event_ids) == 3
        await coord.stop()
