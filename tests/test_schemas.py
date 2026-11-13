"""
Tests for core schemas: Event, Incident, Envelope, and config models.

Covers:
- Valid construction and field defaults
- Validation errors (bad score, empty ids, bad time strings)
- CamerasConfig with 1, 3, and 10 cameras
- Duplicate camera id detection
- Envelope round-trip
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from homeguard.core.config import (
    CameraConfig,
    CamerasConfig,
    NightHours,
    SystemConfig,
    Zone,
)
from homeguard.core.schemas import (
    Envelope,
    Event,
    EventType,
    Incident,
    IncidentState,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(tz=UTC)


def _make_event(**overrides: object) -> Event:
    defaults: dict = {
        "camera_id": "cam_01",
        "event_type": EventType.LOITERING,
        "score": 0.75,
        "timestamp": _now(),
    }
    defaults.update(overrides)
    return Event(**defaults)  # type: ignore[arg-type]


def _camera(id: str = "cam_01", source: str = "data/videos/test.mp4") -> dict:
    return {"id": id, "source": source}


# ---------------------------------------------------------------------------
# Event tests
# ---------------------------------------------------------------------------


class TestEvent:
    def test_minimal_valid(self) -> None:
        """Event with only required fields should be accepted."""
        ev = _make_event()
        assert ev.camera_id == "cam_01"
        assert ev.event_type == EventType.LOITERING
        assert 0.0 <= ev.score <= 1.0
        assert ev.id  # auto-generated UUID

    def test_all_event_types_valid(self) -> None:
        """Every EventType value must be constructable."""
        for et in EventType:
            ev = _make_event(event_type=et)
            assert ev.event_type == et

    def test_score_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="score"):
            _make_event(score=1.5)

    def test_negative_score_raises(self) -> None:
        with pytest.raises(ValueError, match="score"):
            _make_event(score=-0.1)

    def test_empty_camera_id_raises(self) -> None:
        with pytest.raises(ValueError, match="camera_id"):
            _make_event(camera_id="   ")

    def test_event_is_frozen(self) -> None:
        """Events must be immutable after construction."""
        ev = _make_event()
        with pytest.raises(Exception):  # ValidationError or TypeError
            ev.score = 0.5  # type: ignore[misc]

    def test_optional_fields_default_none(self) -> None:
        ev = _make_event()
        assert ev.track_id is None
        assert ev.zone is None
        assert ev.bbox is None
        assert ev.evidence is None
        assert ev.metadata == {}

    def test_unique_ids(self) -> None:
        """Two events created back-to-back must have different ids."""
        ev1 = _make_event()
        ev2 = _make_event()
        assert ev1.id != ev2.id


# ---------------------------------------------------------------------------
# Incident tests
# ---------------------------------------------------------------------------


class TestIncident:
    def test_default_state_is_open(self) -> None:
        inc = Incident(started_at=_now())
        assert inc.state == IncidentState.OPEN

    def test_state_transitions(self) -> None:
        inc = Incident(started_at=_now())
        inc.state = IncidentState.ESCALATED
        assert inc.state == IncidentState.ESCALATED

    def test_severity_bounds(self) -> None:
        with pytest.raises(ValueError):
            Incident(started_at=_now(), severity=1.5)

    def test_camera_ids_accumulated(self) -> None:
        inc = Incident(started_at=_now(), camera_ids=["cam_01", "cam_02"])
        assert len(inc.camera_ids) == 2


# ---------------------------------------------------------------------------
# Envelope tests
# ---------------------------------------------------------------------------


class TestEnvelope:
    def test_from_event_roundtrip(self) -> None:
        ev = _make_event()
        envelope = Envelope.from_event(ev, sender="cam_agent_01", sent_at=_now())
        assert envelope.msg_type == "Event"
        assert envelope.sender == "cam_agent_01"
        assert envelope.topic == f"events/{ev.camera_id}"
        assert envelope.schema_version == "1.0"
        # Payload must be JSON-serialisable dict
        payload = envelope.payload
        assert payload["camera_id"] == ev.camera_id
        assert payload["event_type"] == ev.event_type

    def test_from_incident_roundtrip(self) -> None:
        inc = Incident(started_at=_now(), camera_ids=["cam_01"])
        envelope = Envelope.from_incident(inc, sender="coordinator", sent_at=_now())
        assert envelope.msg_type == "Incident"
        assert envelope.topic == "incidents"

    def test_envelope_is_frozen(self) -> None:
        ev = _make_event()
        env = Envelope.from_event(ev, sender="x", sent_at=_now())
        with pytest.raises(Exception):
            env.sender = "y"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# NightHours tests
# ---------------------------------------------------------------------------


class TestNightHours:
    def test_valid_hours(self) -> None:
        nh = NightHours(start="22:00", end="06:00")
        assert nh.start == "22:00"

    def test_bad_format_raises(self) -> None:
        with pytest.raises(ValueError):
            NightHours(start="10pm", end="06:00")

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            NightHours(start="25:00", end="06:00")


# ---------------------------------------------------------------------------
# CameraConfig / CamerasConfig tests
# ---------------------------------------------------------------------------


class TestCameraConfig:
    def test_minimal_valid(self) -> None:
        cam = CameraConfig(**_camera())
        assert cam.id == "cam_01"
        assert cam.night_hours.start == "22:00"  # default

    def test_empty_id_raises(self) -> None:
        with pytest.raises(ValueError, match="camera id"):
            CameraConfig(**_camera(id="  "))

    def test_empty_source_raises(self) -> None:
        with pytest.raises(ValueError, match="source"):
            CameraConfig(id="cam_01", source="  ")

    def test_zone_needs_three_points(self) -> None:
        with pytest.raises(ValueError, match="3 points"):
            Zone(name="z", polygon=[[0, 0], [1, 1]])


class TestCamerasConfig:
    def _make_config(self, n: int) -> CamerasConfig:
        """Build a CamerasConfig with n cameras."""
        cameras = [_camera(id=f"cam_{i:02d}") for i in range(n)]
        return CamerasConfig(cameras=cameras)  # type: ignore[arg-type]

    def test_one_camera(self) -> None:
        cfg = self._make_config(1)
        assert len(cfg.cameras) == 1

    def test_three_cameras(self) -> None:
        cfg = self._make_config(3)
        assert len(cfg.cameras) == 3

    def test_ten_cameras(self) -> None:
        cfg = self._make_config(10)
        assert len(cfg.cameras) == 10

    def test_duplicate_ids_raise(self) -> None:
        with pytest.raises(ValueError, match="duplicate camera ids"):
            CamerasConfig(
                cameras=[  # type: ignore[arg-type]
                    _camera(id="cam_x"),
                    _camera(id="cam_x"),
                ]
            )

    def test_empty_camera_list_raises(self) -> None:
        with pytest.raises(ValueError):
            CamerasConfig(cameras=[])


# ---------------------------------------------------------------------------
# SystemConfig defaults test
# ---------------------------------------------------------------------------


class TestSystemConfig:
    def test_defaults(self) -> None:
        cfg = SystemConfig()
        assert cfg.target_fps == 5
        assert cfg.clock_mode == "real"
        assert cfg.vlm.enabled is False
        assert cfg.coordinator.camera_timeout_seconds == 30
