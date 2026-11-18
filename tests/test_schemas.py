"""
Tests for core schemas: Event, Incident, Envelope, and config models.

Updated for review fixes:
- All timestamps are UTC-aware (naive datetimes rejected)
- BoundingBox and Point use normalised [0,1] coords
- NightHours.is_night() handles midnight-crossing windows
- Neighbor validation (self-loop, missing id)
- Envelope.decode() round-trip
- Severity enum dropped; constants used
"""

from __future__ import annotations

from datetime import UTC, datetime, time

import pytest

from homeguard.core.config import (
    CameraConfig,
    CamerasConfig,
    NightHours,
    SystemConfig,
    Zone,
)
from homeguard.core.schemas import (
    SEVERITY_HIGH,
    SEVERITY_LOW,
    BoundingBox,
    Envelope,
    Event,
    EventType,
    Incident,
    IncidentState,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _naive_now() -> datetime:
    """Intentionally naive (no timezone) — used to test rejection."""
    return datetime.now()  # noqa: DTZ005


def _make_event(**overrides: object) -> Event:
    defaults: dict[str, object] = {
        "camera_id": "cam_01",
        "event_type": EventType.LOITERING,
        "score": 0.75,
        "timestamp": _utcnow(),
    }
    defaults.update(overrides)
    return Event.model_validate(defaults)


def _camera(id: str = "cam_01", source: str = "data/videos/test.mp4") -> CameraConfig:
    return CameraConfig(id=id, source=source)


# ---------------------------------------------------------------------------
# Event tests
# ---------------------------------------------------------------------------


class TestEvent:
    def test_minimal_valid(self) -> None:
        ev = _make_event()
        assert ev.camera_id == "cam_01"
        assert ev.event_type == EventType.LOITERING
        assert 0.0 <= ev.score <= 1.0
        assert ev.id

    def test_all_event_types_valid(self) -> None:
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
        ev = _make_event()
        with pytest.raises(Exception):  # pydantic raises ValidationError on frozen model
            ev.score = 0.5  # noqa: B010

    def test_optional_fields_default_none(self) -> None:
        ev = _make_event()
        assert ev.track_id is None
        assert ev.zone is None
        assert ev.bbox is None
        assert ev.evidence is None
        assert ev.metadata == {}

    def test_unique_ids(self) -> None:
        ev1 = _make_event()
        ev2 = _make_event()
        assert ev1.id != ev2.id

    # -- UTC timestamp enforcement (Fix 3) -----------------------------------

    def test_utc_aware_timestamp_accepted(self) -> None:
        """UTC-aware timestamp must be accepted."""
        ev = _make_event(timestamp=datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC))
        assert ev.timestamp.tzinfo is not None

    def test_naive_timestamp_rejected(self) -> None:
        """Naive datetime (no tzinfo) must be rejected with a clear message."""
        with pytest.raises(ValueError, match="UTC-aware"):
            _make_event(timestamp=_naive_now())


# ---------------------------------------------------------------------------
# BoundingBox normalised coordinates (Fix 1 — schema side)
# ---------------------------------------------------------------------------


class TestBoundingBox:
    def test_valid_normalised(self) -> None:
        bb = BoundingBox(x=0.1, y=0.2, width=0.3, height=0.4)
        assert bb.x == 0.1

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            BoundingBox(x=1.5, y=0.2, width=0.3, height=0.4)

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            BoundingBox(x=-0.1, y=0.2, width=0.3, height=0.4)

    def test_zero_and_one_are_valid_boundaries(self) -> None:
        bb = BoundingBox(x=0.0, y=0.0, width=1.0, height=1.0)
        assert bb.width == 1.0


# ---------------------------------------------------------------------------
# Incident tests
# ---------------------------------------------------------------------------


class TestIncident:
    def test_default_state_is_open(self) -> None:
        inc = Incident(started_at=_utcnow())
        assert inc.state == IncidentState.OPEN

    def test_state_transitions(self) -> None:
        inc = Incident(started_at=_utcnow())
        inc.state = IncidentState.ESCALATED
        assert inc.state == IncidentState.ESCALATED

    def test_severity_bounds(self) -> None:
        with pytest.raises(ValueError):
            Incident(started_at=_utcnow(), severity=1.5)

    def test_camera_ids_accumulated(self) -> None:
        inc = Incident(started_at=_utcnow(), camera_ids=["cam_01", "cam_02"])
        assert len(inc.camera_ids) == 2

    def test_naive_started_at_rejected(self) -> None:
        """Naive datetimes must be rejected on Incident too."""
        with pytest.raises(ValueError, match="UTC-aware"):
            Incident(started_at=_naive_now())

    def test_severity_constants_usable(self) -> None:
        """Severity constants must be plain floats in [0,1]."""
        inc = Incident(started_at=_utcnow(), severity=SEVERITY_HIGH)
        assert inc.severity >= SEVERITY_LOW
        assert inc.severity == SEVERITY_HIGH


# ---------------------------------------------------------------------------
# Envelope tests
# ---------------------------------------------------------------------------


class TestEnvelope:
    def test_from_event_roundtrip(self) -> None:
        ev = _make_event()
        env = Envelope.from_event(ev, sender="cam_agent_01", sent_at=_utcnow())
        assert env.msg_type == "Event"
        assert env.sender == "cam_agent_01"
        assert env.topic == f"events/{ev.camera_id}"
        assert env.schema_version == "1.0"
        assert env.payload["camera_id"] == ev.camera_id

    def test_from_incident_roundtrip(self) -> None:
        inc = Incident(started_at=_utcnow(), camera_ids=["cam_01"])
        env = Envelope.from_incident(inc, sender="coordinator", sent_at=_utcnow())
        assert env.msg_type == "Incident"
        assert env.topic == "incidents"

    def test_envelope_is_frozen(self) -> None:
        ev = _make_event()
        env = Envelope.from_event(ev, sender="x", sent_at=_utcnow())
        with pytest.raises(Exception):  # pydantic raises ValidationError on frozen model
            env.sender = "y"  # noqa: B010

    def test_naive_sent_at_rejected(self) -> None:
        ev = _make_event()
        with pytest.raises(ValueError, match="UTC-aware"):
            Envelope.from_event(ev, sender="x", sent_at=_naive_now())

    # -- Envelope.decode() (smaller point) -----------------------------------

    def test_decode_event(self) -> None:
        """Envelope.decode() must reconstruct an identical Event."""
        original = _make_event()
        env = Envelope.from_event(original, sender="agent", sent_at=_utcnow())
        decoded = env.decode()
        assert isinstance(decoded, Event)
        assert decoded.id == original.id
        assert decoded.camera_id == original.camera_id
        assert decoded.event_type == original.event_type

    def test_decode_incident(self) -> None:
        """Envelope.decode() must reconstruct an Incident."""
        original = Incident(started_at=_utcnow(), camera_ids=["cam_01"])
        env = Envelope.from_incident(original, sender="coord", sent_at=_utcnow())
        decoded = env.decode()
        assert isinstance(decoded, Incident)
        assert decoded.id == original.id

    def test_decode_unknown_type_raises(self) -> None:
        """decode() must raise ValueError for unknown msg_type."""
        env = Envelope(
            msg_type="Heartbeat",
            sender="x",
            topic="health",
            sent_at=_utcnow(),
            payload={},
        )
        with pytest.raises(ValueError, match="Heartbeat"):
            env.decode()


# ---------------------------------------------------------------------------
# NightHours tests (Fix 2 — midnight crossing)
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

    # -- is_night() with midnight-crossing -----------------------------------

    def test_is_night_non_wrapping_inside(self) -> None:
        """Non-wrapping window: 00:00–06:00, 03:00 is night."""
        nh = NightHours(start="00:00", end="06:00")
        assert nh.is_night(time(3, 0)) is True

    def test_is_night_non_wrapping_outside(self) -> None:
        """Non-wrapping window: 00:00–06:00, 12:00 is day."""
        nh = NightHours(start="00:00", end="06:00")
        assert nh.is_night(time(12, 0)) is False

    def test_is_night_wrapping_before_midnight(self) -> None:
        """Wrapping window: 22:00–06:00, 23:30 is night."""
        nh = NightHours(start="22:00", end="06:00")
        assert nh.is_night(time(23, 30)) is True

    def test_is_night_wrapping_after_midnight(self) -> None:
        """Wrapping window: 22:00–06:00, 02:00 is night."""
        nh = NightHours(start="22:00", end="06:00")
        assert nh.is_night(time(2, 0)) is True

    def test_is_night_wrapping_daytime(self) -> None:
        """Wrapping window: 22:00–06:00, 14:00 is day."""
        nh = NightHours(start="22:00", end="06:00")
        assert nh.is_night(time(14, 0)) is False

    def test_is_night_at_boundary_start(self) -> None:
        """Exactly at start boundary is considered night."""
        nh = NightHours(start="22:00", end="06:00")
        assert nh.is_night(time(22, 0)) is True

    def test_is_night_at_boundary_end(self) -> None:
        """Exactly at end boundary is considered night."""
        nh = NightHours(start="22:00", end="06:00")
        assert nh.is_night(time(6, 0)) is True


# ---------------------------------------------------------------------------
# Zone normalised coordinates (Fix 1 — config side)
# ---------------------------------------------------------------------------


class TestZoneNormalisedCoords:
    def test_valid_normalised_polygon(self) -> None:
        z = Zone(
            name="door",
            polygon=[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
        )
        assert z.name == "door"

    def test_pixel_coords_rejected(self) -> None:
        """Pixel coordinates like [100, 200] must be rejected."""
        with pytest.raises(ValueError, match="normalised"):
            Zone(
                name="door",
                polygon=[[100.0, 200.0], [300.0, 200.0], [300.0, 400.0]],
            )

    def test_zone_needs_three_points(self) -> None:
        with pytest.raises(ValueError, match="3 points"):
            Zone(name="z", polygon=[[0.0, 0.0], [0.5, 0.5]])


# ---------------------------------------------------------------------------
# CameraConfig / CamerasConfig tests (Fix 4 — neighbor validation)
# ---------------------------------------------------------------------------


class TestCameraConfig:
    def test_minimal_valid(self) -> None:
        cam = _camera()
        assert cam.id == "cam_01"
        assert cam.night_hours.start == "22:00"

    def test_empty_id_raises(self) -> None:
        with pytest.raises(ValueError, match="camera id"):
            _camera(id="  ")

    def test_empty_source_raises(self) -> None:
        with pytest.raises(ValueError, match="source"):
            CameraConfig(id="cam_01", source="  ")


class TestCamerasConfig:
    def _make_config(self, n: int) -> CamerasConfig:
        cameras = [CameraConfig(id=f"cam_{i:02d}", source="data/test.mp4") for i in range(n)]
        return CamerasConfig(cameras=cameras)

    def test_one_camera(self) -> None:
        assert len(self._make_config(1).cameras) == 1

    def test_three_cameras(self) -> None:
        assert len(self._make_config(3).cameras) == 3

    def test_ten_cameras(self) -> None:
        assert len(self._make_config(10).cameras) == 10

    def test_duplicate_ids_raise(self) -> None:
        with pytest.raises(ValueError, match="duplicate camera ids"):
            CamerasConfig(
                cameras=[
                    CameraConfig(id="cam_x", source="a.mp4"),
                    CameraConfig(id="cam_x", source="b.mp4"),
                ]
            )

    def test_empty_camera_list_raises(self) -> None:
        with pytest.raises(ValueError):
            CamerasConfig(cameras=[])

    # -- Neighbor validation (Fix 4) -----------------------------------------

    def test_self_neighbor_raises(self) -> None:
        """A camera that lists itself as a neighbor must be rejected."""
        with pytest.raises(ValueError, match="self-loop"):
            CamerasConfig(
                cameras=[
                    CameraConfig.model_validate(
                        {"id": "cam_01", "source": "file.mp4", "neighbors": [{"id": "cam_01"}]}
                    )
                ]
            )

    def test_unknown_neighbor_id_raises(self) -> None:
        """A neighbor id that doesn't exist in the config must be rejected."""
        with pytest.raises(ValueError, match="does not exist"):
            CamerasConfig(
                cameras=[
                    CameraConfig.model_validate(
                        {"id": "cam_01", "source": "file.mp4", "neighbors": [{"id": "cam_ghost"}]}
                    )
                ]
            )

    def test_valid_neighbor_references(self) -> None:
        """Two cameras that reference each other must be accepted."""
        cfg = CamerasConfig(
            cameras=[
                CameraConfig.model_validate(
                    {"id": "cam_01", "source": "a.mp4", "neighbors": [{"id": "cam_02"}]}
                ),
                CameraConfig.model_validate(
                    {"id": "cam_02", "source": "b.mp4", "neighbors": [{"id": "cam_01"}]}
                ),
            ]
        )
        assert len(cfg.cameras) == 2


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
