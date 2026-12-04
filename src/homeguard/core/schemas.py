"""
Core event and incident schemas for HomeGuard.

Design rationale:
- Pydantic v2 for fast validation and easy JSON serialisation.
- UUIDs for all ids so agents can generate them independently (no central counter).
- score is always 0-1 (calibrated percentile of camera-local normal scores);
  if the normality model produces a raw distance, store it in metadata["raw_score"]
  and calibrate before setting score.
- All timestamps are UTC-aware datetimes. Mixing naive and aware causes confusing
  bugs, especially with SimulatedClock. Pydantic will reject naive datetimes.
- Envelope wraps every message on the bus so consumers can route by msg_type
  without deserialising the payload first.
- Severity is a plain float on Incident (0-1). Use the SEVERITY_* constants
  as named thresholds — one source of truth, no unused enum.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Severity threshold constants (replaces the unused Severity enum)
# Use these for comparisons: incident.severity >= SEVERITY_HIGH
# ---------------------------------------------------------------------------
SEVERITY_LOW: float = 0.3
SEVERITY_MEDIUM: float = 0.6
SEVERITY_HIGH: float = 0.8
SEVERITY_CRITICAL: float = 1.0


# ---------------------------------------------------------------------------
# Event type catalogue
# ---------------------------------------------------------------------------


class EventType(StrEnum):
    """All event types a camera agent can emit.

    String enum so the value is human-readable in logs and JSON.
    New types can be added here without breaking existing events.
    """

    LOITERING = "loitering"  # person dwells in zone too long
    WALL_CLIMB = "wall_climb"  # person crosses top-of-frame / wall line
    ENTRY_WRONG_ROUTE = "entry_wrong_route"  # entry via non-door region
    NIGHT_PRESENCE = "night_presence"  # person detected during night hours
    NORMALITY_ANOMALY = "normality_anomaly"  # contrastive model flags deviation
    PERSON_DETECTED = "person_detected"  # raw output of perception pipeline (Task 2)
    CAMERA_OFFLINE = "camera_offline"  # camera agent lost its video source
    CAMERA_ONLINE = "camera_online"  # camera agent (re-)connected


# ---------------------------------------------------------------------------
# Supporting value objects
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in normalised coordinates [0, 1].

    All coordinates are relative to frame width/height so they are
    resolution-independent. YOLO outputs are already in this format.
    x, y = top-left corner; width/height extend right and down.
    """

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(ge=0.0, le=1.0)
    height: float = Field(ge=0.0, le=1.0)


class Evidence(BaseModel):
    """Optional references to raw evidence for an event.

    Kept optional so the runtime can emit lightweight events without I/O.
    Clip paths are relative to the data/ directory so they're never absolute.
    """

    frame_index: int | None = None  # which frame triggered the event
    clip_path: str | None = None  # relative path under data/
    thumbnail_path: str | None = None  # single representative frame


# ---------------------------------------------------------------------------
# UTC datetime validator (reused by Event, Incident, Envelope)
# ---------------------------------------------------------------------------


def _require_utc(v: datetime) -> datetime:
    """Reject naive datetimes — all timestamps in HomeGuard must be UTC-aware.

    Why: mixing naive and aware datetimes causes Python TypeError at runtime,
    and SimulatedClock must produce consistent UTC values for deterministic tests.
    """
    if v.tzinfo is None:
        raise ValueError(
            "timestamp must be UTC-aware; use datetime.now(tz=timezone.utc) "
            "or clock.now() — never datetime.now() without a timezone."
        )
    return v


# ---------------------------------------------------------------------------
# Event — emitted by CameraAgent
# ---------------------------------------------------------------------------


class Event(BaseModel):
    """A single detected anomaly or status change from one camera.

    Immutable after creation (model_config frozen=True).
    The coordinator links multiple events into an Incident.

    score is calibrated to [0, 1] (e.g. as a percentile of this camera's
    normal score distribution). Store the raw model output in
    metadata["raw_score"] if needed for debugging.
    """

    model_config = {"frozen": True}

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    camera_id: str
    track_id: str | None = None  # person track this event belongs to
    event_type: EventType
    score: float = Field(ge=0.0, le=1.0)  # calibrated anomaly score, 0–1
    timestamp: datetime  # UTC-aware; from the injected Clock, never time.time()
    zone: str | None = None  # zone name where event occurred
    bbox: BoundingBox | None = None  # normalised bounding box of the subject
    evidence: Evidence | None = None  # frame / clip references
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("camera_id")
    @classmethod
    def camera_id_not_empty(cls, v: str) -> str:
        """Camera id must be a non-empty string."""
        if not v.strip():
            raise ValueError("camera_id must not be empty")
        return v

    @field_validator("timestamp")
    @classmethod
    def timestamp_utc(cls, v: datetime) -> datetime:
        """Timestamps must be UTC-aware."""
        return _require_utc(v)


# ---------------------------------------------------------------------------
# Incident — aggregated by CoordinatorAgent
# ---------------------------------------------------------------------------


class IncidentState(StrEnum):
    """State machine for an incident's lifecycle."""

    OPEN = "open"  # receiving new events
    ESCALATED = "escalated"  # severity threshold crossed, alert sent
    RESOLVED = "resolved"  # no new events for timeout window
    FALSE_ALARM = "false_alarm"  # VLM or manual review dismissed it


class Incident(BaseModel):
    """A linked group of events across one or more cameras.

    Created and updated by CoordinatorAgent.
    Not frozen — the coordinator mutates state, severity and summary over time.
    Use SEVERITY_* constants to interpret the severity float.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_ids: list[str] = Field(default_factory=list)  # Event.id references
    camera_ids: list[str] = Field(default_factory=list)  # deduplicated list
    state: IncidentState = IncidentState.OPEN
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    started_at: datetime  # UTC-aware
    ended_at: datetime | None = None
    summary: str = ""  # plain-language description

    @field_validator("started_at", "ended_at")
    @classmethod
    def datetimes_utc(cls, v: datetime | None) -> datetime | None:
        """All datetimes on Incident must be UTC-aware."""
        if v is None:
            return v
        return _require_utc(v)


# ---------------------------------------------------------------------------
# Envelope — wraps every message on the MessageBus
# ---------------------------------------------------------------------------


class Envelope(BaseModel):
    """Transport wrapper for all messages on the bus.

    Having a versioned envelope means consumers can inspect `msg_type` and
    `schema_version` before deserialising the payload, and older consumers
    can safely skip unknown types.
    """

    model_config = {"frozen": True}

    msg_type: str  # e.g. "Event", "Incident", "Heartbeat"
    schema_version: str = "1.0"  # bump when payload schema breaks
    sender: str  # agent id that sent this message
    topic: str  # bus topic this was published on
    sent_at: datetime  # UTC-aware; from the sender's Clock
    payload: dict[str, Any]  # serialised payload (use .model_dump(mode="json"))

    @field_validator("sent_at")
    @classmethod
    def sent_at_utc(cls, v: datetime) -> datetime:
        """sent_at must be UTC-aware."""
        return _require_utc(v)

    @classmethod
    def from_event(cls, event: Event, sender: str, sent_at: datetime) -> Envelope:
        """Convenience constructor: wrap an Event into an Envelope."""
        return cls(
            msg_type="Event",
            sender=sender,
            topic=f"events/{event.camera_id}",
            sent_at=sent_at,
            payload=event.model_dump(mode="json"),
        )

    @classmethod
    def from_incident(cls, incident: Incident, sender: str, sent_at: datetime) -> Envelope:
        """Convenience constructor: wrap an Incident into an Envelope."""
        return cls(
            msg_type="Incident",
            sender=sender,
            topic="incidents",
            sent_at=sent_at,
            payload=incident.model_dump(mode="json"),
        )

    def decode(self) -> Event | Incident:
        """Decode the payload back into the original model, identified by msg_type.

        Why: consumers should not inspect raw dicts — this is the single place
        that knows how to map msg_type → model class.
        Raises ValueError for unknown msg_type.
        """
        if self.msg_type == "Event":
            return Event.model_validate(self.payload)
        if self.msg_type == "Incident":
            return Incident.model_validate(self.payload)
        raise ValueError(
            f"Cannot decode envelope with msg_type={self.msg_type!r}. "
            "Known types: 'Event', 'Incident'."
        )


def utc_now() -> datetime:
    """Return current UTC time. Use this instead of datetime.now() everywhere."""
    return datetime.now(tz=UTC)
