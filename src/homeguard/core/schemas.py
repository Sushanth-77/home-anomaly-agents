"""
Core event and incident schemas for HomeGuard.

Design rationale:
- Pydantic v2 for fast validation and easy JSON serialisation.
- UUIDs for all ids so agents can generate them independently (no central counter).
- score is always 0-1 so the coordinator can compare across cameras/rule types.
- Envelope wraps every message on the bus so consumers can route by type without
  deserialising the payload first.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum, StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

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
    CAMERA_OFFLINE = "camera_offline"  # camera agent lost its video source
    CAMERA_ONLINE = "camera_online"  # camera agent (re-)connected


# ---------------------------------------------------------------------------
# Supporting value objects
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (top-left origin)."""

    x: float
    y: float
    width: float
    height: float


class Evidence(BaseModel):
    """Optional references to raw evidence for an event.

    Kept optional so the runtime can emit lightweight events without I/O.
    Clip paths are relative to the data/ directory so they're never absolute.
    """

    frame_index: int | None = None  # which frame triggered the event
    clip_path: str | None = None  # relative path under data/
    thumbnail_path: str | None = None  # single representative frame


# ---------------------------------------------------------------------------
# Event — emitted by CameraAgent
# ---------------------------------------------------------------------------


class Event(BaseModel):
    """A single detected anomaly or status change from one camera.

    Immutable after creation (model_config frozen=True).
    The coordinator links multiple events into an Incident.
    """

    model_config = {"frozen": True}

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    camera_id: str
    track_id: str | None = None  # person track this event belongs to
    event_type: EventType
    score: float = Field(ge=0.0, le=1.0)  # confidence/anomaly score, 0–1
    timestamp: datetime  # from the injected Clock, not wall time
    zone: str | None = None  # zone name where event occurred
    bbox: BoundingBox | None = None  # bounding box of the subject
    evidence: Evidence | None = None  # frame / clip references
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("camera_id")
    @classmethod
    def camera_id_not_empty(cls, v: str) -> str:
        """Camera id must be a non-empty string."""
        if not v.strip():
            raise ValueError("camera_id must not be empty")
        return v


# ---------------------------------------------------------------------------
# Incident — aggregated by CoordinatorAgent
# ---------------------------------------------------------------------------


class IncidentState(StrEnum):
    """State machine for an incident's lifecycle."""

    OPEN = "open"  # receiving new events
    ESCALATED = "escalated"  # severity threshold crossed, alert sent
    RESOLVED = "resolved"  # no new events for timeout window
    FALSE_ALARM = "false_alarm"  # VLM or manual review dismissed it


class Severity(float, Enum):
    """Coarse severity bands for ranking and filtering.

    Float values allow comparison (severity >= Severity.HIGH).
    """

    LOW = 0.3
    MEDIUM = 0.6
    HIGH = 0.8
    CRITICAL = 1.0


class Incident(BaseModel):
    """A linked group of events across one or more cameras.

    Created and updated by CoordinatorAgent.
    Not frozen — the coordinator mutates state, severity and summary over time.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_ids: list[str] = Field(default_factory=list)  # Event.id references
    camera_ids: list[str] = Field(default_factory=list)  # deduplicated list
    state: IncidentState = IncidentState.OPEN
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    started_at: datetime
    ended_at: datetime | None = None
    summary: str = ""  # plain-language description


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
    sent_at: datetime  # from the sender's Clock
    payload: dict[str, Any]  # serialised payload (use .model_dump())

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
