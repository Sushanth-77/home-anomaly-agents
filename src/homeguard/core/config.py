"""
Pydantic v2 config models for cameras.yaml and system.yaml.

Design rationale:
- Parsing YAML into typed models catches config errors at startup, not at runtime.
- Camera count is arbitrary — CamerasConfig holds a plain list.
- Polygon / line definitions live here so the rule engine (task 4) can consume
  them without knowing about YAML at all.
- Validation is strict enough to catch common mistakes (empty ids, bad times)
  but not so strict that it blocks experimentation.
"""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Geometry primitives (used by zones and trip-wires)
# ---------------------------------------------------------------------------

Point = Annotated[list[float], Field(min_length=2, max_length=2)]
"""A 2-D pixel coordinate [x, y]."""


class ZoneType(str):
    """Allowed zone type strings (kept as plain str for YAML friendliness)."""

    DOOR = "door"
    RESTRICTED = "restricted"
    PUBLIC = "public"


class Zone(BaseModel):
    """A named polygon region within the camera frame."""

    name: str
    type: str = "public"  # door | restricted | public
    polygon: list[Point]  # at least 3 vertices

    @field_validator("polygon")
    @classmethod
    def at_least_three_points(cls, v: list[Point]) -> list[Point]:
        """A polygon needs at least 3 vertices to enclose an area."""
        if len(v) < 3:
            raise ValueError("polygon must have at least 3 points")
        return v


class TripLine(BaseModel):
    """A directed line for entry/exit counting."""

    name: str
    points: list[Point] = Field(min_length=2, max_length=2)  # exactly 2 endpoints
    direction: str = ""  # e.g. "top_to_bottom"; empty = both directions


# ---------------------------------------------------------------------------
# Night-hours definition
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"^\d{2}:\d{2}$")


class NightHours(BaseModel):
    """Time window (HH:MM) during which night-presence rules apply.

    start and end are local-time strings, not aware datetimes.
    The clock implementation is responsible for time-zone handling.
    start > end is allowed and means the window wraps midnight
    (e.g. 22:00 → 06:00).
    """

    start: str  # "HH:MM"
    end: str  # "HH:MM"

    @field_validator("start", "end")
    @classmethod
    def valid_hhmm(cls, v: str) -> str:
        """Reject anything that isn't HH:MM."""
        if not _TIME_RE.match(v):
            raise ValueError(f"time must be HH:MM, got '{v}'")
        hour, minute = map(int, v.split(":"))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"time out of range: '{v}'")
        return v


# ---------------------------------------------------------------------------
# Neighbor (for the camera adjacency graph in the coordinator)
# ---------------------------------------------------------------------------


class Neighbor(BaseModel):
    """An adjacent camera with optional expected transit time."""

    id: str
    transit_seconds: int | None = None  # None = unknown / fully-connected fallback


# ---------------------------------------------------------------------------
# CameraConfig — one entry in cameras.yaml
# ---------------------------------------------------------------------------


class CameraConfig(BaseModel):
    """Full configuration for a single camera.

    'source' is intentionally a plain string so it can be a file path,
    an RTSP URL, or a webcam index string ("0") — the VideoSource factory
    interprets it at runtime.
    """

    id: str
    source: str  # file path | rtsp://... | "0" (webcam)
    location: str = ""  # human-readable label for logs/UI
    night_hours: NightHours = Field(default_factory=lambda: NightHours(start="22:00", end="06:00"))
    zones: list[Zone] = Field(default_factory=list)
    lines: list[TripLine] = Field(default_factory=list)
    neighbors: list[Neighbor] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def id_not_empty(cls, v: str) -> str:
        """Camera ids are used as dict keys and log context — must be non-empty."""
        if not v.strip():
            raise ValueError("camera id must not be empty")
        return v

    @field_validator("source")
    @classmethod
    def source_not_empty(cls, v: str) -> str:
        """Source must be provided; we validate reachability at agent startup."""
        if not v.strip():
            raise ValueError("camera source must not be empty")
        return v


class CamerasConfig(BaseModel):
    """Root model for cameras.yaml.

    Validates that camera ids are unique across the whole config file.
    """

    cameras: list[CameraConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_camera_ids(self) -> CamerasConfig:
        """Duplicate camera ids would cause silent data corruption in the bus."""
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            seen: set[str] = set()
            dupes = [i for i in ids if i in seen or seen.add(i)]  # type: ignore[func-returns-value]
            raise ValueError(f"duplicate camera ids: {dupes}")
        return self


# ---------------------------------------------------------------------------
# System-level config models (system.yaml)
# ---------------------------------------------------------------------------


class CoordinatorConfig(BaseModel):
    """Tuning knobs for the CoordinatorAgent."""

    camera_timeout_seconds: int = 30
    incident_link_window_seconds: int = 120
    severity_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "wall_climb": 1.0,
            "entry_wrong_route": 0.9,
            "night_presence": 0.7,
            "loitering": 0.5,
            "normality_anomaly": 0.6,
            "camera_offline": 0.8,
        }
    )


class VlmConfig(BaseModel):
    """VLM verification is optional and async — never on the hot path."""

    enabled: bool = False
    backend: str = "none"  # none | local | openai | google
    model: str = ""
    clip_seconds: int = 5


class SystemConfig(BaseModel):
    """Root model for system.yaml."""

    target_fps: int = Field(default=5, ge=1, le=30)
    message_bus: str = "asyncio"
    clock_mode: str = "real"  # real | simulated
    log_level: str = "INFO"
    coordinator: CoordinatorConfig = Field(default_factory=CoordinatorConfig)
    vlm: VlmConfig = Field(default_factory=VlmConfig)
