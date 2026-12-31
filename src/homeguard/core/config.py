"""
Pydantic v2 config models for cameras.yaml and system.yaml.

Design rationale:
- Parsing YAML into typed models catches config errors at startup, not at runtime.
- Camera count is arbitrary — CamerasConfig holds a plain list.
- All geometry (zone polygons, trip-wire lines) uses normalised coordinates [0, 1]
  relative to frame width/height. This makes configs resolution-independent —
  a camera running at 1080p and one downscaled to 320×240 share the same config.
- Validation is strict enough to catch common mistakes (empty ids, bad times,
  self-referencing neighbors, missing neighbor ids) but not so strict that it
  blocks experimentation.
"""

from __future__ import annotations

import re
from datetime import time
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Geometry primitives (used by zones and trip-wires)
# ---------------------------------------------------------------------------


def _normalised(v: list[float]) -> list[float]:
    """Validate that a 2-D point uses normalised [0, 1] coordinates.

    Why normalised? Cameras have different resolutions and frames are downscaled
    for CPU speed. Normalised coords work identically regardless of resolution.
    """
    for coord in v:
        if not (0.0 <= coord <= 1.0):
            raise ValueError(
                f"coordinate {coord:.4f} is out of range [0, 1]. "
                "Zone and line coordinates must be normalised (divide pixel "
                "values by frame width/height)."
            )
    return v


Point = Annotated[list[float], Field(min_length=2, max_length=2), AfterValidator(_normalised)]
"""A 2-D point in normalised frame coordinates [x, y] where x, y ∈ [0, 1].

(0, 0) is top-left; (1, 1) is bottom-right.
Convert from pixels: x_norm = x_px / frame_width, y_norm = y_px / frame_height.
"""


class Zone(BaseModel):
    """A named polygon region within the camera frame.

    All polygon vertices must be in normalised coordinates.
    """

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
    """A directed line for entry/exit counting.

    Both endpoints must be in normalised coordinates.
    """

    name: str
    points: list[Point] = Field(min_length=2, max_length=2)  # exactly 2 endpoints
    direction: str = ""  # e.g. "top_to_bottom"; empty = both directions


# ---------------------------------------------------------------------------
# Night-hours definition
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"^\d{2}:\d{2}$")


class NightHours(BaseModel):
    """Time window (HH:MM local time) during which night-presence rules apply.

    start and end are local-time strings, not aware datetimes.
    start > end is explicitly supported and means the window wraps midnight
    (e.g. start=22:00, end=06:00 → night from 10 PM to 6 AM).

    Use is_night(t) to test membership — do not compare strings directly.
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

    def is_night(self, t: time) -> bool:
        """Return True if local time t falls within the night window.

        Handles midnight-crossing windows (e.g. 22:00 → 06:00):
          - Non-wrapping  (e.g. 00:00 → 06:00): start <= t <= end
          - Wrapping midnight (e.g. 22:00 → 06:00): t >= start OR t <= end
        """
        sh, sm = map(int, self.start.split(":"))
        eh, em = map(int, self.end.split(":"))
        start_t = time(sh, sm)
        end_t = time(eh, em)
        if start_t <= end_t:
            # Window does not cross midnight (e.g. 00:00 → 06:00)
            return start_t <= t <= end_t
        # Window crosses midnight (e.g. 22:00 → 06:00)
        return t >= start_t or t <= end_t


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
    normality_checkpoint: str | None = None
    normality_encoder: Literal["mobilenet", "dinov2"] = "mobilenet"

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

    Validates that:
    - Camera ids are unique.
    - No camera lists itself as a neighbor (self-loop in the graph).
    - Every neighbor id refers to a camera that exists in this config.
      (Catches typos early; a missing camera would otherwise fail silently.)
    """

    cameras: list[CameraConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_camera_graph(self) -> CamerasConfig:
        """Validate uniqueness and neighbor references."""
        ids = [c.id for c in self.cameras]
        id_set = set(ids)

        # 1. Duplicate id check
        if len(ids) != len(id_set):
            seen: set[str] = set()
            dupes = [i for i in ids if i in seen or seen.add(i)]  # type: ignore[func-returns-value]
            raise ValueError(f"duplicate camera ids: {dupes}")

        # 2. Neighbor validation
        for cam in self.cameras:
            for nb in cam.neighbors:
                if nb.id == cam.id:
                    raise ValueError(
                        f"camera '{cam.id}' lists itself as a neighbor — "
                        "self-loops are not allowed in the camera graph."
                    )
                if nb.id not in id_set:
                    raise ValueError(
                        f"camera '{cam.id}' has neighbor '{nb.id}' which does not "
                        "exist in this config. Add the camera or fix the typo."
                    )

        return self


# ---------------------------------------------------------------------------
# System-level config models (system.yaml)
# ---------------------------------------------------------------------------


class CoordinatorConfig(BaseModel):
    """Tuning knobs for the CoordinatorAgent."""

    camera_timeout_seconds: int = 30
    incident_link_window_seconds: int = 120
    dedupe_window_seconds: int = 0
    fully_connected_fallback: bool = False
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
