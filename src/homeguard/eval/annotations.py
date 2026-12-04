"""
Ground-truth annotation loader for custom recorded footage.

Design rationale:
- Validates YAML/JSON annotation files with Pydantic v2 at load time.
- Enforces UTC-aware timestamps (matching Event, Incident, and Clock).
- Returns GroundTruthInterval lists ready for evaluate_events(),
  evaluate_incidents(), and ReplayHarness.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from homeguard.eval.metrics import GroundTruthInterval


class AnnotationEntry(BaseModel):
    """Single annotated ground-truth interval in YAML/JSON."""

    start: datetime
    end: datetime
    camera_id: str | None = None
    label: str = "anomaly"

    @field_validator("start", "end")
    @classmethod
    def require_utc(cls, v: datetime) -> datetime:
        """All annotation timestamps must be timezone-aware."""
        if v.tzinfo is None:
            raise ValueError(
                "annotation timestamps must be UTC-aware (e.g. '2026-12-10T23:05:00Z')"
            )
        return v

    @model_validator(mode="after")
    def end_not_before_start(self) -> AnnotationEntry:
        """Ensure end >= start."""
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self

    def to_interval(self) -> GroundTruthInterval:
        """Convert to GroundTruthInterval for evaluation metrics."""
        return GroundTruthInterval(
            start=self.start,
            end=self.end,
            camera_id=self.camera_id,
            label=self.label,
        )


class AnnotationFile(BaseModel):
    """Root schema for a ground-truth annotation YAML/JSON file."""

    events: list[AnnotationEntry] = Field(default_factory=list)
    incidents: list[AnnotationEntry] = Field(default_factory=list)


def load_ground_truth(
    path: str | Path,
) -> tuple[list[GroundTruthInterval], list[GroundTruthInterval]]:
    """Load event-level and incident-level ground-truth intervals from YAML or JSON."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {file_path}")

    raw_text = file_path.read_text()
    if file_path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = yaml.safe_load(raw_text)

    parsed = AnnotationFile.model_validate(data or {})
    return (
        [e.to_interval() for e in parsed.events],
        [i.to_interval() for i in parsed.incidents],
    )
