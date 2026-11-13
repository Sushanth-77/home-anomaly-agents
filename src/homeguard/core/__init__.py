"""homeguard.core — schemas, config models, clock, and message bus."""

from homeguard.core.config import (
    CameraConfig,
    CamerasConfig,
    CoordinatorConfig,
    Neighbor,
    NightHours,
    SystemConfig,
    TripLine,
    VlmConfig,
    Zone,
)
from homeguard.core.schemas import (
    BoundingBox,
    Envelope,
    Event,
    EventType,
    Evidence,
    Incident,
    IncidentState,
    Severity,
)

__all__ = [
    # schemas
    "Event",
    "EventType",
    "BoundingBox",
    "Evidence",
    "Incident",
    "IncidentState",
    "Severity",
    "Envelope",
    # config
    "CameraConfig",
    "CamerasConfig",
    "CoordinatorConfig",
    "Neighbor",
    "NightHours",
    "SystemConfig",
    "TripLine",
    "VlmConfig",
    "Zone",
]
