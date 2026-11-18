"""homeguard.core — schemas, config models, loader, clock, and message bus."""

from homeguard.core.bus import AsyncMessageBus, Handler, MessageBus
from homeguard.core.clock import Clock, RealClock, SimulatedClock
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
from homeguard.core.loader import load_cameras_config, load_system_config
from homeguard.core.schemas import (
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    BoundingBox,
    Envelope,
    Event,
    EventType,
    Evidence,
    Incident,
    IncidentState,
    utc_now,
)

__all__ = [
    # message bus
    "MessageBus",
    "AsyncMessageBus",
    "Handler",
    # clock
    "Clock",
    "RealClock",
    "SimulatedClock",
    # schemas
    "Event",
    "EventType",
    "BoundingBox",
    "Evidence",
    "Incident",
    "IncidentState",
    "Envelope",
    "utc_now",
    # severity constants
    "SEVERITY_LOW",
    "SEVERITY_MEDIUM",
    "SEVERITY_HIGH",
    "SEVERITY_CRITICAL",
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
    # loader
    "load_cameras_config",
    "load_system_config",
]
