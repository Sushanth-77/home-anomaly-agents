"""
Scripted multi-camera event simulator for HomeGuard.

Design rationale:
- Works with any 1..N cameras from cameras.yaml — camera IDs and counts are
  never hardcoded.
- Uses the injected Clock (advancing SimulatedClock deterministically without
  sleeping, or sleeping in realtime mode) and publishes standard Envelopes onto
  the MessageBus so CoordinatorAgent cannot tell simulated events apart from
  real CameraAgent events.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from homeguard.core.bus import MessageBus
from homeguard.core.clock import Clock, SimulatedClock
from homeguard.core.config import CameraConfig
from homeguard.core.schemas import BoundingBox, Envelope, Event, EventType


@dataclass(frozen=True)
class ScenarioStep:
    """A single scripted event at a relative offset from scenario start."""

    offset_seconds: float
    camera_id: str
    event_type: EventType
    score: float
    zone: str | None = None
    track_id: str | None = None
    bbox: BoundingBox | None = None


@dataclass(frozen=True)
class Scenario:
    """An ordered sequence of scripted multi-camera events."""

    name: str
    description: str
    steps: tuple[ScenarioStep, ...]

    def ordered_steps(self) -> list[ScenarioStep]:
        """Return steps sorted chronologically by offset_seconds."""
        return sorted(self.steps, key=lambda s: s.offset_seconds)


def _select_route(camera_configs: Sequence[CameraConfig], max_hops: int = 3) -> list[CameraConfig]:
    """Pick a connected path of up to max_hops cameras from the config graph."""
    if not camera_configs:
        raise ValueError("camera_configs must not be empty")

    by_id = {c.id: c for c in camera_configs}
    route: list[CameraConfig] = [camera_configs[0]]
    visited = {camera_configs[0].id}

    while len(route) < max_hops and len(route) < len(camera_configs):
        current = route[-1]
        next_cam: CameraConfig | None = None
        for nb in current.neighbors:
            if nb.id in by_id and nb.id not in visited:
                next_cam = by_id[nb.id]
                break
        if next_cam is None:
            for candidate in camera_configs:
                if candidate.id not in visited:
                    next_cam = candidate
                    break
        if next_cam is None:
            break
        route.append(next_cam)
        visited.add(next_cam.id)

    return route


def build_burglary_scenario(camera_configs: Sequence[CameraConfig]) -> Scenario:
    """Build a multi-stage burglary scenario adapted to the configured cameras.

    Stages:
      1. Night presence + loitering at the entry/first camera.
      2. Wall climb at the next connected camera (or same camera if N=1).
      3. Wrong-route entry at the final camera in the route.
    """
    route = _select_route(camera_configs, max_hops=3)
    c0 = route[0]
    c1 = route[1] if len(route) > 1 else c0
    c2 = route[2] if len(route) > 2 else c1

    steps = (
        ScenarioStep(
            offset_seconds=0.0,
            camera_id=c0.id,
            event_type=EventType.NIGHT_PRESENCE,
            score=0.80,
            track_id="intruder_1",
        ),
        ScenarioStep(
            offset_seconds=8.0,
            camera_id=c0.id,
            event_type=EventType.LOITERING,
            score=0.75,
            zone=c0.zones[0].name if c0.zones else None,
            track_id="intruder_1",
        ),
        ScenarioStep(
            offset_seconds=15.0,
            camera_id=c1.id,
            event_type=EventType.WALL_CLIMB,
            score=0.95,
            zone=c1.zones[0].name if c1.zones else None,
            track_id="intruder_1",
        ),
        ScenarioStep(
            offset_seconds=22.0,
            camera_id=c2.id,
            event_type=EventType.ENTRY_WRONG_ROUTE,
            score=0.92,
            zone=c2.zones[0].name if c2.zones else None,
            track_id="intruder_1",
        ),
    )
    return Scenario(
        name="staged_burglary",
        description="Night presence and loitering escalating to wall climb and wrong-route entry.",
        steps=steps,
    )


def build_benign_traffic_scenario(camera_configs: Sequence[CameraConfig]) -> Scenario:
    """Build an uneventful daytime scenario with raw PERSON_DETECTED events only."""
    if not camera_configs:
        raise ValueError("camera_configs must not be empty")

    steps = tuple(
        ScenarioStep(
            offset_seconds=float(idx * 5),
            camera_id=cam.id,
            event_type=EventType.PERSON_DETECTED,
            score=0.88,
            track_id=f"resident_{idx}",
        )
        for idx, cam in enumerate(camera_configs)
    )
    return Scenario(
        name="benign_traffic",
        description="Normal person detections across cameras; should not trigger incidents.",
        steps=steps,
    )


class EventSimulator:
    """Replays a Scenario onto a MessageBus using an injected Clock."""

    def __init__(self, sender: str = "simulator") -> None:
        self._sender = sender

    async def run(
        self,
        scenario: Scenario,
        bus: MessageBus,
        clock: Clock,
        realtime: bool = False,
    ) -> list[Event]:
        """Execute all steps in scenario and return the published Events."""
        published: list[Event] = []
        last_offset = 0.0

        for step in scenario.ordered_steps():
            delta = max(0.0, step.offset_seconds - last_offset)
            if delta > 0.0:
                if realtime:
                    await asyncio.sleep(delta)
                elif isinstance(clock, SimulatedClock):
                    clock.advance(seconds=delta)
            last_offset = step.offset_seconds

            now = clock.now()
            event = Event(
                camera_id=step.camera_id,
                track_id=step.track_id,
                event_type=step.event_type,
                score=step.score,
                timestamp=now,
                zone=step.zone,
                bbox=step.bbox,
                metadata={"scenario": scenario.name},
            )
            envelope = Envelope.from_event(event, sender=self._sender, sent_at=now)
            await bus.publish(f"events/{step.camera_id}", envelope)
            published.append(event)

        return published
