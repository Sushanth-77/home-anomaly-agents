"""
CoordinatorAgent — receives events from all cameras, links them into Incidents.

Design rationale:
- The coordinator subscribes to "events/*" so it receives every event from
  every camera regardless of how many cameras are running. Adding a new
  camera to cameras.yaml automatically feeds the coordinator.
- Incident state machine (deterministic, auditable — no LLM on this path):
    OPEN       → receiving events within the link window
    ESCALATED  → severity crossed SEVERITY_HIGH threshold
    RESOLVED   → no new events for incident_timeout_seconds
    FALSE_ALARM → (set externally, e.g. by VLM verifier in task 9+)
- Cross-camera linking: if two cameras are neighbours (from the config graph)
  and events happen within link_window + transit_seconds, they are merged into
  one incident. If transit_seconds is unknown (None), use link_window only.
- Camera health: a periodic task checks whether each registered camera has
  sent any event in the last camera_timeout_seconds. It logs a warning
  if not. The camera agent itself publishes CAMERA_OFFLINE on clean exit;
  this health check catches crashes and cable disconnects.
- Incidents are published to "incidents" on every update so downstream
  consumers (dashboard, VLM verifier) stay current.
- asyncio.Lock guards the shared state (_open_incidents, _last_seen) so
  concurrent event deliveries from asyncio.gather don't race.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

from homeguard.agents.base import BaseAgent
from homeguard.core.bus import MessageBus
from homeguard.core.clock import Clock
from homeguard.core.config import CameraConfig, CoordinatorConfig
from homeguard.core.schemas import (
    SEVERITY_HIGH,
    Envelope,
    Event,
    EventType,
    Incident,
    IncidentState,
)

logger = logging.getLogger(__name__)


class CoordinatorAgent(BaseAgent):
    """Coordinator that links cross-camera events into Incidents.

    Args:
        config:         CoordinatorConfig (timeouts, severity weights).
        camera_configs: All CameraConfig objects — used to build the
                        adjacency graph and the known-camera set.
        bus:            Shared message bus.
        clock:          Injected clock.
    """

    def __init__(
        self,
        config: CoordinatorConfig,
        camera_configs: list[CameraConfig],
        bus: MessageBus,
        clock: Clock,
    ) -> None:
        super().__init__(agent_id="coordinator", bus=bus, clock=clock)
        self._config = config

        # Set of camera ids this coordinator knows about.
        self._known_cameras: set[str] = {c.id for c in camera_configs}

        # Adjacency graph: camera_id → {neighbour_id → transit_seconds | None}
        self._neighbours: dict[str, dict[str, int | None]] = {
            c.id: {n.id: n.transit_seconds for n in c.neighbors} for c in camera_configs
        }

        # Mutable state — always access under _lock
        self._last_seen: dict[str, datetime] = {}
        # camera_id → currently open Incident (None if resolved)
        self._open_incidents: dict[str, Incident] = {}
        self._last_event_at: dict[str, datetime] = {}  # incident.id → last event time
        self._dedupe_cache: dict[tuple[str, str, str | None], datetime] = {}
        self._all_incidents: list[Incident] = []
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        """Subscribe to all events, start the health monitor, then spin."""
        await self._bus.subscribe("events/*", self._on_envelope)
        health_task = asyncio.create_task(self._health_monitor_loop(), name="coordinator-health")
        incident_gc_task = asyncio.create_task(
            self._incident_gc_loop(), name="coordinator-incident-gc"
        )
        self._log.info("coordinator started watching %d camera(s)", len(self._known_cameras))
        try:
            while self._running:
                await asyncio.sleep(1.0)
        finally:
            health_task.cancel()
            incident_gc_task.cancel()
            await asyncio.gather(health_task, incident_gc_task, return_exceptions=True)
            await self._bus.unsubscribe("events/*", self._on_envelope)
            self._log.info("coordinator stopped")

    # ------------------------------------------------------------------
    # Event handler (called by the bus for every events/* message)
    # ------------------------------------------------------------------

    async def _on_envelope(self, envelope: Envelope) -> None:
        """Decode the envelope and dispatch to the appropriate handler."""
        try:
            decoded = envelope.decode()
        except ValueError:
            self._log.warning(
                "coordinator received unknown msg_type=%r — skipping",
                envelope.msg_type,
            )
            return

        if not isinstance(decoded, Event):
            return  # only handle Events here

        event: Event = decoded
        async with self._lock:
            self._update_last_seen(event)

            if event.event_type in (EventType.CAMERA_ONLINE, EventType.CAMERA_OFFLINE):
                if (
                    event.event_type == EventType.CAMERA_ONLINE
                    and event.camera_id not in self._known_cameras
                ):
                    self._known_cameras.add(event.camera_id)
                    self._neighbours.setdefault(event.camera_id, {})
                self._log.info(
                    "camera lifecycle event type=%r camera_id=%r",
                    event.event_type,
                    event.camera_id,
                )
                return  # lifecycle events don't create incidents

            if event.event_type == EventType.PERSON_DETECTED:
                return  # raw perception output; rules/normality emit anomalies

            await self._link_event(event)

    def _update_last_seen(self, event: Event) -> None:
        """Record the most recent event time for this camera."""
        self._last_seen[event.camera_id] = self._clock.now()

    # ------------------------------------------------------------------
    # Incident state machine
    # ------------------------------------------------------------------

    async def _link_event(self, event: Event) -> None:
        """Link an event into an existing open Incident or create a new one.

        Linking rules:
        1. Same camera: if there is an open incident started within
           link_window_seconds, add this event to it.
        2. Neighbour camera: if a neighbour has an open incident started
           within (link_window + transit_seconds), merge by adding this
           camera's events to that incident.
        3. Otherwise: create a new incident.
        """
        now = self._clock.now()
        link_window = timedelta(seconds=self._config.incident_link_window_seconds)

        # --- dedupe check ---
        dedupe_key = (event.camera_id, str(event.event_type), event.track_id)
        last_dup = self._dedupe_cache.get(dedupe_key)
        if (
            last_dup is not None
            and (now - last_dup).total_seconds() < self._config.dedupe_window_seconds
        ):
            existing = self._open_incidents.get(event.camera_id)
            if existing is not None:
                self._last_event_at[existing.id] = now
            self._log.debug(
                "deduped event camera=%r type=%r track=%r",
                event.camera_id,
                event.event_type,
                event.track_id,
            )
            return
        self._dedupe_cache[dedupe_key] = now

        # --- same-camera link ---
        incident = self._open_incidents.get(event.camera_id)
        if incident:
            last_at = self._last_event_at.get(incident.id, incident.started_at)
            if (now - last_at) <= link_window:
                self._add_event_to_incident(incident, event, now)
                self._log.debug(
                    "event linked to existing incident id=%s camera=%r type=%r",
                    incident.id[:8],
                    event.camera_id,
                    event.event_type,
                )
                await self._publish_incident(incident, now)
                return

        # --- cross-camera link: check neighbours (or fully-connected fallback) ---
        neighbours = self._neighbours.get(event.camera_id, {})
        if not neighbours and self._config.fully_connected_fallback:
            neighbours = {cid: None for cid in self._known_cameras if cid != event.camera_id}

        for nb_id, transit_secs in neighbours.items():
            nb_incident = self._open_incidents.get(nb_id)
            if nb_incident is None:
                continue
            effective_window = link_window + timedelta(seconds=transit_secs or 0)
            last_at = self._last_event_at.get(nb_incident.id, nb_incident.started_at)
            if (now - last_at) <= effective_window:
                self._add_event_to_incident(nb_incident, event, now)
                self._open_incidents[event.camera_id] = nb_incident
                self._log.info(
                    "cross-camera link: cam=%r → incident=%s (via neighbour cam=%r)",
                    event.camera_id,
                    nb_incident.id[:8],
                    nb_id,
                )
                await self._publish_incident(nb_incident, now)
                return

        # --- no existing incident matches — create new ---
        new_incident = Incident(
            event_ids=[event.id],
            camera_ids=[event.camera_id],
            state=IncidentState.OPEN,
            severity=self._score_severity(event),
            started_at=event.timestamp,
            summary=self._format_timeline_step(event),
        )
        self._last_event_at[new_incident.id] = now
        # Escalate immediately if first event already crosses the threshold.
        if new_incident.severity >= SEVERITY_HIGH:
            new_incident.state = IncidentState.ESCALATED
            self._log.warning(
                "incident created already ESCALATED id=%s severity=%.2f",
                new_incident.id[:8],
                new_incident.severity,
            )
        self._open_incidents[event.camera_id] = new_incident
        self._all_incidents.append(new_incident)
        self._log.info(
            "new incident id=%s camera=%r type=%r severity=%.2f",
            new_incident.id[:8],
            event.camera_id,
            event.event_type,
            new_incident.severity,
        )
        await self._publish_incident(new_incident, now)

    def _add_event_to_incident(self, incident: Incident, event: Event, now: datetime) -> None:
        """Mutate the incident to include the new event and update severity."""
        incident.event_ids.append(event.id)
        if event.camera_id not in incident.camera_ids:
            incident.camera_ids.append(event.camera_id)
        self._last_event_at[incident.id] = now

        step_str = self._format_timeline_step(event)
        incident.summary = f"{incident.summary} -> {step_str}" if incident.summary else step_str

        new_severity = self._score_severity(event)
        if new_severity > incident.severity:
            incident.severity = new_severity

        # Escalate once severity crosses the HIGH threshold.
        if incident.severity >= SEVERITY_HIGH and incident.state == IncidentState.OPEN:
            incident.state = IncidentState.ESCALATED
            self._log.warning(
                "incident ESCALATED id=%s severity=%.2f cameras=%s",
                incident.id[:8],
                incident.severity,
                incident.camera_ids,
            )

    @staticmethod
    def _format_timeline_step(event: Event) -> str:
        """Format a single event as a plain-language timeline entry."""
        ts = event.timestamp.strftime("%H:%M:%S")
        zone_part = f"@{event.zone}" if event.zone else ""
        return f"{ts} {event.camera_id}{zone_part} {event.event_type} ({event.score:.2f})"

    def _score_severity(self, event: Event) -> float:
        """Map event score → incident severity using per-type weights from config."""
        weight = self._config.severity_weights.get(str(event.event_type), 0.5)
        return min(1.0, event.score * weight)

    # ------------------------------------------------------------------
    # Incident GC — resolve stale open incidents
    # ------------------------------------------------------------------

    async def _incident_gc_loop(self) -> None:
        """Periodically resolve incidents that have received no new events.

        An incident is considered stale if its last event (started_at for
        new incidents, or we approximate by its start + current age) is
        older than incident_link_window_seconds. Because we don't store
        'last_event_at' yet, we use started_at as a conservative proxy —
        Task 7 (coordinator improvements) will make this more precise.
        """
        gc_interval = max(5, self._config.incident_link_window_seconds // 4)
        stale_threshold = timedelta(seconds=self._config.incident_link_window_seconds)

        while self._running:
            await asyncio.sleep(gc_interval)
            now = self._clock.now()
            async with self._lock:
                stale_cameras = [
                    cam_id
                    for cam_id, inc in self._open_incidents.items()
                    if inc.state in (IncidentState.OPEN, IncidentState.ESCALATED)
                    and (now - self._last_event_at.get(inc.id, inc.started_at)) > stale_threshold
                ]
                resolved_incidents: list[Incident] = []
                for cam_id in stale_cameras:
                    inc = self._open_incidents.pop(cam_id)
                    if inc.state != IncidentState.RESOLVED:
                        inc.state = IncidentState.RESOLVED
                        inc.ended_at = now
                        resolved_incidents.append(inc)
                        self._log.info(
                            "incident auto-resolved id=%s camera=%r age=%.0fs",
                            inc.id[:8],
                            cam_id,
                            (now - inc.started_at).total_seconds(),
                        )
                for inc in resolved_incidents:
                    await self._publish_incident(inc, now)

    # ------------------------------------------------------------------
    # Camera health monitor
    # ------------------------------------------------------------------

    async def _health_monitor_loop(self) -> None:
        """Warn when a known camera hasn't sent any event recently.

        The camera agent itself publishes CAMERA_OFFLINE on clean shutdown.
        This loop catches crashes and hardware disconnects.
        """
        check_interval = max(5, self._config.camera_timeout_seconds // 2)
        timeout = timedelta(seconds=self._config.camera_timeout_seconds)

        while self._running:
            await asyncio.sleep(check_interval)
            now = self._clock.now()
            for cam_id in self._known_cameras:
                last = self._last_seen.get(cam_id)
                if last is None:
                    # Camera never connected — no message yet
                    continue
                if (now - last) > timeout:
                    self._log.warning(
                        "camera health: no events from camera_id=%r in %ds — may be offline",
                        cam_id,
                        self._config.camera_timeout_seconds,
                    )

    # ------------------------------------------------------------------
    # Bus publishing
    # ------------------------------------------------------------------

    async def _publish_incident(self, incident: Incident, now: datetime) -> None:
        """Publish an Incident update to the 'incidents' topic."""
        envelope = Envelope.from_incident(incident, sender=self.agent_id, sent_at=now)
        await self._bus.publish("incidents", envelope)

    # ------------------------------------------------------------------
    # Runtime camera join / leave
    # ------------------------------------------------------------------

    async def register_camera(self, config: CameraConfig) -> None:
        """Add or update a camera in the coordinator's topology at runtime."""
        async with self._lock:
            self._known_cameras.add(config.id)
            self._neighbours[config.id] = {n.id: n.transit_seconds for n in config.neighbors}
            self._log.info("registered camera at runtime camera_id=%r", config.id)

    async def unregister_camera(self, camera_id: str) -> None:
        """Remove a camera from the coordinator's active set at runtime."""
        async with self._lock:
            self._known_cameras.discard(camera_id)
            self._neighbours.pop(camera_id, None)
            self._last_seen.pop(camera_id, None)
            self._log.info("unregistered camera at runtime camera_id=%r", camera_id)

    # ------------------------------------------------------------------
    # Read-only accessors (for tests and the demo script)
    # ------------------------------------------------------------------

    @property
    def all_incidents(self) -> list[Incident]:
        """Snapshot of all incidents (open + resolved) in arrival order."""
        return list(self._all_incidents)

    @property
    def open_incident_count(self) -> int:
        """Number of currently open/escalated incidents."""
        return sum(
            1
            for inc in self._open_incidents.values()
            if inc.state in (IncidentState.OPEN, IncidentState.ESCALATED)
        )

    def camera_last_seen(self, camera_id: str) -> datetime | None:
        """Return the last-seen timestamp for a camera, or None if never seen."""
        return self._last_seen.get(camera_id)

    @property
    def known_cameras(self) -> set[str]:
        """Set of camera ids this coordinator was configured with."""
        return set(self._known_cameras)
