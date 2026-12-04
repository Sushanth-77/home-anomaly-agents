"""
Deterministic behavior rule engine for HomeGuard.

Design rationale:
- Critical anomaly rules (loitering dwell time, trip-line crossing, wall-climb
  heuristic, night presence, non-door entry) are deterministic and auditable.
- All timestamps come from the caller / injected Clock (never time.time()).
- Per-(track_id, event_type) cooldowns prevent flooding the bus with duplicate
  events on every frame while a person remains in a zone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from homeguard.core.config import CameraConfig, Zone
from homeguard.core.schemas import EventType
from homeguard.perception.tracker import Track
from homeguard.rules.geometry import (
    Point2D,
    bbox_anchor,
    crossed_line_in_direction,
    point_in_polygon,
)


@dataclass(frozen=True)
class RuleConfig:
    """Thresholds and cooldowns for the per-camera behavior rule engine."""

    loiter_dwell_seconds: float = 15.0
    loiter_cooldown_seconds: float = 30.0
    night_cooldown_seconds: float = 30.0
    restricted_cooldown_seconds: float = 15.0
    wall_climb_y_threshold: float = 0.20
    wall_climb_upward_dy: float = -0.05
    local_utc_offset_minutes: int = 0


@dataclass(frozen=True)
class RuleHit:
    """A single rule-triggered anomaly ready to be published as an Event."""

    event_type: EventType
    score: float
    track_id: str
    bbox: tuple[float, float, float, float]
    zone: str | None = None


@dataclass
class _TrackState:
    """Per-track temporal state maintained across frames."""

    prev_anchor: Point2D
    zone_entered_at: dict[str, datetime] = field(default_factory=dict)
    last_fired: dict[tuple[EventType, str | None], datetime] = field(default_factory=dict)


class BehaviorRuleEngine:
    """Evaluates deterministic behavior rules on confirmed person tracks."""

    def __init__(self, camera_config: CameraConfig, rule_config: RuleConfig | None = None) -> None:
        self._cam = camera_config
        self._cfg = rule_config or RuleConfig()
        self._tracks: dict[str, _TrackState] = {}

    def reset(self) -> None:
        """Clear all per-track state (call on camera reconnect)."""
        self._tracks.clear()

    def evaluate(self, tracks: Sequence[Track], now: datetime) -> list[RuleHit]:
        """Evaluate all rules for the current frame's confirmed tracks."""
        active_ids = {t.track_id for t in tracks}
        for stale_id in [tid for tid in self._tracks if tid not in active_ids]:
            del self._tracks[stale_id]

        hits: list[RuleHit] = []
        local_now = now + timedelta(minutes=self._cfg.local_utc_offset_minutes)
        is_night = self._cam.night_hours.is_night(local_now.time())

        for track in tracks:
            anchor = bbox_anchor(track.bbox)
            state = self._tracks.get(track.track_id)
            if state is None:
                state = _TrackState(prev_anchor=anchor)
                self._tracks[track.track_id] = state

            if is_night and self._cooldown_ok(
                state, EventType.NIGHT_PRESENCE, None, now, self._cfg.night_cooldown_seconds
            ):
                hits.append(
                    RuleHit(
                        event_type=EventType.NIGHT_PRESENCE,
                        score=min(1.0, max(0.7, track.confidence)),
                        track_id=track.track_id,
                        bbox=track.bbox,
                    )
                )
                state.last_fired[(EventType.NIGHT_PRESENCE, None)] = now

            hits.extend(self._check_zones(track, state, anchor, now))
            hits.extend(self._check_lines(track, state, anchor))
            state.prev_anchor = anchor

        return hits

    # ------------------------------------------------------------------
    # Rule helpers
    # ------------------------------------------------------------------

    def _check_zones(
        self,
        track: Track,
        state: _TrackState,
        anchor: Point2D,
        now: datetime,
    ) -> list[RuleHit]:
        hits: list[RuleHit] = []
        active_zone_names: set[str] = set()

        for zone in self._cam.zones:
            if not point_in_polygon(anchor, zone.polygon):
                continue
            active_zone_names.add(zone.name)
            entered_at = state.zone_entered_at.setdefault(zone.name, now)

            if zone.type == "restricted":
                hit = self._evaluate_restricted_zone(track, state, zone, anchor, now)
                if hit is not None:
                    hits.append(hit)

            dwell_s = (now - entered_at).total_seconds()
            if dwell_s >= self._cfg.loiter_dwell_seconds and self._cooldown_ok(
                state,
                EventType.LOITERING,
                zone.name,
                now,
                self._cfg.loiter_cooldown_seconds,
            ):
                # Scale score smoothly from 0.6 at threshold up to 1.0 at 2x dwell
                extra = (dwell_s - self._cfg.loiter_dwell_seconds) / max(
                    1.0, self._cfg.loiter_dwell_seconds
                )
                score = round(min(1.0, 0.6 + 0.4 * extra), 3)
                hits.append(
                    RuleHit(
                        event_type=EventType.LOITERING,
                        score=score,
                        track_id=track.track_id,
                        bbox=track.bbox,
                        zone=zone.name,
                    )
                )
                state.last_fired[(EventType.LOITERING, zone.name)] = now

        for left_zone in [z for z in state.zone_entered_at if z not in active_zone_names]:
            del state.zone_entered_at[left_zone]

        return hits

    def _evaluate_restricted_zone(
        self,
        track: Track,
        state: _TrackState,
        zone: Zone,
        anchor: Point2D,
        now: datetime,
    ) -> RuleHit | None:
        dy = anchor[1] - state.prev_anchor[1]
        y_top = track.bbox[1]
        is_wall = (
            "wall" in zone.name.lower()
            or y_top <= self._cfg.wall_climb_y_threshold
            or dy <= self._cfg.wall_climb_upward_dy
        )
        event_type = EventType.WALL_CLIMB if is_wall else EventType.ENTRY_WRONG_ROUTE
        if not self._cooldown_ok(
            state, event_type, zone.name, now, self._cfg.restricted_cooldown_seconds
        ):
            return None

        state.last_fired[(event_type, zone.name)] = now
        return RuleHit(
            event_type=event_type,
            score=0.9 if is_wall else 0.85,
            track_id=track.track_id,
            bbox=track.bbox,
            zone=zone.name,
        )

    def _check_lines(
        self,
        track: Track,
        state: _TrackState,
        anchor: Point2D,
    ) -> list[RuleHit]:
        if anchor == state.prev_anchor:
            return []

        hits: list[RuleHit] = []
        for line in self._cam.lines:
            if crossed_line_in_direction(state.prev_anchor, anchor, line.points, line.direction):
                is_wall = "wall" in line.name.lower()
                event_type = EventType.WALL_CLIMB if is_wall else EventType.ENTRY_WRONG_ROUTE
                hits.append(
                    RuleHit(
                        event_type=event_type,
                        score=0.95 if is_wall else 0.85,
                        track_id=track.track_id,
                        bbox=track.bbox,
                        zone=line.name,
                    )
                )
        return hits

    @staticmethod
    def _cooldown_ok(
        state: _TrackState,
        event_type: EventType,
        zone: str | None,
        now: datetime,
        cooldown_seconds: float,
    ) -> bool:
        last = state.last_fired.get((event_type, zone))
        if last is None:
            return True
        return (now - last).total_seconds() >= cooldown_seconds
