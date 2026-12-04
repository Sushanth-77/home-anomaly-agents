"""
Evaluation metrics for HomeGuard.

Design rationale:
- Pure Python / standard math so we don't add heavy dependencies (no sklearn).
- Covers all metrics in the evaluation plan:
  1. Frame-level ROC-AUC (for normality scorer on public/custom datasets).
  2. Event-level detection rate (recall) and detection delay (seconds).
  3. False alarms per camera per day (FA/cam/day) for soak tests.
  4. Incident-level correctness (multi-camera incident recall).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from homeguard.core.schemas import Event, EventType, Incident

_NON_ANOMALY_EVENTS = {
    EventType.CAMERA_ONLINE,
    EventType.CAMERA_OFFLINE,
    EventType.PERSON_DETECTED,
}


@dataclass(frozen=True)
class GroundTruthInterval:
    """Annotated ground-truth anomaly interval."""

    start: datetime
    end: datetime
    camera_id: str | None = None  # None = multi-camera incident
    label: str = "anomaly"


@dataclass(frozen=True)
class EventEvalResult:
    """Event-level and soak-test metrics."""

    detection_rate: float
    mean_delay_seconds: float | None
    max_delay_seconds: float | None
    true_positives: int
    false_positives: int
    false_alarms_per_camera_per_day: float


def compute_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute exact ROC-AUC via trapezoidal rule over sorted scores.

    Args:
        y_true:  Binary labels (0 = normal, 1 = anomaly).
        y_score: Continuous anomaly scores (higher = more anomalous).
    """
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if not y_true:
        raise ValueError("y_true must not be empty")

    pos_total = sum(1 for y in y_true if y == 1)
    neg_total = sum(1 for y in y_true if y == 0)
    if pos_total == 0 or neg_total == 0:
        raise ValueError("ROC-AUC requires at least one positive and one negative sample")

    paired = sorted(zip(y_score, y_true, strict=True), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auc = 0.0

    idx = 0
    n = len(paired)
    while idx < n:
        score = paired[idx][0]
        while idx < n and paired[idx][0] == score:
            if paired[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        tpr = tp / pos_total
        fpr = fp / neg_total
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        prev_tpr = tpr
        prev_fpr = fpr

    return round(auc, 6)


def false_alarms_per_camera_per_day(
    false_alarm_count: int,
    num_cameras: int,
    duration_seconds: float,
) -> float:
    """Compute false alarms per camera per day (FA/cam/day)."""
    if num_cameras <= 0 or duration_seconds <= 0.0:
        raise ValueError("num_cameras and duration_seconds must be positive")
    camera_days = num_cameras * (duration_seconds / 86400.0)
    return false_alarm_count / camera_days


def evaluate_events(
    predicted_events: Sequence[Event],
    ground_truth: Sequence[GroundTruthInterval],
    num_cameras: int,
    duration_seconds: float,
    tolerance_seconds: float = 5.0,
) -> EventEvalResult:
    """Compare predicted anomaly events against ground-truth intervals."""
    alerts = [e for e in predicted_events if e.event_type not in _NON_ANOMALY_EVENTS]
    tol = timedelta(seconds=tolerance_seconds)

    delays: list[float] = []
    matched_alert_ids: set[str] = set()

    for gt in ground_truth:
        matching = [
            e
            for e in alerts
            if (gt.camera_id is None or e.camera_id == gt.camera_id)
            and (gt.start - tol) <= e.timestamp <= (gt.end + tol)
        ]
        if matching:
            earliest = min(matching, key=lambda e: e.timestamp)
            delays.append(max(0.0, (earliest.timestamp - gt.start).total_seconds()))
            for m in matching:
                matched_alert_ids.add(m.id)

    tp = len(delays)
    fp = sum(1 for e in alerts if e.id not in matched_alert_ids)
    det_rate = (tp / len(ground_truth)) if ground_truth else 1.0
    fa_rate = false_alarms_per_camera_per_day(
        fp, num_cameras=num_cameras, duration_seconds=duration_seconds
    )

    return EventEvalResult(
        detection_rate=round(det_rate, 4),
        mean_delay_seconds=round(sum(delays) / len(delays), 4) if delays else None,
        max_delay_seconds=round(max(delays), 4) if delays else None,
        true_positives=tp,
        false_positives=fp,
        false_alarms_per_camera_per_day=round(fa_rate, 4),
    )


def evaluate_incidents(
    predicted_incidents: Sequence[Incident],
    ground_truth_incidents: Sequence[GroundTruthInterval],
    tolerance_seconds: float = 10.0,
) -> float:
    """Return incident-level recall: fraction of ground-truth incidents matched."""
    if not ground_truth_incidents:
        return 1.0

    tol = timedelta(seconds=tolerance_seconds)
    matched = 0
    for gt in ground_truth_incidents:
        hit = any(
            (gt.start - tol) <= inc.started_at <= (gt.end + tol)
            and (gt.camera_id is None or gt.camera_id in inc.camera_ids)
            for inc in predicted_incidents
        )
        if hit:
            matched += 1
    return round(matched / len(ground_truth_incidents), 4)
