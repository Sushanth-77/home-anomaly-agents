"""homeguard.eval — evaluation metrics and deterministic replay harness."""

from homeguard.eval.metrics import (
    EventEvalResult,
    GroundTruthInterval,
    compute_roc_auc,
    evaluate_events,
    evaluate_incidents,
    false_alarms_per_camera_per_day,
)
from homeguard.eval.replay import ReplayHarness, ReplayReport

__all__ = [
    "EventEvalResult",
    "GroundTruthInterval",
    "compute_roc_auc",
    "evaluate_events",
    "evaluate_incidents",
    "false_alarms_per_camera_per_day",
    "ReplayHarness",
    "ReplayReport",
]
