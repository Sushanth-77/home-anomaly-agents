"""homeguard.perception — person detection, tracking, and perception pipeline."""

from homeguard.perception.detector import Detection, PersonDetector
from homeguard.perception.pipeline import PerceptionPipeline
from homeguard.perception.tracker import IoUTracker, Track

__all__ = [
    "Detection",
    "PersonDetector",
    "IoUTracker",
    "Track",
    "PerceptionPipeline",
]
