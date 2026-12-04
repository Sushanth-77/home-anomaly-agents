"""
PerceptionPipeline — chains PersonDetector and IoUTracker.

Design rationale:
- Keeps detector and tracker decoupled: you can swap the detector (e.g.
  use a different YOLO variant or a MobileNet-based detector) without
  changing the tracker, and vice versa.
- process() is a synchronous, CPU-bound function. CameraAgent calls it
  from asyncio.to_thread() so the event loop is never blocked.
- reset() propagates to the tracker so track IDs restart cleanly on
  camera reconnects (called by PerceptionCameraAgent in its finally block).
"""

from __future__ import annotations

import logging

import numpy as np

from homeguard.perception.detector import Detection, PersonDetector
from homeguard.perception.tracker import IoUTracker, Track

logger = logging.getLogger(__name__)


class PerceptionPipeline:
    """Chains detection → tracking to produce stable person tracks per frame.

    Args:
        detector: PersonDetector instance (wraps a YOLO model).
        tracker:  IoUTracker instance (maintains cross-frame identities).
    """

    def __init__(self, detector: PersonDetector, tracker: IoUTracker) -> None:
        self._detector = detector
        self._tracker = tracker

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> list[Track]:
        """Detect and track persons in a single frame.

        Called from a thread executor (not the event loop). CPU-bound.

        Args:
            frame: H×W×3 uint8 BGR numpy array.

        Returns:
            Confirmed active tracks for this frame.
            Empty list if no persons detected or tracks not yet confirmed.
        """
        detections: list[Detection] = self._detector.detect(frame)
        tracks: list[Track] = self._tracker.update(detections)
        return tracks

    def reset(self) -> None:
        """Reset tracker state. Call on camera reconnect or scene reset."""
        self._tracker.reset()

    def warmup(self) -> None:
        """Pre-load the YOLO model. Call at agent startup to avoid first-frame lag."""
        self._detector.warmup()

    @property
    def is_ready(self) -> bool:
        """True if the detector model has been loaded."""
        return self._detector.is_loaded

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def default(
        cls,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.3,
        max_misses: int = 3,
        min_hits: int = 2,
    ) -> PerceptionPipeline:
        """Create a PerceptionPipeline with default components.

        Convenience constructor so callers don't need to wire up
        PersonDetector and IoUTracker separately.

        Args:
            model_path:     YOLO weights file. Defaults to yolov8n.pt.
            conf_threshold: Min detection confidence.
            iou_threshold:  Min IoU for tracker matching.
            max_misses:     Frames before a track is deleted.
            min_hits:       Frames before a track is confirmed.
        """
        return cls(
            detector=PersonDetector(model_path=model_path, conf_threshold=conf_threshold),
            tracker=IoUTracker(
                iou_threshold=iou_threshold,
                max_misses=max_misses,
                min_hits=min_hits,
            ),
        )
