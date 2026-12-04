"""
PersonDetector — YOLO-based person detection for HomeGuard.

Design rationale:
- Wraps Ultralytics YOLO with lazy model loading so the agent can be
  constructed cheaply; the heavyweight model loads on the first detect() call.
- Filters to COCO class 0 (person) only. Other classes are discarded at the
  model level (not post-hoc) so inference is faster.
- Returns a list of Detection objects with bounding boxes normalised to [0,1]
  relative to frame dimensions. This matches the BoundingBox schema and means
  the downstream tracker/rule engine never touches pixel coordinates.
- CPU-only by default (consistent with AGENTS.md constraint). Pass device='cuda'
  if you later run on a machine with a GPU.
- verbose=False suppresses Ultralytics' per-frame stdout spam.
- Model path falls back to ultralytics' automatic download (models/yolov8n.pt).
  Set YOLO_MODEL_DIR env-var or pass model_path to control the cache location.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# COCO class id for 'person' — the only class we care about.
_PERSON_CLASS_ID = 0


@dataclass(frozen=True)
class Detection:
    """Single person detection from one frame.

    Attributes:
        bbox:       (x1, y1, x2, y2) in [0, 1] relative to frame size.
        confidence: Model confidence score in [0, 1].
    """

    bbox: tuple[float, float, float, float]
    confidence: float


class PersonDetector:
    """Wraps a YOLO model and returns normalised person detections.

    Args:
        model_path:      Path or name of the YOLO weights file.
                         Pass "yolov8n.pt" to auto-download the nano model.
        conf_threshold:  Minimum detection confidence (0–1). Default 0.4.
        device:          Torch device string. "cpu" for CPU-only inference.
    """

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        conf_threshold: float = 0.4,
        device: str = "cpu",
    ) -> None:
        self._model_path = str(model_path)
        self._conf = conf_threshold
        self._device = device
        self._model: object = None  # lazy: loaded on first detect()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a BGR frame, return normalised person detections.

        Args:
            frame: H×W×3 uint8 BGR numpy array (OpenCV default).

        Returns:
            List of Detection objects, one per detected person.
            Empty list if no persons found or model not yet loaded.
        """
        self._ensure_loaded()
        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return []

        # Import kept inside the method so the module can be imported
        # without ultralytics installed (useful for mocking in tests).
        import torch  # noqa: PLC0415

        with torch.no_grad():
            results = self._model(  # type: ignore[operator]
                frame,
                conf=self._conf,
                classes=[_PERSON_CLASS_ID],
                verbose=False,
                device=self._device,
            )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                conf = float(boxes.conf[i])
                detections.append(
                    Detection(
                        bbox=(
                            max(0.0, min(1.0, x1 / w)),
                            max(0.0, min(1.0, y1 / h)),
                            max(0.0, min(1.0, x2 / w)),
                            max(0.0, min(1.0, y2 / h)),
                        ),
                        confidence=conf,
                    )
                )

        logger.debug(
            "detector: %d person(s) found (frame %dx%d, conf≥%.2f)",
            len(detections),
            w,
            h,
            self._conf,
        )
        return detections

    def warmup(self) -> None:
        """Eagerly load the model (optional call at startup to avoid first-frame lag)."""
        self._ensure_loaded()
        logger.info("PersonDetector: model warmed up path=%r", self._model_path)

    @property
    def is_loaded(self) -> bool:
        """True if the YOLO model has been loaded into memory."""
        return self._model is not None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO  # noqa: PLC0415

        logger.info(
            "PersonDetector: loading model path=%r device=%r",
            self._model_path,
            self._device,
        )
        self._model = YOLO(self._model_path)
        logger.info("PersonDetector: model loaded successfully")
