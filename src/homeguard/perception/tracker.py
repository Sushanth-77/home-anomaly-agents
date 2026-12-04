"""
IoU-based multi-object tracker for HomeGuard.

Design rationale:
- Uses greedy Intersection-over-Union matching (no scipy dependency).
  For 1–10 persons in a home camera feed, O(D×T) greedy matching is
  just as effective as the Hungarian algorithm and far simpler to explain
  in a viva.
- Track IDs are short hex strings (first 8 chars of UUID4) so they appear
  clearly in logs and events without being overwhelming.
- min_hits gate: a track is only "confirmed" (returned to callers) after
  it has been matched for at least min_hits consecutive frames. This
  prevents single false-positive detections from generating noisy events.
- max_misses: a track that fails to match any detection for max_misses
  consecutive frames is deleted. Setting this to 3 (at 5 FPS ≈ 0.6 s)
  handles momentary occlusion without keeping stale tracks alive.
- IoU is computed on normalised [0,1] bounding boxes so it is
  resolution-independent and directly usable by the zone-check logic.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from homeguard.perception.detector import Detection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# BBox IoU helper
# ---------------------------------------------------------------------------


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two normalised bboxes.

    Both boxes are (x1, y1, x2, y2) in [0, 1].
    Returns 0.0 if the boxes do not overlap.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------


@dataclass
class Track:
    """A tracked person across multiple frames.

    Attributes:
        track_id:    Short unique identifier (8-char hex). Stable for the
                     lifetime of the track.
        bbox:        Current (x1, y1, x2, y2) in [0, 1]. Updated each frame.
        confidence:  Detection confidence of the most recent match.
        hits:        Total consecutive matched frames. Increments on match.
        misses:      Consecutive frames with no matching detection.
        is_confirmed: True once hits ≥ min_hits. Confirmed tracks are
                      returned to callers; tentative tracks are withheld.
    """

    track_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    confidence: float = 0.0
    hits: int = 1
    misses: int = 0
    is_confirmed: bool = False


# ---------------------------------------------------------------------------
# IoUTracker
# ---------------------------------------------------------------------------


class IoUTracker:
    """Greedy IoU-based multi-object tracker.

    Args:
        iou_threshold: Minimum IoU to consider a detection ↔ track match.
        max_misses:    Delete a track after this many consecutive missed frames.
        min_hits:      Confirm a track after this many consecutive detections.
                       Prevents noise from one-frame false positives.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_misses: int = 3,
        min_hits: int = 2,
    ) -> None:
        self._iou_threshold = iou_threshold
        self._max_misses = max_misses
        self._min_hits = min_hits
        self._tracks: list[Track] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, detections: list[Detection]) -> list[Track]:
        """Update tracker state with new detections.

        Args:
            detections: Person detections from the current frame.

        Returns:
            List of *confirmed* active tracks (hits ≥ min_hits, misses == 0).
            Tentative and missed tracks are withheld.
        """
        if not self._tracks:
            # No existing tracks — create one for each detection.
            for det in detections:
                self._tracks.append(Track(bbox=det.bbox, confidence=det.confidence))
            # None confirmed yet (need min_hits frames)
            self._maybe_confirm_tracks()
            return self._active_confirmed_tracks()

        # --- Greedy IoU matching -----------------------------------------
        matched_track_idxs: set[int] = set()
        matched_det_idxs: set[int] = set()

        # Build all (iou, track_idx, det_idx) pairs and sort desc by IoU.
        pairs: list[tuple[float, int, int]] = [
            (_iou(self._tracks[ti].bbox, det.bbox), ti, di)
            for ti, _ in enumerate(self._tracks)
            for di, det in enumerate(detections)
        ]
        pairs.sort(key=lambda x: x[0], reverse=True)

        for iou_val, ti, di in pairs:
            if iou_val < self._iou_threshold:
                break  # pairs are sorted; all remaining pairs are below threshold
            if ti in matched_track_idxs or di in matched_det_idxs:
                continue
            # Match: update track with this detection.
            track = self._tracks[ti]
            track.bbox = detections[di].bbox
            track.confidence = detections[di].confidence
            track.hits += 1
            track.misses = 0
            matched_track_idxs.add(ti)
            matched_det_idxs.add(di)

        # --- Unmatched tracks: increment miss counter -------------------
        for ti, track in enumerate(self._tracks):
            if ti not in matched_track_idxs:
                track.misses += 1

        # --- Unmatched detections: start new tentative tracks ----------
        for di, det in enumerate(detections):
            if di not in matched_det_idxs:
                self._tracks.append(Track(bbox=det.bbox, confidence=det.confidence))

        # --- Prune dead tracks -----------------------------------------
        before = len(self._tracks)
        self._tracks = [t for t in self._tracks if t.misses <= self._max_misses]
        pruned = before - len(self._tracks)
        if pruned:
            logger.debug("tracker: pruned %d dead track(s)", pruned)

        self._maybe_confirm_tracks()

        result = self._active_confirmed_tracks()
        logger.debug(
            "tracker: %d detection(s) → %d confirmed track(s) (%d total)",
            len(detections),
            len(result),
            len(self._tracks),
        )
        return result

    def reset(self) -> None:
        """Clear all tracks (call when camera reconnects or scene changes)."""
        self._tracks.clear()
        logger.debug("tracker: reset")

    @property
    def track_count(self) -> int:
        """Total number of tracks (tentative + confirmed + missed)."""
        return len(self._tracks)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _maybe_confirm_tracks(self) -> None:
        """Mark tracks that have reached min_hits as confirmed."""
        for track in self._tracks:
            if not track.is_confirmed and track.hits >= self._min_hits:
                track.is_confirmed = True
                logger.info("tracker: track %s confirmed (hits=%d)", track.track_id, track.hits)

    def _active_confirmed_tracks(self) -> list[Track]:
        """Return confirmed tracks with no current misses."""
        return [t for t in self._tracks if t.is_confirmed and t.misses == 0]
