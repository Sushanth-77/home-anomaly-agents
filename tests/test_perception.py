"""
Tests for the perception pipeline: Detection, IoUTracker, PerceptionPipeline,
and PerceptionCameraAgent.

Strategy:
- Detector tests: mock ultralytics.YOLO entirely — no model download needed.
- Tracker tests: fully in-process, no mocking. The IoU math is deterministic.
- Pipeline tests: mock the detector, test the tracker integration.
- PerceptionCameraAgent tests: mock the pipeline, verify events on the bus.

No real video files or YOLO weights are required.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from homeguard.agents.perception_camera import PerceptionCameraAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig
from homeguard.core.schemas import Envelope
from homeguard.perception.detector import Detection, PersonDetector
from homeguard.perception.pipeline import PerceptionPipeline
from homeguard.perception.tracker import IoUTracker, Track, _iou

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

START = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
H, W = 480, 640
BLACK = np.zeros((H, W, 3), dtype=np.uint8)


def _cam_config(cam_id: str = "cam_01") -> CameraConfig:
    return CameraConfig.model_validate({"id": cam_id, "source": "test.mp4"})


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf)


# ---------------------------------------------------------------------------
# IoU helper
# ---------------------------------------------------------------------------


class TestIoU:
    def test_no_overlap(self) -> None:
        assert _iou((0.0, 0.0, 0.1, 0.1), (0.9, 0.9, 1.0, 1.0)) == 0.0

    def test_perfect_overlap(self) -> None:
        box = (0.1, 0.1, 0.5, 0.5)
        assert _iou(box, box) == pytest.approx(1.0)

    def test_half_overlap(self) -> None:
        # a: [0, 0, 1, 1], b: [0.5, 0, 1.5, 1] → intersection 0.5, union 1.5
        iou = _iou((0.0, 0.0, 1.0, 1.0), (0.5, 0.0, 1.5, 1.0))
        assert iou == pytest.approx(0.5 / 1.5, abs=1e-6)

    def test_touching_edges_no_overlap(self) -> None:
        # Touching edges → no area of intersection
        assert _iou((0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5)) == 0.0

    def test_symmetry(self) -> None:
        a = (0.1, 0.1, 0.4, 0.4)
        b = (0.3, 0.3, 0.6, 0.6)
        assert _iou(a, b) == pytest.approx(_iou(b, a))


# ---------------------------------------------------------------------------
# IoUTracker
# ---------------------------------------------------------------------------


class TestIoUTracker:
    def test_empty_detections_returns_empty(self) -> None:
        tracker = IoUTracker()
        result = tracker.update([])
        assert result == []

    def test_new_track_needs_min_hits_before_confirmed(self) -> None:
        tracker = IoUTracker(min_hits=2)
        d = _det(0.1, 0.1, 0.4, 0.4)
        result = tracker.update([d])
        assert result == []  # first frame: tentative only

    def test_track_confirmed_after_min_hits(self) -> None:
        tracker = IoUTracker(min_hits=2, iou_threshold=0.3)
        d = _det(0.1, 0.1, 0.4, 0.4)
        tracker.update([d])  # frame 1 — tentative
        result = tracker.update([d])  # frame 2 — confirmed
        assert len(result) == 1
        assert result[0].is_confirmed

    def test_track_id_stable_across_frames(self) -> None:
        tracker = IoUTracker(min_hits=2, iou_threshold=0.3)
        d = _det(0.1, 0.1, 0.4, 0.4)
        tracker.update([d])
        tracks = tracker.update([d])
        tid1 = tracks[0].track_id
        tracks2 = tracker.update([d])
        assert tracks2[0].track_id == tid1  # stable across frames

    def test_unmatched_track_pruned_after_max_misses(self) -> None:
        tracker = IoUTracker(min_hits=1, max_misses=2, iou_threshold=0.3)
        d = _det(0.1, 0.1, 0.4, 0.4)
        # Confirm the track in one hit
        tracker.update([d])
        # Three empty frames → track should be pruned
        tracker.update([])
        tracker.update([])
        tracker.update([])
        assert tracker.track_count == 0

    def test_two_persons_tracked_independently(self) -> None:
        tracker = IoUTracker(min_hits=2, iou_threshold=0.3)
        d1 = _det(0.0, 0.0, 0.2, 0.4)  # left person
        d2 = _det(0.6, 0.0, 0.9, 0.4)  # right person
        tracker.update([d1, d2])
        result = tracker.update([d1, d2])
        assert len(result) == 2
        ids = {t.track_id for t in result}
        assert len(ids) == 2  # distinct track IDs

    def test_new_detection_creates_new_track(self) -> None:
        tracker = IoUTracker(min_hits=2, iou_threshold=0.3)
        d = _det(0.1, 0.1, 0.4, 0.4)
        tracker.update([d])
        tracker.update([d])  # confirmed

        # New person in a completely different location
        d_new = _det(0.7, 0.7, 0.9, 0.9)
        result = tracker.update([d, d_new])
        assert len(result) == 1  # d_new still tentative

    def test_reset_clears_all_tracks(self) -> None:
        tracker = IoUTracker(min_hits=1)
        tracker.update([_det(0.1, 0.1, 0.4, 0.4)])
        tracker.reset()
        assert tracker.track_count == 0

    def test_bbox_updated_on_match(self) -> None:
        tracker = IoUTracker(min_hits=2, iou_threshold=0.3)
        d1 = _det(0.1, 0.1, 0.4, 0.4)
        tracker.update([d1])
        # Slightly shifted detection — should still match
        d2 = _det(0.12, 0.12, 0.42, 0.42)
        result = tracker.update([d2])
        assert len(result) == 1
        assert result[0].bbox == pytest.approx(d2.bbox)


# ---------------------------------------------------------------------------
# PersonDetector (mocked YOLO)
# ---------------------------------------------------------------------------


def _make_yolo_result(boxes_xyxy: list[tuple]) -> list[MagicMock]:
    """Build a fake ultralytics result list."""
    result = MagicMock()
    if not boxes_xyxy:
        result.boxes = None
        return [result]
    mock_boxes = MagicMock()
    mock_boxes.__len__ = MagicMock(return_value=len(boxes_xyxy))
    # boxes.xyxy[i].tolist() returns [x1, y1, x2, y2]
    mock_boxes.xyxy = [MagicMock(tolist=MagicMock(return_value=list(b[:4]))) for b in boxes_xyxy]
    mock_boxes.conf = [MagicMock(__float__=MagicMock(return_value=b[4])) for b in boxes_xyxy]
    result.boxes = mock_boxes
    return [result]


class TestPersonDetector:
    def _make_detector(self) -> tuple[PersonDetector, MagicMock]:
        detector = PersonDetector(conf_threshold=0.4)
        mock_model = MagicMock()
        mock_model.return_value = _make_yolo_result(
            [(64, 48, 320, 432, 0.85)]  # one person: x1,y1,x2,y2 in pixels, conf
        )
        detector._model = mock_model  # noqa: SLF001
        return detector, mock_model

    def test_detect_returns_one_detection(self) -> None:
        detector, _ = self._make_detector()
        detections = detector.detect(BLACK)
        assert len(detections) == 1

    def test_bbox_is_normalised(self) -> None:
        detector, _ = self._make_detector()
        detections = detector.detect(BLACK)
        x1, y1, x2, y2 = detections[0].bbox
        # 64/640=0.1, 48/480=0.1, 320/640=0.5, 432/480=0.9
        assert x1 == pytest.approx(64 / W)
        assert y1 == pytest.approx(48 / H)
        assert x2 == pytest.approx(320 / W)
        assert y2 == pytest.approx(432 / H)

    def test_confidence_passed_through(self) -> None:
        detector, mock_model = self._make_detector()
        # Reset model to return specific confidence
        mock_model.return_value = _make_yolo_result([(0, 0, 100, 100, 0.72)])
        detections = detector.detect(BLACK)
        assert detections[0].confidence == pytest.approx(0.72)

    def test_no_detections_returns_empty(self) -> None:
        detector = PersonDetector()
        mock_model = MagicMock()
        mock_model.return_value = _make_yolo_result([])
        detector._model = mock_model  # noqa: SLF001
        assert detector.detect(BLACK) == []

    def test_empty_frame_returns_empty(self) -> None:
        detector, _ = self._make_detector()
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        assert detector.detect(empty) == []

    def test_is_loaded_false_before_detect(self) -> None:
        detector = PersonDetector()
        assert not detector.is_loaded

    def test_is_loaded_true_after_model_set(self) -> None:
        detector, _ = self._make_detector()
        assert detector.is_loaded

    def test_lazy_load_calls_yolo_constructor(self) -> None:
        detector = PersonDetector(model_path="yolov8n.pt")
        fake_yolo_cls = MagicMock(return_value=_make_yolo_result([]))
        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=fake_yolo_cls)}):
            assert not detector.is_loaded
            detector.warmup()
            assert detector.is_loaded
            fake_yolo_cls.assert_called_once_with("yolov8n.pt")


# ---------------------------------------------------------------------------
# PerceptionPipeline
# ---------------------------------------------------------------------------


class TestPerceptionPipeline:
    def _make_pipeline(self, detections: list[Detection]) -> PerceptionPipeline:
        detector = MagicMock(spec=PersonDetector)
        detector.detect.return_value = detections
        detector.is_loaded = True
        tracker = IoUTracker(min_hits=1, iou_threshold=0.3)
        return PerceptionPipeline(detector=detector, tracker=tracker)

    def test_process_returns_confirmed_tracks(self) -> None:
        d = _det(0.1, 0.1, 0.4, 0.4)
        pipeline = self._make_pipeline([d])
        result = pipeline.process(BLACK)
        # min_hits=1 → confirmed after first frame
        assert len(result) == 1

    def test_process_no_detections_returns_empty(self) -> None:
        pipeline = self._make_pipeline([])
        result = pipeline.process(BLACK)
        assert result == []

    def test_reset_propagates_to_tracker(self) -> None:
        d = _det(0.1, 0.1, 0.4, 0.4)
        detector = MagicMock(spec=PersonDetector)
        detector.detect.return_value = [d]
        detector.is_loaded = True
        pipeline = PerceptionPipeline(
            detector=detector,
            tracker=IoUTracker(min_hits=2, iou_threshold=0.3),
        )
        pipeline.process(BLACK)
        assert len(pipeline.process(BLACK)) == 1  # confirmed on frame 2
        pipeline.reset()
        # After reset, tracker has no tracks — first frame is tentative again
        result = pipeline.process(BLACK)
        assert len(result) == 0

    def test_is_ready_reflects_detector_state(self) -> None:
        pipeline = self._make_pipeline([])
        assert pipeline.is_ready

    def test_default_factory(self) -> None:
        pipeline = PerceptionPipeline.default(conf_threshold=0.5)
        assert isinstance(pipeline._detector, PersonDetector)  # noqa: SLF001
        assert isinstance(pipeline._tracker, IoUTracker)  # noqa: SLF001


# ---------------------------------------------------------------------------
# PerceptionCameraAgent
# ---------------------------------------------------------------------------


class TestPerceptionCameraAgent:
    def _make_pipeline(self, tracks: list[Track]) -> MagicMock:
        pipeline = MagicMock(spec=PerceptionPipeline)
        pipeline.process.return_value = tracks
        pipeline.warmup.return_value = None
        pipeline.is_ready = True
        return pipeline

    def _cam(self) -> CameraConfig:
        return _cam_config("cam_01")

    async def test_person_detected_event_published(self) -> None:
        """PerceptionCameraAgent publishes PERSON_DETECTED when pipeline returns a track."""
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        track = Track(track_id="abc12345", bbox=(0.1, 0.1, 0.4, 0.4), confidence=0.88)
        track.is_confirmed = True
        pipeline = self._make_pipeline([track])

        # We need to call _on_frame directly (bypassing video source).
        agent = PerceptionCameraAgent(
            config=self._cam(), bus=bus, clock=clock, pipeline=pipeline, target_fps=5
        )
        from homeguard.video.source import Frame

        frame = Frame(
            image=BLACK,
            frame_index=0,
            camera_id="cam_01",
            timestamp=clock.now(),
            source="test.mp4",
        )
        await agent._on_frame(frame)  # noqa: SLF001

        person_events = [e for e in received if e.payload.get("event_type") == "person_detected"]
        assert len(person_events) == 1
        assert person_events[0].payload["track_id"] == "abc12345"
        assert person_events[0].payload["score"] == pytest.approx(0.88)

    async def test_no_persons_no_events(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        pipeline = self._make_pipeline([])  # no tracks
        agent = PerceptionCameraAgent(config=self._cam(), bus=bus, clock=clock, pipeline=pipeline)
        from homeguard.video.source import Frame

        frame = Frame(
            image=BLACK,
            frame_index=0,
            camera_id="cam_01",
            timestamp=clock.now(),
            source="test.mp4",
        )
        await agent._on_frame(frame)  # noqa: SLF001
        assert received == []

    async def test_multiple_tracks_multiple_events(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        tracks = []
        for i in range(3):
            bbox = (i * 0.2, 0.0, i * 0.2 + 0.15, 0.4)
            t = Track(track_id=f"track{i}", bbox=bbox, confidence=0.7)
            t.is_confirmed = True
            tracks.append(t)
        pipeline = self._make_pipeline(tracks)

        agent = PerceptionCameraAgent(config=self._cam(), bus=bus, clock=clock, pipeline=pipeline)
        from homeguard.video.source import Frame

        frame = Frame(
            image=BLACK,
            frame_index=0,
            camera_id="cam_01",
            timestamp=clock.now(),
            source="test.mp4",
        )
        await agent._on_frame(frame)  # noqa: SLF001
        person_events = [e for e in received if e.payload.get("event_type") == "person_detected"]
        assert len(person_events) == 3

    async def test_bbox_carried_in_event(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=START)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        track = Track(track_id="t1", bbox=(0.1, 0.2, 0.5, 0.8), confidence=0.9)
        track.is_confirmed = True
        pipeline = self._make_pipeline([track])

        agent = PerceptionCameraAgent(config=self._cam(), bus=bus, clock=clock, pipeline=pipeline)
        from homeguard.video.source import Frame

        frame = Frame(
            image=BLACK, frame_index=0, camera_id="cam_01", timestamp=clock.now(), source="test.mp4"
        )
        await agent._on_frame(frame)  # noqa: SLF001

        bbox = received[0].payload["bbox"]
        assert bbox["x"] == pytest.approx(0.1)
        assert bbox["y"] == pytest.approx(0.2)
        assert bbox["width"] == pytest.approx(0.4)
        assert bbox["height"] == pytest.approx(0.6)
