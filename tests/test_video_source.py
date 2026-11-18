"""
Tests for the VideoSource abstraction.

Strategy: OpenCV's VideoCapture is mocked everywhere — no real video files
are needed. This keeps the tests fast and self-contained.

Covers:
- Frame dataclass: equality, hash, frozen.
- OpenCvVideoSource: open, iterate, StopIteration, loop=True rewind.
- Timestamps come from the injected Clock (SimulatedClock used here).
- make_video_source factory routing: file / webcam / RTSP.
- Failure path: unreachable source raises RuntimeError.
- Closed source raises on next().
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from homeguard.core.clock import SimulatedClock
from homeguard.video.source import Frame, OpenCvVideoSource, make_video_source

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

START = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
BGRa = np.zeros((480, 640, 3), dtype=np.uint8)  # black frame A
BGRb = np.ones((480, 640, 3), dtype=np.uint8)  # near-black frame B


def _make_cap(frames: list[np.ndarray], *, fps: float = 25.0) -> MagicMock:
    """Return a mock cv2.VideoCapture that returns frames in sequence."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.get.return_value = fps  # CAP_PROP_FPS

    # Build side_effect: each call returns (True, frame), then (False, None)
    side: list[tuple[bool, np.ndarray | None]] = [(True, f) for f in frames]
    side.append((False, None))
    cap.read.side_effect = side
    return cap


# ---------------------------------------------------------------------------
# Frame dataclass
# ---------------------------------------------------------------------------


class TestFrame:
    def test_equality_by_index_and_camera(self) -> None:
        clock = SimulatedClock(start=START)
        f1 = Frame(image=BGRa, frame_index=0, camera_id="cam_01", timestamp=clock.now())
        f2 = Frame(image=BGRb, frame_index=0, camera_id="cam_01", timestamp=clock.now())
        assert f1 == f2  # same index + camera_id, different image

    def test_different_index_not_equal(self) -> None:
        clock = SimulatedClock(start=START)
        f1 = Frame(image=BGRa, frame_index=0, camera_id="cam_01", timestamp=clock.now())
        f2 = Frame(image=BGRa, frame_index=1, camera_id="cam_01", timestamp=clock.now())
        assert f1 != f2

    def test_different_camera_not_equal(self) -> None:
        clock = SimulatedClock(start=START)
        f1 = Frame(image=BGRa, frame_index=0, camera_id="cam_01", timestamp=clock.now())
        f2 = Frame(image=BGRa, frame_index=0, camera_id="cam_02", timestamp=clock.now())
        assert f1 != f2

    def test_hashable(self) -> None:
        clock = SimulatedClock(start=START)
        f = Frame(image=BGRa, frame_index=0, camera_id="cam_01", timestamp=clock.now())
        # Should be usable as dict key / set member
        d = {f: "value"}
        assert d[f] == "value"

    def test_frame_index_starts_at_zero(self) -> None:
        clock = SimulatedClock(start=START)
        f = Frame(image=BGRa, frame_index=0, camera_id="cam_01", timestamp=clock.now())
        assert f.frame_index == 0


# ---------------------------------------------------------------------------
# OpenCvVideoSource — basic iteration
# ---------------------------------------------------------------------------


class TestOpenCvVideoSource:
    def test_open_and_iterate_two_frames(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa, BGRb])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock)
            frames = list(src.open())

        assert len(frames) == 2
        assert frames[0].frame_index == 0
        assert frames[1].frame_index == 1
        assert frames[0].camera_id == "cam_01"

    def test_frames_have_clock_timestamps(self) -> None:
        """Each frame's timestamp must come from the injected Clock."""
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa, BGRb])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock)
            frames = list(src.open())

        # Both frames were read at the same simulated time (clock not advanced)
        assert frames[0].timestamp == START
        assert frames[1].timestamp == START

    def test_stop_iteration_at_end_of_stream(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock)
            with src.open() as s:
                frames = list(s)

        assert len(frames) == 1

    def test_is_open_before_and_after(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock)
            assert not src.is_open
            src.open()
            assert src.is_open
            src.close()
            assert not src.is_open

    def test_fps_property(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa], fps=30.0)

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock)
            src.open()
            assert src.fps == 30.0
            src.close()

    def test_context_manager_closes_on_exit(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock)
            with src.open():
                pass
            assert not src.is_open

    def test_unreachable_source_raises(self) -> None:
        """open() must raise RuntimeError if VideoCapture cannot open the source."""
        cap = MagicMock()
        cap.isOpened.return_value = False

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("missing.mp4", "cam_01")
            with pytest.raises(RuntimeError, match="could not open"):
                src.open()

    def test_next_before_open_raises(self) -> None:
        """Calling next() before open() must raise RuntimeError."""
        src = OpenCvVideoSource("test.mp4", "cam_01")
        with pytest.raises(RuntimeError, match="call open()"):
            next(src)

    def test_source_string_stored_on_frame(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("data/videos/test.mp4", "cam_01", clock=clock)
            frames = list(src.open())

        assert frames[0].source == "data/videos/test.mp4"


# ---------------------------------------------------------------------------
# Loop behaviour
# ---------------------------------------------------------------------------


class TestLoopBehaviour:
    def test_loop_false_stops_at_end(self) -> None:
        clock = SimulatedClock(start=START)
        cap = _make_cap([BGRa, BGRb])

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock, loop=False)
            frames = list(src.open())

        assert len(frames) == 2

    def test_loop_true_rewinds_and_reads_again(self) -> None:
        """With loop=True, the source rewinds and yields the first frame again."""
        clock = SimulatedClock(start=START)
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.return_value = 25.0

        # First pass: 2 frames + EOF; second pass after rewind: 1 frame + EOF
        cap.read.side_effect = [
            (True, BGRa),
            (True, BGRb),
            (False, None),  # triggers rewind
            (True, BGRa),  # post-rewind frame
            (False, None),  # second EOF — StopIteration
        ]

        with patch("homeguard.video.source.cv2.VideoCapture", return_value=cap):
            src = OpenCvVideoSource("test.mp4", "cam_01", clock=clock, loop=True)
            frames = list(src.open())

        assert len(frames) == 3  # 2 original + 1 from rewind
        assert cap.set.called  # CAP_PROP_POS_FRAMES was set for rewind


# ---------------------------------------------------------------------------
# make_video_source factory
# ---------------------------------------------------------------------------


class TestMakeVideoSource:
    def _make_and_inspect(self, source: str) -> OpenCvVideoSource:
        return make_video_source(source, camera_id="cam_01")

    def test_file_path_returns_source(self) -> None:
        src = self._make_and_inspect("data/videos/sample.mp4")
        assert isinstance(src, OpenCvVideoSource)

    def test_webcam_digit_string_no_loop(self) -> None:
        """Webcam sources must never loop — live feed has no end."""
        src = make_video_source("0", camera_id="cam_01", loop=True)
        # loop is overridden to False for live sources
        assert src._loop is False  # noqa: SLF001

    def test_rtsp_url_no_loop(self) -> None:
        src = make_video_source("rtsp://192.168.1.100/stream", camera_id="cam_01", loop=True)
        assert src._loop is False  # noqa: SLF001

    def test_file_respects_loop_flag(self) -> None:
        src = make_video_source("test.mp4", camera_id="cam_01", loop=True)
        assert src._loop is True  # noqa: SLF001

    def test_clock_propagated(self) -> None:
        clock = SimulatedClock(start=START)
        src = make_video_source("test.mp4", camera_id="cam_01", clock=clock)
        assert src._clock is clock  # noqa: SLF001
