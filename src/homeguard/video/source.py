"""
VideoSource abstraction for HomeGuard.

Design rationale:
- Agents never open video files or cameras directly — they go through this
  interface. Swapping a file for an RTSP camera or a simulator later requires
  only a config change, not a code change.
- The interface is a synchronous iterator of numpy frames. CameraAgent drives
  it inside an asyncio task with run_in_executor so the event loop never blocks
  on I/O (OpenCV's VideoCapture.read() is blocking).
- Frame is a lightweight dataclass (not a pydantic model — no need to serialize
  frames, and numpy arrays are not JSON-serialisable anyway).
- Both RealClock and SimulatedClock are supported: the Frame timestamp comes
  from the injected Clock, not from the video file's internal timer.
- VideoSourceFactory reads the 'source' string and returns the right subclass:
    - path ending in .mp4 / .avi / … → FileVideoSource
    - "0", "1", … → WebcamVideoSource (integer index)
    - starts with "rtsp://" → RtspVideoSource (alias for FileVideoSource
      since OpenCV's VideoCapture handles RTSP too)
  New backends can be added here without changing agents.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from homeguard.core.clock import Clock, RealClock

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frame — a single decoded video frame with metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """A single decoded video frame with associated metadata.

    Attributes:
        image:        H×W×3 uint8 BGR numpy array (OpenCV default).
        frame_index:  Zero-based position in the stream.
        camera_id:    Camera this frame came from.
        timestamp:    UTC-aware datetime from the injected Clock at read time.
                      Not the video file's embedded timestamp.
        source:       Original source string (file path, RTSP URL, webcam index).
    """

    image: np.ndarray
    frame_index: int
    camera_id: str
    timestamp: object  # datetime; declared as object to avoid circular import issues
    source: str = ""

    def __eq__(self, other: object) -> bool:
        """Equality based on frame_index + camera_id, not numpy array content."""
        if not isinstance(other, Frame):
            return NotImplemented
        return self.frame_index == other.frame_index and self.camera_id == other.camera_id

    def __hash__(self) -> int:
        return hash((self.frame_index, self.camera_id))


# ---------------------------------------------------------------------------
# VideoSource interface
# ---------------------------------------------------------------------------


class VideoSource(ABC):
    """Abstract video source that yields Frames one at a time.

    Usage (in a thread / executor):
        with source.open() as src:
            for frame in src:
                process(frame)

    The context manager guarantees the underlying capture is released even
    if the loop exits via exception or break.
    """

    @abstractmethod
    def open(self) -> VideoSource:
        """Open / connect to the video source. Returns self for use as context manager."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release all resources. Called automatically by __exit__."""
        ...

    @abstractmethod
    def __iter__(self) -> VideoSource:
        """Return the iterator (self)."""
        ...

    @abstractmethod
    def __next__(self) -> Frame:
        """Return the next frame. Raise StopIteration when the stream ends."""
        ...

    def __enter__(self) -> VideoSource:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    @abstractmethod
    def fps(self) -> float:
        """Frames per second of the underlying source (0 if unknown)."""
        ...

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """True if the source has been opened and not yet closed."""
        ...


# ---------------------------------------------------------------------------
# OpenCvVideoSource — shared implementation for file, webcam, RTSP
# ---------------------------------------------------------------------------


class OpenCvVideoSource(VideoSource):
    """VideoSource backed by OpenCV's VideoCapture.

    Handles: local files (.mp4, .avi, …), RTSP streams, and webcams (integer
    index as a string). OpenCV's VideoCapture accepts all three natively.

    Args:
        source:    File path, RTSP URL, or webcam index string ("0").
        camera_id: Identifier for the camera this source belongs to.
        clock:     Injected clock for timestamping frames.
        loop:      If True (default for files), restart from the beginning
                   when the stream ends. Set False for live feeds.
    """

    def __init__(
        self,
        source: str,
        camera_id: str,
        clock: Clock | None = None,
        loop: bool = False,
    ) -> None:
        self._source = source
        self._camera_id = camera_id
        self._clock: Clock = clock if clock is not None else RealClock()
        self._loop = loop
        self._cap: cv2.VideoCapture | None = None
        self._frame_index: int = 0

    # -- VideoSource interface -----------------------------------------------

    def open(self) -> VideoSource:
        """Open the VideoCapture. Raises RuntimeError if the source is unreachable."""
        # webcam index is a digit string; OpenCV needs an int for those
        cv_source: str | int = int(self._source) if self._source.isdigit() else self._source
        self._cap = cv2.VideoCapture(cv_source)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"VideoSource: could not open '{self._source}'. "
                "Check the path, RTSP URL, or webcam index."
            )
        self._frame_index = 0
        logger.info("VideoSource opened: source=%r camera_id=%r", self._source, self._camera_id)
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info(
                "VideoSource closed: source=%r camera_id=%r frames_read=%d",
                self._source,
                self._camera_id,
                self._frame_index,
            )

    def __iter__(self) -> VideoSource:
        return self

    def __next__(self) -> Frame:
        if self._cap is None:
            raise RuntimeError("VideoSource: call open() before iterating.")

        ret, bgr = self._cap.read()

        if not ret:
            if self._loop:
                # Rewind to the beginning (file sources only)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, bgr = self._cap.read()
                if not ret:
                    raise StopIteration
            else:
                raise StopIteration

        frame = Frame(
            image=bgr,
            frame_index=self._frame_index,
            camera_id=self._camera_id,
            timestamp=self._clock.now(),
            source=self._source,
        )
        self._frame_index += 1
        return frame

    # -- Properties ---------------------------------------------------------

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS))

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()


# ---------------------------------------------------------------------------
# VideoSourceFactory
# ---------------------------------------------------------------------------


def make_video_source(
    source: str,
    camera_id: str,
    clock: Clock | None = None,
    loop: bool = False,
) -> OpenCvVideoSource:
    """Create the appropriate VideoSource for the given source string.

    Routing logic:
      - Digit string ("0", "1") → webcam (loop=False enforced)
      - Starts with "rtsp://"   → RTSP stream (loop=False enforced)
      - Anything else           → treated as a file path

    Args:
        source:    Raw source string from CameraConfig.source.
        camera_id: Camera id for frame metadata and logging.
        clock:     Injected clock. Defaults to RealClock().
        loop:      Repeat file when it ends (ignored for live streams/webcams).
    """
    is_live = source.isdigit() or source.startswith("rtsp://")
    effective_loop = False if is_live else loop

    logger.debug(
        "VideoSourceFactory: source=%r camera_id=%r loop=%r is_live=%r",
        source,
        camera_id,
        effective_loop,
        is_live,
    )
    return OpenCvVideoSource(source, camera_id, clock=clock, loop=effective_loop)
