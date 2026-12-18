"""
CameraAgent — per-camera agent that drives the video source and publishes events.

Design rationale:
- OpenCV's VideoCapture.read() is a blocking call. Running it in the event
  loop would freeze all other agents. Solution: read frames in a thread
  (via run_in_executor) and feed them to an asyncio.Queue. The agent's
  async loop dequeues frames and processes them without blocking.
- call_soon_threadsafe() is the correct way to put items into an asyncio.Queue
  from a non-async thread. Direct queue.put_nowait() from a thread is not
  thread-safe with the event loop.
- CameraAgent publishes CAMERA_ONLINE at startup and CAMERA_OFFLINE on exit
  (clean stop or error). The CoordinatorAgent reacts to these.
- _on_frame() is a hook that Task 2 (perception pipeline) will override.
  For Task 1 it is a no-op, keeping the demo runnable with no perception code.
- target_fps controls how many frames per second are processed (not read).
  Extra frames are silently dropped; this keeps CPU use low.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import timedelta

from homeguard.agents.base import BaseAgent
from homeguard.core.bus import MessageBus
from homeguard.core.clock import Clock
from homeguard.core.config import CameraConfig
from homeguard.core.schemas import BoundingBox, Envelope, Event, EventType
from homeguard.video.source import Frame, make_video_source

logger = logging.getLogger(__name__)


class CameraAgent(BaseAgent):
    """Agent for a single camera.

    Lifecycle:
        start() → publishes CAMERA_ONLINE → reads frames → processes them
        stop()  → signals reader thread → publishes CAMERA_OFFLINE

    Args:
        config:     CameraConfig for this camera (from cameras.yaml).
        bus:        Shared message bus.
        clock:      Injected clock (SimulatedClock for tests/replay).
        target_fps: Max frames per second to process. Extra frames are dropped.
                    Keep low (5–10) on CPU-only hardware.
    """

    def __init__(
        self,
        config: CameraConfig,
        bus: MessageBus,
        clock: Clock,
        target_fps: int = 5,
        loop_source: bool = True,
    ) -> None:
        super().__init__(agent_id=config.id, bus=bus, clock=clock)
        self._config = config
        self._target_fps = max(1, target_fps)
        self._loop_source = loop_source

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        """Drive the VideoSource in a thread, process frames in async context."""
        await self._publish_camera_online()

        # Queue bridges the blocking thread and the async event loop.
        # maxsize=64: at 5fps this is ~12 seconds of buffer — plenty.
        queue: asyncio.Queue[Frame | None] = asyncio.Queue(maxsize=64)
        loop = asyncio.get_event_loop()

        src = make_video_source(
            source=self._config.source,
            camera_id=self._config.id,
            clock=self._clock,
            loop=self._loop_source,
        )

        def _enqueue(item: Frame | None) -> None:
            """Put item on queue without crashing if full; always deliver None sentinel."""
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                if item is None:
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    queue.put_nowait(None)

        def _reader_thread() -> None:
            """Blocking frame reader — runs in a thread executor.

            Puts frames into the asyncio queue via call_soon_threadsafe so
            the event loop is never touched directly from this thread.
            Paces when queue nears capacity so fast file playback never drops
            frames uncontrollably or raises QueueFull.
            Signals end by putting None.
            """
            try:
                with src.open() as s:
                    for frame in s:
                        while self._running and queue.qsize() >= 60:
                            time.sleep(0.01)
                        if not self._running:
                            break
                        loop.call_soon_threadsafe(_enqueue, frame)
            except Exception:
                self._log.exception("frame reader thread raised an exception")
            finally:
                # Always signal the async side that the stream ended.
                loop.call_soon_threadsafe(_enqueue, None)

        # Launch the blocking reader in the default thread pool executor.
        reader_future = loop.run_in_executor(None, _reader_thread)

        # Compute the minimum interval between processed frames.
        frame_interval = timedelta(seconds=1.0 / self._target_fps)
        last_processed_at = self._clock.now() - frame_interval  # process first frame immediately

        try:
            while self._running:
                try:
                    # Wait up to 10 s for the next frame; timeout means source stalled.
                    frame = await asyncio.wait_for(queue.get(), timeout=10.0)
                except TimeoutError:
                    self._log.warning(
                        "frame queue timeout — source may have stalled camera_id=%r",
                        self._config.id,
                    )
                    break

                if frame is None:
                    self._log.info("video source stream ended camera_id=%r", self._config.id)
                    break

                # Rate-limit: skip frames to stay at target_fps.
                now = self._clock.now()
                if (now - last_processed_at) >= frame_interval:
                    await self._on_frame(frame)
                    last_processed_at = now

        finally:
            self._running = False
            # Wait for the reader thread to exit cleanly.
            await asyncio.gather(asyncio.wrap_future(reader_future), return_exceptions=True)
            await self._publish_camera_offline()

    # ------------------------------------------------------------------
    # Frame hook — override in task 2+
    # ------------------------------------------------------------------

    async def _on_frame(self, frame: Frame) -> None:
        """Called for each frame at the target rate. No-op in Task 1.

        Task 2 will override this to run detection → tracking → pose →
        behavior rule engine → normality scorer → publish events.
        """
        self._log.debug("frame camera_id=%r frame_index=%d", frame.camera_id, frame.frame_index)

    # ------------------------------------------------------------------
    # Event publishing helpers
    # ------------------------------------------------------------------

    async def _publish_camera_online(self) -> None:
        """Notify the bus that this camera is alive."""
        await self._publish_event(EventType.CAMERA_ONLINE, score=1.0)
        self._log.info("camera online camera_id=%r source=%r", self._config.id, self._config.source)

    async def _publish_camera_offline(self) -> None:
        """Notify the bus that this camera has disconnected."""
        await self._publish_event(EventType.CAMERA_OFFLINE, score=1.0)
        self._log.info("camera offline camera_id=%r", self._config.id)

    async def _publish_event(self, event_type: EventType, score: float = 1.0) -> None:
        """Create an Event and wrap it in an Envelope, then publish to the bus."""
        event = Event(
            camera_id=self._config.id,
            event_type=event_type,
            score=score,
            timestamp=self._clock.now(),
        )
        envelope = Envelope.from_event(event, sender=self.agent_id, sent_at=self._clock.now())
        await self._bus.publish(f"events/{self._config.id}", envelope)

    # ------------------------------------------------------------------
    # Public event API (for rule engine / normality model in task 2+)
    # ------------------------------------------------------------------

    async def publish_anomaly_event(
        self,
        event_type: EventType,
        score: float,
        zone: str | None = None,
        track_id: str | None = None,
        bbox: BoundingBox | None = None,
    ) -> None:
        """Publish an anomaly event from within _on_frame().

        Called by the perception/rule layer (Task 2+) when an anomaly
        is detected. Wraps in a typed Event, then publishes to the bus.
        """
        event = Event(
            camera_id=self._config.id,
            event_type=event_type,
            score=score,
            timestamp=self._clock.now(),
            zone=zone,
            track_id=track_id,
            bbox=bbox,
        )
        envelope = Envelope.from_event(event, sender=self.agent_id, sent_at=self._clock.now())
        await self._bus.publish(f"events/{self._config.id}", envelope)
        self._log.info(
            "anomaly event published type=%r score=%.2f camera_id=%r zone=%r track_id=%r",
            event_type,
            score,
            self._config.id,
            zone,
            track_id,
        )
