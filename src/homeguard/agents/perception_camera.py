"""
PerceptionCameraAgent — CameraAgent with real person detection and tracking.

Design rationale:
- Inherits all VideoSource driving and bus publishing from CameraAgent.
- Overrides _on_frame() to run the PerceptionPipeline synchronously in a
  thread executor (asyncio.to_thread) so the event loop never blocks on
  the CPU-bound YOLO inference.
- Publishes one PERSON_DETECTED event per confirmed track per processed frame.
  The event carries: track_id (stable cross-frame ID), bbox (normalised [0,1]),
  and score (detection confidence). The behavior rule engine (Task 4) will
  analyse these tracks for LOITERING, WALL_CLIMB etc.
- Pipeline is reset() on shutdown so track IDs restart cleanly on reconnect.
- warmup() is called in _run() before the first frame so the YOLO model is
  loaded while the queue fills — hiding the first-frame lag from the user.
"""

from __future__ import annotations

import asyncio
import logging

from homeguard.agents.camera import CameraAgent
from homeguard.core.bus import MessageBus
from homeguard.core.clock import Clock
from homeguard.core.config import CameraConfig
from homeguard.core.schemas import BoundingBox, EventType
from homeguard.normality.memory_bank import NormalityResult, NormalityScorer
from homeguard.perception.pipeline import PerceptionPipeline
from homeguard.perception.tracker import Track
from homeguard.rules.engine import BehaviorRuleEngine
from homeguard.video.source import Frame

logger = logging.getLogger(__name__)


class PerceptionCameraAgent(CameraAgent):
    """CameraAgent with actual person detection and tracking.

    Args:
        config:     CameraConfig for this camera.
        bus:        Shared message bus.
        clock:      Injected clock.
        pipeline:   PerceptionPipeline (detector + tracker). Injected so
                    tests can pass in a mock without touching YOLO.
        target_fps: Frame processing rate. Default 5 FPS on CPU.
    """

    def __init__(
        self,
        config: CameraConfig,
        bus: MessageBus,
        clock: Clock,
        pipeline: PerceptionPipeline,
        target_fps: int = 5,
        loop_source: bool = True,
        rule_engine: BehaviorRuleEngine | None = None,
        normality_scorer: NormalityScorer | None = None,
    ) -> None:
        super().__init__(
            config=config,
            bus=bus,
            clock=clock,
            target_fps=target_fps,
            loop_source=loop_source,
        )
        self._pipeline = pipeline
        self._rule_engine = rule_engine
        self._normality_scorer = normality_scorer
        self.last_tracks: list[Track] = []
        self.last_normality_result: NormalityResult | None = None

    # ------------------------------------------------------------------
    # Override: warmup model before entering frame loop
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        """Warmup YOLO model, then delegate to CameraAgent._run()."""
        self._log.info("warming up perception model camera_id=%r", self._config.id)
        # warmup() blocks; run it in executor so event loop stays free.
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._pipeline.warmup)
        self._log.info("perception model ready camera_id=%r", self._config.id)
        try:
            await super()._run()
        finally:
            self._pipeline.reset()
            if self._rule_engine is not None:
                self._rule_engine.reset()

    # ------------------------------------------------------------------
    # Override: perception on each frame
    # ------------------------------------------------------------------

    async def _on_frame(self, frame: Frame) -> None:
        """Run detection + tracking and publish PERSON_DETECTED events.

        Runs the pipeline synchronously in a thread executor.
        Publishes one PERSON_DETECTED event per confirmed track.
        """
        loop = asyncio.get_event_loop()
        tracks = await loop.run_in_executor(None, self._pipeline.process, frame.image)
        self.last_tracks = tracks
        self.last_normality_result = None

        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            bbox = BoundingBox(x=x1, y=y1, width=max(0.0, x2 - x1), height=max(0.0, y2 - y1))
            await self.publish_anomaly_event(
                event_type=EventType.PERSON_DETECTED,
                score=track.confidence,
                track_id=track.track_id,
                bbox=bbox,
            )

        if self._rule_engine is not None:
            for hit in self._rule_engine.evaluate(tracks, now=self._clock.now()):
                x1, y1, x2, y2 = hit.bbox
                hit_bbox = BoundingBox(
                    x=x1, y=y1, width=max(0.0, x2 - x1), height=max(0.0, y2 - y1)
                )
                await self.publish_anomaly_event(
                    event_type=hit.event_type,
                    score=hit.score,
                    zone=hit.zone,
                    track_id=hit.track_id,
                    bbox=hit_bbox,
                )

        if self._normality_scorer is not None:
            now = self._clock.now()
            try:
                result = await loop.run_in_executor(
                    None, self._normality_scorer.score_frame, frame.image, now
                )
            except Exception:
                self._log.exception(
                    "normality scoring failed camera_id=%r frame_index=%d",
                    frame.camera_id,
                    frame.frame_index,
                )
            else:
                self.last_normality_result = result
                if result.is_anomaly:
                    await self.publish_anomaly_event(
                        event_type=EventType.NORMALITY_ANOMALY,
                        score=result.calibrated_score,
                    )

        if tracks:
            self._log.debug(
                "frame %d: %d person(s) tracked camera_id=%r",
                frame.frame_index,
                len(tracks),
                frame.camera_id,
            )
