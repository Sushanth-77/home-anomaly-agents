"""WebRuntimeManager — bridges HomeGuard agents with the FastAPI web dashboard."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from homeguard.agents.coordinator import CoordinatorAgent
from homeguard.agents.perception_camera import PerceptionCameraAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import RealClock, SimulatedClock
from homeguard.core.config import CameraConfig, CoordinatorConfig, Zone
from homeguard.core.schemas import Envelope, EventType
from homeguard.normality import (
    DINOv2AppearanceScorer,
    DINOv2Encoder,
    NormalityScorer,
    TimeConditionedMemoryBank,
    TorchvisionEncoder,
    head_from_checkpoint,
    inspect_dinov2_checkpoint_config,
)
from homeguard.perception import IoUTracker, PerceptionPipeline, PersonDetector
from homeguard.rules import BehaviorRuleEngine, RuleConfig
from homeguard.video.source import Frame, make_video_source

logger = logging.getLogger("homeguard.web")


def _draw_overlay(
    image: np.ndarray,
    camera_id: str,
    tracks: list[Any],
    normality_score: float | None,
    is_anomaly: bool,
    active_alert: str | None = None,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, and alert status onto a BGR frame copy."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    flagged = is_anomaly or active_alert is not None

    for trk in tracks:
        x1 = int(trk.bbox[0] * w)
        y1 = int(trk.bbox[1] * h)
        x2 = int(trk.bbox[2] * w)
        y2 = int(trk.bbox[3] * h)
        color = (0, 60, 255) if flagged else (40, 220, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{trk.track_id} {trk.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    banner = f"{camera_id} | people:{len(tracks)}"
    if normality_score is not None:
        banner += f" | norm:{normality_score:.2f}"
    if active_alert:
        banner += f" [{active_alert.upper()}]"
    elif is_anomaly:
        banner += " [ANOMALY]"
    bg_color = (20, 20, 180) if flagged else (25, 30, 40)
    cv2.rectangle(canvas, (8, 8), (min(w - 8, 430), 36), bg_color, -1)
    cv2.putText(
        canvas,
        banner,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


@dataclass(frozen=True)
class RecordedFrame:
    """Single annotated frame stored for frame-by-frame review of uploaded videos."""

    index: int
    jpeg: bytes
    people_count: int
    normality_score: float | None
    is_anomaly: bool
    alert: str | None


class WebCameraAgent(PerceptionCameraAgent):
    """PerceptionCameraAgent that keeps an annotated JPEG frame for MJPEG streaming."""

    def __init__(
        self,
        *args: Any,
        detect_stride: int = 3,
        record_frames: bool = False,
        max_recorded_frames: int = 1800,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._detect_stride = max(1, detect_stride)
        self._record_frames = record_frames
        self._max_recorded_frames = max_recorded_frames
        self._raw_frame_count: int = 0
        self.latest_jpeg: bytes | None = None
        self.frame_seq: int = 0
        self.recorded_frames: list[RecordedFrame] = []
        self.frames_processed: int = 0
        self.last_normality_score: float | None = None
        self.last_is_anomaly: bool = False
        self.last_people_count: int = 0
        self.last_alert: str | None = None

    async def _run(self) -> None:
        if not self._record_frames:
            await super()._run()
            return

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._pipeline.warmup)
        start_ts = self._clock.now()
        review_clock = SimulatedClock(start=start_ts)
        orig_clock = self._clock
        self._clock = review_clock
        await self._publish_camera_online()

        src = make_video_source(
            source=self._config.source,
            camera_id=self._config.id,
            clock=review_clock,
            loop=False,
        )
        try:
            with src.open() as opened:
                src_fps = opened.fps if opened.fps > 1.0 else float(self._target_fps)
                sample_stride = max(1, round(src_fps / self._target_fps))
                it = iter(opened)
                while self._running:
                    frame = await asyncio.to_thread(next, it, None)
                    if frame is None:
                        break
                    if frame.frame_index % sample_stride != 0:
                        continue
                    review_clock.set_time(start_ts + timedelta(seconds=frame.frame_index / src_fps))
                    await self._on_frame(frame)
                    await asyncio.sleep(0)
        finally:
            self._running = False
            self._clock = orig_clock
            self._pipeline.reset()
            if self._rule_engine is not None:
                self._rule_engine.reset()
            await self._publish_camera_offline()

    async def _on_frame(self, frame: Frame) -> None:
        run_detection = (self._raw_frame_count % self._detect_stride) == 0
        self._raw_frame_count += 1
        if run_detection:
            await super()._on_frame(frame)
            self.frames_processed += 1
            self.last_people_count = len(self.last_tracks)
            if not self.last_tracks:
                self.last_alert = None
            if self.last_normality_result is not None:
                self.last_normality_score = self.last_normality_result.calibrated_score
                self.last_is_anomaly = self.last_normality_result.is_anomaly

        annotated = await asyncio.to_thread(
            _draw_overlay,
            frame.image,
            self._config.id,
            self.last_tracks,
            self.last_normality_score,
            self.last_is_anomaly,
            self.last_alert,
        )
        ok, buf = await asyncio.to_thread(
            cv2.imencode, ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )
        if ok:
            jpeg_bytes = buf.tobytes()
            self.latest_jpeg = jpeg_bytes
            self.frame_seq += 1
            if self._record_frames and len(self.recorded_frames) < self._max_recorded_frames:
                self.recorded_frames.append(
                    RecordedFrame(
                        index=len(self.recorded_frames),
                        jpeg=jpeg_bytes,
                        people_count=self.last_people_count,
                        normality_score=self.last_normality_score,
                        is_anomaly=self.last_is_anomaly,
                        alert=self.last_alert,
                    )
                )


@dataclass
class CameraSession:
    """Tracks a live or uploaded camera agent running inside WebRuntimeManager."""

    config: CameraConfig
    agent: WebCameraAgent
    task: asyncio.Task[None] | None = None
    mode: str = "live"  # "live" (MJPEG) | "review" (frame-by-frame scrubber)
    metadata: dict[str, Any] = field(default_factory=dict)
    normality_status: dict[str, Any] = field(
        default_factory=lambda: {"calibrated": False, "status": "not_configured", "reason": None}
    )


class WebRuntimeManager:
    """Manages active CameraAgents, CoordinatorAgent, and WebSocket subscribers."""

    def __init__(
        self,
        normality_ckpt: Path | None = Path("models/encoder/contrastive_head.pt"),
        target_fps: int = 15,
        detect_stride: int = 3,
        upload_dir: Path = Path("data/uploads"),
        coordinator_config: CoordinatorConfig | None = None,
    ) -> None:
        self.bus = AsyncMessageBus()
        self.clock = RealClock()
        self.target_fps = target_fps
        self.detect_stride = detect_stride
        self.upload_dir = upload_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.normality_ckpt = normality_ckpt if normality_ckpt and normality_ckpt.exists() else None

        self._coordinator_cfg = coordinator_config or CoordinatorConfig()
        self.coordinator = CoordinatorAgent(
            config=self._coordinator_cfg,
            camera_configs=[],
            bus=self.bus,
            clock=self.clock,
        )
        self._coord_task: asyncio.Task[None] | None = None
        self.sessions: dict[str, CameraSession] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self.incidents: dict[str, dict[str, Any]] = {}
        self._ws_queues: set[asyncio.Queue[dict[str, Any]]] = set()
        self._encoder: TorchvisionEncoder | None = None
        self._dinov2_encoders: dict[tuple[int, str], DINOv2Encoder] = {}
        self._head_ckpt: dict[str, Any] | None = None
        self._default_normality_status: dict[str, Any] = {
            "calibrated": False,
            "status": "not_configured",
            "reason": "no normality checkpoint loaded",
        }
        self._started = False

    async def startup(self, initial_cameras: list[CameraConfig] | None = None) -> None:
        """Start bus subscriptions, CoordinatorAgent, and any initial cameras."""
        if self._started:
            return
        await self.bus.subscribe("events/*", self._on_event)
        await self.bus.subscribe("incidents", self._on_incident)
        self._coord_task = asyncio.create_task(self.coordinator.start())
        self._started = True

        if self.normality_ckpt is not None:
            try:
                loaded_raw = await asyncio.to_thread(
                    torch.load, self.normality_ckpt, map_location="cpu", weights_only=False
                )
                if not isinstance(loaded_raw, dict):
                    raise TypeError(f"expected dict checkpoint, got {type(loaded_raw).__name__}")
                loaded_ckpt: dict[str, Any] = loaded_raw
                self._encoder = await asyncio.to_thread(TorchvisionEncoder, True)
                # Validate that the contrastive head itself can be instantiated.
                if "head_state" in loaded_ckpt:
                    head_from_checkpoint(loaded_ckpt)
                    self._head_ckpt = loaded_ckpt
                else:
                    raise KeyError("missing 'head_state'")
            except Exception as exc:  # noqa: BLE001
                self._head_ckpt = None
                self._default_normality_status = {
                    "calibrated": False,
                    "status": "uncalibrated_invalid",
                    "checkpoint_path": str(self.normality_ckpt),
                    "reason": f"failed to load checkpoint: {exc}",
                }
                logger.warning(
                    "Failed to load normality checkpoint %s (%s). Normality anomaly detection is "
                    "disabled; rule-based detection remains active.",
                    self.normality_ckpt,
                    exc,
                )
            else:
                if "bank_state" in loaded_ckpt:
                    scorer, status = await asyncio.to_thread(
                        self._load_and_validate_scorer,
                        self.normality_ckpt,
                        loaded_ckpt,
                        None,
                        "default",
                    )
                    self._default_normality_status = status
                    if scorer is not None:
                        logger.info("Loaded validated normality checkpoint %s", self.normality_ckpt)
                else:
                    self._default_normality_status = {
                        "calibrated": False,
                        "status": "uncalibrated_head_only",
                        "checkpoint_path": str(self.normality_ckpt),
                        "reason": (
                            "contrastive_head.pt contains only projection-head weights "
                            "(no memory bank or calibration distribution)"
                        ),
                    }
                    logger.warning(
                        "Checkpoint %s contains only contrastive head weights (no memory bank or "
                        "calibration distribution). Normality anomaly detection is disabled until "
                        "a calibrated checkpoint is provided; rule-based detection remains active.",
                        self.normality_ckpt,
                    )
        else:
            self._default_normality_status = {
                "calibrated": False,
                "status": "not_configured",
                "checkpoint_path": None,
                "reason": "no normality checkpoint found or configured",
            }
            logger.warning(
                "No normality checkpoint configured. Normality anomaly detection is disabled; "
                "rule-based detection remains active."
            )

        for cam in initial_cameras or []:
            await self.start_camera(cam)

    async def shutdown(self) -> None:
        """Stop all running cameras and the coordinator cleanly."""
        for cam_id in list(self.sessions):
            await self.stop_camera(cam_id)
        if self._coord_task is not None:
            await self.coordinator.stop()
            self._coord_task.cancel()
            await asyncio.gather(self._coord_task, return_exceptions=True)
            self._coord_task = None
        self._started = False

    def _load_and_validate_scorer(
        self,
        ckpt_path: Path,
        ckpt: dict[str, Any],
        night_hours: Any,
        label: str,
    ) -> tuple[NormalityScorer | None, dict[str, Any]]:
        """Instantiate a NormalityScorer from ``ckpt`` and verify bank + calibrator validity."""
        assert self._encoder is not None
        try:
            head = head_from_checkpoint(ckpt)
            scorer = NormalityScorer(
                encoder=self._encoder,
                head=head,
                memory_bank=TimeConditionedMemoryBank(),
                night_hours=night_hours,
            )
            scorer.load_checkpoint(ckpt_path)
        except Exception as exc:  # noqa: BLE001
            reason = f"malformed normality checkpoint {ckpt_path}: {exc}"
            logger.warning(
                "Camera %s: %s. Normality scoring disabled; rule-based detection remains active.",
                label,
                reason,
            )
            return None, {
                "calibrated": False,
                "status": "uncalibrated_invalid",
                "checkpoint_path": str(ckpt_path),
                "reason": reason,
            }

        status = scorer.calibration_status
        status["checkpoint_path"] = str(ckpt_path)
        if not scorer.is_calibrated:
            status["status"] = "uncalibrated_invalid"
            logger.warning(
                "Camera %s: normality checkpoint %s is not valid (%s). "
                "Normality scoring disabled; rule-based detection remains active.",
                label,
                ckpt_path,
                status.get("reason"),
            )
            return None, status

        status["status"] = "calibrated"
        return scorer, status

    def _build_scorer(self, cam: CameraConfig) -> tuple[NormalityScorer | None, dict[str, Any]]:
        """Build a calibrated NormalityScorer for ``cam``, or disable scoring with a warning.

        Returns ``(scorer, status_dict)``. An uncalibrated scorer (empty memory
        bank, empty tile bank when tile scoring is enabled, or missing/non-finite
        calibration distances) is never returned as operational.
        """
        cam_ckpt_path = Path(cam.normality_checkpoint) if cam.normality_checkpoint else None
        if cam.normality_encoder == "dinov2":
            if cam_ckpt_path is None or not cam_ckpt_path.exists():
                reason = (
                    f"configured DINOv2 normality_checkpoint not found: {cam_ckpt_path}"
                    if cam_ckpt_path is not None
                    else "no DINOv2 normality checkpoint configured"
                )
                logger.warning(
                    "Camera %s: %s. Normality scoring disabled; rule-based detection remains "
                    "active.",
                    cam.id,
                    reason,
                )
                return None, {
                    "calibrated": False,
                    "encoder_type": "dinov2",
                    "normality_scoring_enabled": False,
                    "status": (
                        "uncalibrated_missing_checkpoint"
                        if cam_ckpt_path is not None
                        else "not_configured"
                    ),
                    "checkpoint_path": str(cam_ckpt_path) if cam_ckpt_path is not None else None,
                    "reason": reason,
                }
            try:
                ckpt_cfg = inspect_dinov2_checkpoint_config(cam_ckpt_path)
                enc_key = (int(ckpt_cfg["input_size"]), str(ckpt_cfg["interpolation"]))
                dino_encoder = self._dinov2_encoders.get(enc_key)
                if dino_encoder is None:
                    dino_encoder = DINOv2Encoder(
                        device="cpu",
                        input_size=enc_key[0],
                        interpolation=enc_key[1],
                    )
                    self._dinov2_encoders[enc_key] = dino_encoder
                dino_scorer = DINOv2AppearanceScorer.from_checkpoint(
                    cam_ckpt_path,
                    encoder=dino_encoder,
                    night_hours=cam.night_hours,
                )
            except Exception as exc:  # noqa: BLE001
                reason = f"failed to load DINOv2 normality scorer from {cam_ckpt_path}: {exc}"
                logger.warning(
                    "Camera %s: %s. Normality scoring disabled; rule-based detection remains "
                    "active.",
                    cam.id,
                    reason,
                )
                return None, {
                    "calibrated": False,
                    "encoder_type": "dinov2",
                    "normality_scoring_enabled": False,
                    "status": "uncalibrated_invalid",
                    "checkpoint_path": str(cam_ckpt_path),
                    "reason": reason,
                }
            dino_status = dino_scorer.calibration_status
            dino_status["encoder_type"] = "dinov2"
            dino_status["checkpoint_path"] = str(cam_ckpt_path)
            if not dino_scorer.is_calibrated:
                dino_status["normality_scoring_enabled"] = False
                dino_status["status"] = "uncalibrated_invalid"
                logger.warning(
                    "Camera %s: DINOv2 checkpoint %s is not valid (%s). "
                    "Normality scoring disabled; rule-based detection remains active.",
                    cam.id,
                    cam_ckpt_path,
                    dino_status.get("reason"),
                )
                return None, dino_status
            dino_status["normality_scoring_enabled"] = True
            dino_status["status"] = "calibrated"
            logger.info("Camera %s: loaded calibrated DINOv2 checkpoint %s", cam.id, cam_ckpt_path)
            return dino_scorer, dino_status

        target_ckpt: Path | None = None
        if cam_ckpt_path is not None:
            if cam_ckpt_path.exists():
                target_ckpt = cam_ckpt_path
            else:
                reason = f"configured normality_checkpoint not found: {cam_ckpt_path}"
                logger.warning(
                    "Camera %s: %s. Normality scoring disabled; rule-based detection remains "
                    "active.",
                    cam.id,
                    reason,
                )
                return None, {
                    "calibrated": False,
                    "status": "uncalibrated_missing_checkpoint",
                    "checkpoint_path": str(cam_ckpt_path),
                    "reason": reason,
                }
        elif self.normality_ckpt is not None and self._head_ckpt is not None:
            if "bank_state" in self._head_ckpt:
                target_ckpt = self.normality_ckpt
            else:
                reason = (
                    f"default checkpoint {self.normality_ckpt} contains only projection-head "
                    "weights (no memory bank or calibration distribution)"
                )
                logger.warning(
                    "Camera %s: %s. Normality scoring disabled; rule-based detection remains "
                    "active.",
                    cam.id,
                    reason,
                )
                return None, {
                    "calibrated": False,
                    "status": "uncalibrated_head_only",
                    "checkpoint_path": str(self.normality_ckpt),
                    "reason": reason,
                }
        else:
            reason = "no normality checkpoint configured"
            logger.warning(
                "Camera %s: %s. Normality scoring disabled; rule-based detection remains active.",
                cam.id,
                reason,
            )
            return None, {
                "calibrated": False,
                "status": "not_configured",
                "checkpoint_path": None,
                "reason": reason,
            }

        if self._encoder is None:
            self._encoder = TorchvisionEncoder(pretrained=True)

        try:
            raw_ckpt = torch.load(target_ckpt, map_location="cpu", weights_only=False)
            if not isinstance(raw_ckpt, dict):
                raise TypeError(f"expected dict checkpoint, got {type(raw_ckpt).__name__}")
            ckpt: dict[str, Any] = raw_ckpt
        except Exception as exc:  # noqa: BLE001
            reason = f"failed to load checkpoint {target_ckpt}: {exc}"
            logger.warning(
                "Camera %s: %s. Normality scoring disabled; rule-based detection remains active.",
                cam.id,
                reason,
            )
            return None, {
                "calibrated": False,
                "status": "uncalibrated_invalid",
                "checkpoint_path": str(target_ckpt),
                "reason": reason,
            }

        if "bank_state" not in ckpt:
            reason = (
                f"checkpoint {target_ckpt} does not contain a memory bank (head-only checkpoint)"
            )
            logger.warning(
                "Camera %s: %s. Normality scoring disabled; rule-based detection remains active.",
                cam.id,
                reason,
            )
            return None, {
                "calibrated": False,
                "status": "uncalibrated_head_only",
                "checkpoint_path": str(target_ckpt),
                "reason": reason,
            }

        scorer, status = self._load_and_validate_scorer(target_ckpt, ckpt, cam.night_hours, cam.id)
        if scorer is None:
            return None, status

        logger.info(
            "Camera %s: loaded calibrated normality checkpoint %s "
            "(global_bank=%d, tile_bank=%d, calibrator=%d)",
            cam.id,
            target_ckpt,
            status["global_bank_size"],
            status["tile_bank_size"],
            status["calibrator_count"],
        )
        return scorer, status

    async def start_camera(
        self,
        config: CameraConfig,
        dwell_seconds: float = 6.0,
        mode: str = "live",
    ) -> CameraSession:
        """Start (or replace) a CameraAgent for a webcam, RTSP URL, or video file."""
        if config.id in self.sessions:
            await self.stop_camera(config.id)

        if not config.zones:
            config = config.model_copy(
                update={
                    "zones": [
                        Zone(
                            name="monitored_area",
                            polygon=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                        )
                    ]
                }
            )

        pipeline = PerceptionPipeline(detector=PersonDetector(), tracker=IoUTracker())
        rule_engine = BehaviorRuleEngine(
            config,
            rule_config=RuleConfig(loiter_dwell_seconds=max(1.0, dwell_seconds)),
        )
        scorer, normality_status = self._build_scorer(config)

        is_review = mode == "review"
        agent = WebCameraAgent(
            config=config,
            bus=self.bus,
            clock=self.clock,
            pipeline=pipeline,
            target_fps=self.target_fps,
            loop_source=not is_review,
            detect_stride=self.detect_stride,
            record_frames=is_review,
            rule_engine=rule_engine,
            normality_scorer=scorer,
        )
        await self.coordinator.register_camera(config)
        task = asyncio.create_task(agent.start())
        session = CameraSession(
            config=config,
            agent=agent,
            task=task,
            mode=mode,
            normality_status=normality_status,
        )
        self.sessions[config.id] = session
        await self._broadcast({"type": "camera_added", "camera": self._serialize_session(session)})
        return session

    async def stop_camera(self, camera_id: str) -> bool:
        """Stop and remove an active CameraSession."""
        session = self.sessions.pop(camera_id, None)
        if session is None:
            return False
        await session.agent.stop()
        await self.coordinator.unregister_camera(camera_id)
        if session.task is not None:
            session.task.cancel()
            await asyncio.gather(session.task, return_exceptions=True)
        await self._broadcast({"type": "camera_removed", "camera_id": camera_id})
        return True

    def register_ws(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._ws_queues.add(q)
        return q

    def unregister_ws(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._ws_queues.discard(q)

    async def _broadcast(self, msg: dict[str, Any]) -> None:
        for q in list(self._ws_queues):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await q.put(msg)

    async def _on_event(self, env: Envelope) -> None:
        payload = dict(env.payload)
        self.events.appendleft(payload)
        etype = payload.get("event_type")
        if etype in {
            EventType.LOITERING.value,
            EventType.WALL_CLIMB.value,
            EventType.NIGHT_PRESENCE.value,
            EventType.ENTRY_WRONG_ROUTE.value,
            EventType.NORMALITY_ANOMALY.value,
        }:
            sess = self.sessions.get(str(payload.get("camera_id", "")))
            if sess is not None:
                sess.agent.last_alert = str(etype)
                sess.agent.last_is_anomaly = True
        # Skip noisy per-frame person_detected on WebSocket; keep anomalies/lifecycle
        if etype != EventType.PERSON_DETECTED.value:
            await self._broadcast({"type": "event", "event": payload})

    async def _on_incident(self, env: Envelope) -> None:
        inc = dict(env.payload)
        inc_id = str(inc.get("id", ""))
        if inc_id:
            self.incidents[inc_id] = inc
        await self._broadcast({"type": "incident", "incident": inc})

    def _serialize_session(self, session: CameraSession) -> dict[str, Any]:
        return {
            "id": session.config.id,
            "location": session.config.location,
            "source": session.config.source,
            "mode": session.mode,
            "total_frames": len(session.agent.recorded_frames),
            "frames_processed": session.agent.frames_processed,
            "people_count": session.agent.last_people_count,
            "normality_score": session.agent.last_normality_score,
            "normality_calibrated": bool(session.normality_status.get("calibrated", False)),
            "normality_status": session.normality_status.get("status", "not_configured"),
            "normality_details": dict(session.normality_status),
            "is_anomaly": session.agent.last_is_anomaly,
            "running": session.agent.is_running,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return full dashboard state for GET /api/state."""
        cameras = [self._serialize_session(s) for s in self.sessions.values()]
        total_cameras = len(cameras)
        calibrated_count = sum(1 for c in cameras if c["normality_calibrated"])
        default_status = dict(self._default_normality_status)

        if total_cameras == 0:
            top_calibrated = bool(default_status.get("calibrated", False))
            top_status = str(default_status.get("status", "not_configured"))
            top_details: dict[str, Any] = {
                **default_status,
                "calibrated_camera_count": 0,
                "total_camera_count": 0,
            }
        elif calibrated_count == total_cameras:
            top_calibrated = True
            top_status = "calibrated"
            top_details = {
                "calibrated": True,
                "status": "calibrated",
                "calibrated_camera_count": calibrated_count,
                "total_camera_count": total_cameras,
                "default_normality_status": default_status.get("status", "not_configured"),
                "reason": None,
            }
        elif calibrated_count > 0:
            top_calibrated = True
            top_status = "partially_calibrated"
            top_details = {
                "calibrated": True,
                "status": "partially_calibrated",
                "calibrated_camera_count": calibrated_count,
                "total_camera_count": total_cameras,
                "default_normality_status": default_status.get("status", "not_configured"),
                "reason": (
                    f"{calibrated_count}/{total_cameras} active camera(s) have valid "
                    "calibrated normality checkpoints"
                ),
            }
        else:
            top_calibrated = False
            top_status = str(default_status.get("status", "not_configured"))
            top_details = {
                **default_status,
                "calibrated": False,
                "calibrated_camera_count": 0,
                "total_camera_count": total_cameras,
            }

        return {
            "contrastive_head_loaded": self._head_ckpt is not None,
            "contrastive_head_path": str(self.normality_ckpt) if self.normality_ckpt else None,
            "normality_calibrated": top_calibrated,
            "normality_status": top_status,
            "normality_details": top_details,
            "cameras": cameras,
            "incidents": list(reversed(list(self.incidents.values()))),
            "events": [
                e for e in self.events if e.get("event_type") != EventType.PERSON_DETECTED.value
            ][:50],
        }
