"""Tests for the HomeGuard FastAPI web dashboard endpoints."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from homeguard.core.config import CameraConfig
from homeguard.web import WebRuntimeManager, create_app
from homeguard.web.manager import CameraSession, RecordedFrame


def _make_fake_session(
    cam_id: str, source: str, location: str, mode: str = "live"
) -> CameraSession:
    agent = MagicMock()
    agent.stop = AsyncMock()
    agent.frames_processed = 0
    agent.last_people_count = 0
    agent.last_normality_score = None
    agent.last_is_anomaly = False
    agent.is_running = True
    agent.latest_jpeg = None
    agent.recorded_frames = [
        RecordedFrame(
            index=0,
            jpeg=b"\xff\xd8\xff\xd9",
            people_count=1,
            normality_score=0.42,
            is_anomaly=False,
            alert=None,
        )
    ]
    return CameraSession(
        config=CameraConfig(id=cam_id, source=source, location=location),
        agent=agent,
        mode=mode,
    )


class TestWebApp:
    def test_index_and_initial_state(self, tmp_path: Path) -> None:
        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        app = create_app(manager=manager)
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "HomeGuard Multi-Camera Monitor" in home.text

            state = client.get("/api/state")
            assert state.status_code == 200
            body = state.json()
            assert body["cameras"] == []
            assert body["incidents"] == []

    def test_start_live_and_delete_camera(self, tmp_path: Path) -> None:
        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")

        async def _fake_start(cfg: CameraConfig, **_kwargs: object) -> CameraSession:
            sess = _make_fake_session(cfg.id, cfg.source, cfg.location)
            manager.sessions[cfg.id] = sess
            return sess

        async def _fake_stop(cam_id: str) -> bool:
            return manager.sessions.pop(cam_id, None) is not None

        app = create_app(manager=manager)
        with (
            patch.object(manager, "start_camera", side_effect=_fake_start),
            patch.object(manager, "stop_camera", side_effect=_fake_stop),
            TestClient(app) as client,
        ):
            res = client.post(
                "/api/cameras/live",
                json={"camera_id": "front gate", "source": "0", "location": "Gate"},
            )
            assert res.status_code == 200
            assert res.json()["camera"]["id"] == "front_gate"

            delete_res = client.delete("/api/cameras/front_gate")
            assert delete_res.status_code == 200
            assert delete_res.json()["status"] == "stopped"

            missing_res = client.delete("/api/cameras/front_gate")
            assert missing_res.status_code == 404

    def test_upload_video_saves_file_and_rejects_bad_ext(self, tmp_path: Path) -> None:
        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")

        async def _fake_start(
            cfg: CameraConfig, *, mode: str = "live", **_kwargs: object
        ) -> CameraSession:
            sess = _make_fake_session(cfg.id, cfg.source, cfg.location, mode=mode)
            manager.sessions[cfg.id] = sess
            return sess

        app = create_app(manager=manager)
        with (
            patch.object(manager, "start_camera", new=AsyncMock(side_effect=_fake_start)),
            TestClient(app) as client,
        ):
            bad = client.post(
                "/api/cameras/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            assert bad.status_code == 400

            good = client.post(
                "/api/cameras/upload",
                files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
                data={"camera_id": "clip_cam"},
            )
            assert good.status_code == 200
            assert good.json()["camera"]["id"] == "clip_cam"
            assert good.json()["camera"]["mode"] == "review"
            assert (tmp_path / "uploads" / "clip_cam.mp4").read_bytes() == b"fake-mp4-bytes"

            frames_res = client.get("/api/cameras/clip_cam/frames")
            assert frames_res.status_code == 200
            assert frames_res.json()["total_frames"] == 1

            frame_res = client.get("/api/cameras/clip_cam/frame/0")
            assert frame_res.status_code == 200
            assert frame_res.content == b"\xff\xd8\xff\xd9"
