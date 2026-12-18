"""FastAPI application for live camera feeds, video upload, and incident monitoring."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from homeguard.core.config import CameraConfig
from homeguard.web.manager import WebRuntimeManager

_STATIC_DIR = Path(__file__).parent / "static"
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class LiveCameraRequest(BaseModel):
    """Payload to start a live webcam, RTSP stream, or local video file."""

    camera_id: str = Field(..., min_length=1, max_length=64)
    source: str = Field(default="0", min_length=1)
    location: str = Field(default="Live Camera")
    dwell_seconds: float = Field(default=6.0, ge=1.0, le=300.0)


def _sanitize_camera_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "cam_upload"


def create_app(
    manager: WebRuntimeManager | None = None,
    initial_cameras: list[CameraConfig] | None = None,
) -> FastAPI:
    """Create the FastAPI app wired to a WebRuntimeManager."""
    runtime = manager or WebRuntimeManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await runtime.startup(initial_cameras=initial_cameras)
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title="HomeGuard Live Monitor", version="0.1.0", lifespan=lifespan)
    app.state.manager = runtime

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return runtime.snapshot()

    @app.post("/api/cameras/live")
    async def start_live_camera(req: LiveCameraRequest) -> dict[str, Any]:
        cam_id = _sanitize_camera_id(req.camera_id)
        cfg = CameraConfig(id=cam_id, source=req.source.strip(), location=req.location.strip())
        session = await runtime.start_camera(cfg, dwell_seconds=req.dwell_seconds)
        return {"status": "started", "camera": runtime._serialize_session(session)}

    @app.post("/api/cameras/upload")
    async def upload_video(
        file: Annotated[UploadFile, File(...)],
        camera_id: Annotated[str, Form()] = "",
        location: Annotated[str, Form()] = "Uploaded Video",
        dwell_seconds: Annotated[float, Form()] = 6.0,
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.mp4").name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".avi", ".mkv", ".mov", ".webm"}:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported video format '{suffix}'. Use .mp4, .avi, .mkv, .mov, or .webm."
                ),
            )

        cam_id = _sanitize_camera_id(camera_id or Path(filename).stem)
        dest = runtime.upload_dir / f"{cam_id}{suffix}"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        dest.write_bytes(data)

        cfg = CameraConfig(id=cam_id, source=str(dest), location=location.strip() or filename)
        session = await runtime.start_camera(cfg, dwell_seconds=dwell_seconds, mode="review")
        return {"status": "started", "camera": runtime._serialize_session(session)}

    @app.delete("/api/cameras/{camera_id}")
    async def remove_camera(camera_id: str) -> dict[str, Any]:
        stopped = await runtime.stop_camera(camera_id)
        if not stopped:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found.")
        return {"status": "stopped", "camera_id": camera_id}

    @app.get("/api/cameras/{camera_id}/stream")
    async def stream_camera(camera_id: str) -> StreamingResponse:
        if camera_id not in runtime.sessions:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found.")

        async def _mjpeg() -> AsyncIterator[bytes]:
            last_seq = -1
            while camera_id in runtime.sessions:
                session = runtime.sessions.get(camera_id)
                if session is None:
                    break
                frame_bytes = session.agent.latest_jpeg
                seq = session.agent.frame_seq
                if frame_bytes is not None and seq != last_seq:
                    last_seq = seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                await asyncio.sleep(0.03)

        return StreamingResponse(
            _mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/cameras/{camera_id}/frames")
    async def list_recorded_frames(camera_id: str) -> dict[str, Any]:
        session = runtime.sessions.get(camera_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found.")
        frames = session.agent.recorded_frames
        return {
            "camera_id": camera_id,
            "total_frames": len(frames),
            "processing": session.agent.is_running,
            "fps": runtime.target_fps,
            "frames": [
                {
                    "index": f.index,
                    "people_count": f.people_count,
                    "normality_score": f.normality_score,
                    "is_anomaly": f.is_anomaly,
                    "alert": f.alert,
                }
                for f in frames
            ],
        }

    @app.get("/api/cameras/{camera_id}/frame/{frame_idx}")
    async def get_recorded_frame(camera_id: str, frame_idx: int) -> Response:
        session = runtime.sessions.get(camera_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found.")
        frames = session.agent.recorded_frames
        if frame_idx < 0 or frame_idx >= len(frames):
            raise HTTPException(status_code=404, detail=f"Frame {frame_idx} out of range.")
        return Response(content=frames[frame_idx].jpeg, media_type="image/jpeg")

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        q = runtime.register_ws()
        try:
            await ws.send_json({"type": "snapshot", **runtime.snapshot()})
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            runtime.unregister_ws(q)

    return app
