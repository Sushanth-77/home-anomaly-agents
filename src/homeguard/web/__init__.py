"""HomeGuard web application package (FastAPI + MJPEG + WebSocket dashboard)."""

from homeguard.web.app import create_app
from homeguard.web.manager import WebRuntimeManager

__all__ = ["WebRuntimeManager", "create_app"]
