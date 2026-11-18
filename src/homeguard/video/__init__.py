"""homeguard.video — video source abstraction and implementations."""

from homeguard.video.source import Frame, OpenCvVideoSource, VideoSource, make_video_source

__all__ = [
    "Frame",
    "VideoSource",
    "OpenCvVideoSource",
    "make_video_source",
]
