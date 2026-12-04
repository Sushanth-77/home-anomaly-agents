"""
Zone & trip-line annotation helpers for HomeGuard.

Design rationale:
- All zone polygons and trip-lines in cameras.yaml use normalised [0, 1]
  coordinates so configs are resolution-independent.
- Keeping geometry conversion, Pydantic validation, YAML export, and overlay
  rendering in this pure module lets us unit-test everything without a GUI
  display, while scripts/annotate_zones.py provides the thin OpenCV UI loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import yaml

from homeguard.core.config import CamerasConfig, TripLine, Zone
from homeguard.core.loader import load_cameras_config
from homeguard.video.source import make_video_source

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

# BGR colors for OpenCV overlay rendering
_ZONE_COLORS: dict[str, tuple[int, int, int]] = {
    "door": (60, 200, 60),  # green
    "restricted": (60, 60, 230),  # red
    "public": (220, 150, 40),  # blue
}
_DEFAULT_ZONE_COLOR = (200, 200, 60)
_LINE_COLOR = (0, 215, 255)  # amber/yellow
_DRAFT_COLOR = (255, 255, 255)


def normalize_point(
    x_px: int | float,
    y_px: int | float,
    width: int,
    height: int,
    precision: int = 4,
) -> list[float]:
    """Convert pixel coordinates (x_px, y_px) to clamped [0, 1] coordinates.

    Args:
        x_px:      Horizontal pixel position.
        y_px:      Vertical pixel position.
        width:     Frame width in pixels (must be > 0).
        height:    Frame height in pixels (must be > 0).
        precision: Decimal places to round to (default 4).

    Returns:
        [x_norm, y_norm] with both values clamped to [0.0, 1.0].
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"frame dimensions must be positive, got {width}x{height}")

    x_norm = round(max(0.0, min(1.0, float(x_px) / width)), precision)
    y_norm = round(max(0.0, min(1.0, float(y_px) / height)), precision)
    return [x_norm, y_norm]


def denormalize_point(
    point: Sequence[float],
    width: int,
    height: int,
) -> tuple[int, int]:
    """Convert a normalised [x, y] point back to integer pixel coordinates."""
    if len(point) != 2:
        raise ValueError(f"expected 2D point, got {point!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"frame dimensions must be positive, got {width}x{height}")

    x_px = int(round(point[0] * width))
    y_px = int(round(point[1] * height))
    return (max(0, min(width - 1, x_px)), max(0, min(height - 1, y_px)))


def build_zone(
    name: str,
    zone_type: str,
    pixel_points: Sequence[tuple[int | float, int | float]],
    width: int,
    height: int,
) -> Zone:
    """Build and validate a normalised Zone from pixel polygon vertices."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("zone name must not be empty")
    normalised = [normalize_point(x, y, width, height) for x, y in pixel_points]
    return Zone(name=clean_name, type=zone_type.strip() or "public", polygon=normalised)


def build_trip_line(
    name: str,
    direction: str,
    pixel_points: Sequence[tuple[int | float, int | float]],
    width: int,
    height: int,
) -> TripLine:
    """Build and validate a normalised TripLine from two pixel endpoints."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("trip-line name must not be empty")
    if len(pixel_points) != 2:
        raise ValueError(f"trip-line requires exactly 2 points, got {len(pixel_points)}")
    normalised = [normalize_point(x, y, width, height) for x, y in pixel_points]
    return TripLine(name=clean_name, points=normalised, direction=direction.strip())


def format_camera_annotations_yaml(
    zones: Sequence[Zone],
    lines: Sequence[TripLine],
) -> str:
    """Serialise zones and trip-lines into a YAML snippet for cameras.yaml."""
    payload = {
        "zones": [z.model_dump() for z in zones],
        "lines": [line.model_dump() for line in lines],
    }
    return yaml.safe_dump(payload, sort_keys=False, default_flow_style=None)


def update_camera_in_yaml(
    cameras_path: str | Path,
    camera_id: str,
    zones: Sequence[Zone],
    lines: Sequence[TripLine],
    output_path: str | Path | None = None,
) -> Path:
    """Update a single camera's zones and lines inside a cameras.yaml file.

    Validates the resulting CamerasConfig before writing so the file is
    guaranteed to remain loadable by load_cameras_config().
    """
    src_path = Path(cameras_path)
    cfg = load_cameras_config(src_path)

    updated = False
    new_cameras = []
    for cam in cfg.cameras:
        if cam.id == camera_id:
            cam = cam.model_copy(update={"zones": list(zones), "lines": list(lines)})
            updated = True
        new_cameras.append(cam)

    if not updated:
        available = [c.id for c in cfg.cameras]
        raise ValueError(f"camera_id {camera_id!r} not found in {src_path} (found: {available})")

    validated = CamerasConfig(cameras=new_cameras)
    dest_path = Path(output_path) if output_path is not None else src_path
    dest_path.write_text(
        yaml.safe_dump(validated.model_dump(), sort_keys=False, default_flow_style=None)
    )
    return dest_path


def grab_frame(source: str, frame_index: int = 0) -> np.ndarray:
    """Read a single BGR frame from an image file, video file, webcam, or RTSP stream."""
    if frame_index < 0:
        raise ValueError(f"frame_index must be >= 0, got {frame_index}")

    path = Path(source)
    if path.suffix.lower() in _IMAGE_EXTENSIONS:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Could not read image file: {source!r}")
        return img

    video_src = make_video_source(source=source, camera_id="annotator", loop=False)
    with video_src.open() as stream:
        for idx, frame in enumerate(stream):
            if idx == frame_index:
                return frame.image
    raise RuntimeError(f"Could not read frame {frame_index} from source {source!r}")


def draw_annotations(
    image: np.ndarray,
    zones: Sequence[Zone],
    lines: Sequence[TripLine],
    draft_points: Sequence[tuple[int, int]] = (),
    mode: str = "zone",
) -> np.ndarray:
    """Render saved zones, trip-lines, and in-progress draft points onto a frame copy."""
    canvas = image.copy()
    h, w = canvas.shape[:2]

    for zone in zones:
        color = _ZONE_COLORS.get(zone.type, _DEFAULT_ZONE_COLOR)
        pts = np.array([denormalize_point(p, w, h) for p in zone.polygon], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
        label_pos = (int(pts[0][0]), max(18, int(pts[0][1]) - 6))
        cv2.putText(
            canvas,
            f"{zone.name} ({zone.type})",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    for line in lines:
        p1 = denormalize_point(line.points[0], w, h)
        p2 = denormalize_point(line.points[1], w, h)
        cv2.line(canvas, p1, p2, _LINE_COLOR, thickness=2)
        mid = ((p1[0] + p2[0]) // 2, max(18, (p1[1] + p2[1]) // 2 - 6))
        label = f"{line.name} [{line.direction}]" if line.direction else line.name
        cv2.putText(
            canvas,
            label,
            mid,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            _LINE_COLOR,
            2,
            cv2.LINE_AA,
        )

    if draft_points:
        for i, pt in enumerate(draft_points):
            cv2.circle(canvas, pt, 4, _DRAFT_COLOR, -1)
            if i > 0:
                cv2.line(canvas, draft_points[i - 1], pt, _DRAFT_COLOR, 1)
        if mode == "zone" and len(draft_points) >= 3:
            cv2.line(canvas, draft_points[-1], draft_points[0], _DRAFT_COLOR, 1)

    return canvas
