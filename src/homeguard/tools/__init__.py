"""homeguard.tools — developer and calibration utilities (zone annotator, etc.)."""

from homeguard.tools.zone_annotator import (
    build_trip_line,
    build_zone,
    denormalize_point,
    draw_annotations,
    format_camera_annotations_yaml,
    grab_frame,
    normalize_point,
    update_camera_in_yaml,
)

__all__ = [
    "normalize_point",
    "denormalize_point",
    "build_zone",
    "build_trip_line",
    "format_camera_annotations_yaml",
    "update_camera_in_yaml",
    "grab_frame",
    "draw_annotations",
]
