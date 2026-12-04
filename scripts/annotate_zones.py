#!/usr/bin/env python3
"""
annotate_zones.py — Interactive zone & trip-line annotation tool for HomeGuard.

Click polygon vertices or 2-point trip-lines on a camera frame and export
normalised [0, 1] YAML ready for cameras.yaml.

Usage:
    # Annotate from a video/image and print YAML to stdout
    uv run python scripts/annotate_zones.py --source data/videos/front.mp4

    # Annotate an existing camera in cameras.yaml and write back on save
    uv run python scripts/annotate_zones.py \
        --cameras configs/cameras.yaml --camera-id cam_front_door --write

Controls (in OpenCV window):
    Left-click     Add vertex (zone) or endpoint (trip-line)
    z              Switch to zone (polygon) mode
    l              Switch to trip-line (2-point) mode
    Enter / Space  Finish current shape (prompts for name/type in terminal)
    u              Undo last clicked point
    c              Clear current draft points
    s              Save / print YAML
    q / Esc        Quit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from homeguard.core.config import TripLine, Zone
from homeguard.core.loader import load_cameras_config
from homeguard.tools.zone_annotator import (
    build_trip_line,
    build_zone,
    draw_annotations,
    format_camera_annotations_yaml,
    grab_frame,
    update_camera_in_yaml,
)


def _prompt_zone_meta() -> tuple[str, str]:
    name = input("Zone name (e.g. entry_door, wall_top): ").strip()
    zone_type = input("Zone type [door | restricted | public] (default: public): ").strip()
    return name, zone_type or "public"


def _prompt_line_meta() -> tuple[str, str]:
    name = input("Trip-line name (e.g. perimeter, wall_line): ").strip()
    direction = input("Direction (e.g. top_to_bottom, or blank for both): ").strip()
    return name, direction


def _save_output(
    zones: list[Zone],
    lines: list[TripLine],
    cameras_path: Path | None,
    camera_id: str | None,
    write: bool,
    output: Path | None,
) -> None:
    if write and cameras_path is not None and camera_id is not None:
        dest = update_camera_in_yaml(
            cameras_path=cameras_path,
            camera_id=camera_id,
            zones=zones,
            lines=lines,
            output_path=output,
        )
        print(f"\nSaved annotations for '{camera_id}' to {dest}")
        return

    snippet = format_camera_annotations_yaml(zones=zones, lines=lines)
    if output is not None:
        output.write_text(snippet)
        print(f"\nWrote annotations YAML to {output}")
    else:
        print("\n--- Copy into cameras.yaml ---")
        print(snippet)
        print("------------------------------")


def run_annotator(args: argparse.Namespace) -> None:
    zones: list[Zone] = []
    lines: list[TripLine] = []
    source = args.source

    if args.cameras is not None:
        cfg = load_cameras_config(args.cameras)
        cam_id = args.camera_id or cfg.cameras[0].id
        matches = [c for c in cfg.cameras if c.id == cam_id]
        if not matches:
            raise ValueError(f"camera_id {cam_id!r} not found in {args.cameras}")
        cam = matches[0]
        source = source or cam.source
        zones = list(cam.zones)
        lines = list(cam.lines)
        args.camera_id = cam_id

    if not source:
        raise ValueError("Provide --source or --cameras (with a valid camera source)")

    frame = grab_frame(source=source, frame_index=args.frame_index)
    h, w = frame.shape[:2]

    if args.preview_only is not None:
        rendered = draw_annotations(frame, zones=zones, lines=lines)
        cv2.imwrite(str(args.preview_only), rendered)
        print(f"Saved preview image to {args.preview_only}")
        return

    mode = "zone"
    draft_points: list[tuple[int, int]] = []
    win_name = "HomeGuard Zone Annotator"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if mode == "line" and len(draft_points) >= 2:
                return
            draft_points.append((x, y))

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while True:
            canvas = draw_annotations(
                frame, zones=zones, lines=lines, draft_points=draft_points, mode=mode
            )
            status = f"mode={mode.upper()} | pts={len(draft_points)} | z=zone l=line s=save q=quit"
            cv2.putText(
                canvas,
                status,
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), 27):  # q or Esc
                break
            if key == ord("z"):
                mode = "zone"
                draft_points.clear()
            elif key == ord("l"):
                mode = "line"
                draft_points.clear()
            elif key == ord("u") and draft_points:
                draft_points.pop()
            elif key == ord("c"):
                draft_points.clear()
            elif key in (13, 32):  # Enter or Space
                if mode == "zone":
                    if len(draft_points) < 3:
                        print("Need at least 3 points for a zone polygon.")
                        continue
                    name, zone_type = _prompt_zone_meta()
                    if not name:
                        print("Cancelled: empty zone name.")
                        continue
                    zones.append(build_zone(name, zone_type, draft_points, w, h))
                    draft_points.clear()
                    print(f"Added zone '{name}' ({zone_type}).")
                else:
                    if len(draft_points) != 2:
                        print("Need exactly 2 points for a trip-line.")
                        continue
                    name, direction = _prompt_line_meta()
                    if not name:
                        print("Cancelled: empty trip-line name.")
                        continue
                    lines.append(build_trip_line(name, direction, draft_points, w, h))
                    draft_points.clear()
                    print(f"Added trip-line '{name}'.")
            elif key == ord("s"):
                _save_output(
                    zones=zones,
                    lines=lines,
                    cameras_path=args.cameras,
                    camera_id=args.camera_id,
                    write=args.write,
                    output=args.output,
                )
    finally:
        cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HomeGuard interactive zone and trip-line annotation tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=str, default=None, help="Image, video, RTSP, or webcam")
    parser.add_argument("--cameras", type=Path, default=None, help="Path to cameras.yaml")
    parser.add_argument("--camera-id", type=str, default=None, help="Camera ID in cameras.yaml")
    parser.add_argument("--frame-index", type=int, default=0, help="Frame index to grab from video")
    parser.add_argument("--output", type=Path, default=None, help="Output YAML file path")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Update the selected camera directly inside --cameras (or --output)",
    )
    parser.add_argument(
        "--preview-only",
        type=Path,
        default=None,
        help="Render existing zones/lines to an image file without opening a GUI window",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_annotator(_parse_args())
