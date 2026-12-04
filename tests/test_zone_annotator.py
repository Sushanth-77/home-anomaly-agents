"""Unit tests for the zone and trip-line annotation helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import yaml

from homeguard.core.loader import load_cameras_config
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


class TestPointNormalization:
    def test_normalize_center(self) -> None:
        assert normalize_point(320, 240, width=640, height=480) == [0.5, 0.5]

    def test_normalize_clamps_out_of_bounds(self) -> None:
        assert normalize_point(-10, 999, width=640, height=480) == [0.0, 1.0]

    def test_normalize_invalid_dimensions_raises(self) -> None:
        with pytest.raises(ValueError):
            normalize_point(10, 10, width=0, height=480)

    def test_denormalize_roundtrip(self) -> None:
        pt = normalize_point(160, 120, width=640, height=480)
        assert denormalize_point(pt, width=640, height=480) == (160, 120)

    def test_denormalize_clamps_to_frame(self) -> None:
        assert denormalize_point([1.0, 1.0], width=640, height=480) == (639, 479)


class TestBuilders:
    def test_build_zone_normalizes_and_validates(self) -> None:
        zone = build_zone(
            name="entry_door",
            zone_type="door",
            pixel_points=[(100, 100), (300, 100), (300, 300), (100, 300)],
            width=1000,
            height=500,
        )
        assert zone.name == "entry_door"
        assert zone.type == "door"
        assert zone.polygon == [[0.1, 0.2], [0.3, 0.2], [0.3, 0.6], [0.1, 0.6]]

    def test_build_zone_requires_three_points(self) -> None:
        with pytest.raises(ValueError):
            build_zone("bad", "public", [(0, 0), (10, 10)], width=100, height=100)

    def test_build_zone_rejects_empty_name(self) -> None:
        with pytest.raises(ValueError):
            build_zone("   ", "public", [(0, 0), (10, 0), (10, 10)], width=100, height=100)

    def test_build_trip_line(self) -> None:
        line = build_trip_line(
            name="perimeter",
            direction="top_to_bottom",
            pixel_points=[(0, 240), (640, 240)],
            width=640,
            height=480,
        )
        assert line.name == "perimeter"
        assert line.direction == "top_to_bottom"
        assert line.points == [[0.0, 0.5], [1.0, 0.5]]

    def test_build_trip_line_requires_two_points(self) -> None:
        with pytest.raises(ValueError):
            build_trip_line("bad", "", [(0, 0)], width=100, height=100)


class TestYamlExportAndUpdate:
    def test_format_camera_annotations_yaml(self) -> None:
        zone = build_zone("z1", "restricted", [(0, 0), (50, 0), (50, 50)], 100, 100)
        line = build_trip_line("l1", "left_to_right", [(50, 0), (50, 100)], 100, 100)
        text = format_camera_annotations_yaml([zone], [line])
        parsed = yaml.safe_load(text)
        assert parsed["zones"][0]["name"] == "z1"
        assert parsed["lines"][0]["name"] == "l1"

    def test_update_camera_in_yaml_roundtrip(self, tmp_path: Path) -> None:
        cam_file = tmp_path / "cameras.yaml"
        cam_file.write_text(
            yaml.safe_dump(
                {
                    "cameras": [
                        {"id": "cam_01", "source": "0", "location": "Gate"},
                        {"id": "cam_02", "source": "1", "location": "Garden"},
                    ]
                }
            )
        )
        zone = build_zone("gate_zone", "door", [(10, 10), (90, 10), (90, 90)], 100, 100)
        line = build_trip_line("gate_line", "top_to_bottom", [(0, 50), (100, 50)], 100, 100)

        out = update_camera_in_yaml(cam_file, "cam_01", [zone], [line])
        assert out == cam_file

        reloaded = load_cameras_config(cam_file)
        assert reloaded.cameras[0].zones[0].name == "gate_zone"
        assert reloaded.cameras[0].lines[0].name == "gate_line"
        assert reloaded.cameras[1].zones == []

    def test_update_missing_camera_raises(self, tmp_path: Path) -> None:
        cam_file = tmp_path / "cameras.yaml"
        cam_file.write_text(yaml.safe_dump({"cameras": [{"id": "cam_01", "source": "0"}]}))
        with pytest.raises(ValueError, match="cam_99"):
            update_camera_in_yaml(cam_file, "cam_99", [], [])


class TestFrameAndDrawing:
    def test_grab_frame_from_image(self, tmp_path: Path) -> None:
        img_path = tmp_path / "frame.png"
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :] = (10, 20, 30)
        cv2.imwrite(str(img_path), img)

        loaded = grab_frame(str(img_path))
        assert loaded.shape == (120, 160, 3)

    def test_grab_frame_from_video_source(self) -> None:
        fake_frame = MagicMock(image=np.zeros((240, 320, 3), dtype=np.uint8))
        fake_src = MagicMock()
        fake_src.open.return_value.__enter__.return_value = iter([fake_frame])

        with patch("homeguard.tools.zone_annotator.make_video_source", return_value=fake_src):
            loaded = grab_frame("data/videos/test.mp4", frame_index=0)
        assert loaded.shape == (240, 320, 3)

    def test_draw_annotations_does_not_mutate_input(self) -> None:
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        zone = build_zone("door", "door", [(20, 20), (100, 20), (100, 100)], 200, 200)
        line = build_trip_line("line", "top_to_bottom", [(0, 100), (200, 100)], 200, 200)

        out = draw_annotations(img, [zone], [line], draft_points=[(10, 10), (50, 50)])
        assert out.shape == img.shape
        assert np.all(img == 0)
        assert np.any(out != 0)
