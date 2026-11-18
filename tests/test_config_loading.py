"""
Tests that load the actual example YAML files and validate them.

Why: Example files are documentation. Without tests, they silently rot
when schema changes are made. These tests catch that immediately.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from homeguard.core.config import CamerasConfig, SystemConfig
from homeguard.core.loader import load_cameras_config, load_system_config

# Resolve paths relative to repo root (not the test file location)
REPO_ROOT = Path(__file__).parent.parent
CAMERAS_EXAMPLE = REPO_ROOT / "configs" / "cameras.example.yaml"
SYSTEM_EXAMPLE = REPO_ROOT / "configs" / "system.example.yaml"


class TestLoadCamerasConfig:
    def test_example_yaml_loads_and_validates(self) -> None:
        """cameras.example.yaml must parse into a valid CamerasConfig."""
        cfg = load_cameras_config(CAMERAS_EXAMPLE)
        assert isinstance(cfg, CamerasConfig)
        assert len(cfg.cameras) >= 1

    def test_example_has_expected_cameras(self) -> None:
        """Spot-check that the example ids match what's documented."""
        cfg = load_cameras_config(CAMERAS_EXAMPLE)
        ids = [c.id for c in cfg.cameras]
        assert "cam_front_door" in ids
        assert "cam_back_door" in ids
        assert "cam_garden" in ids

    def test_example_zones_are_normalised(self) -> None:
        """Every polygon vertex in the example must be in [0, 1]."""
        cfg = load_cameras_config(CAMERAS_EXAMPLE)
        for cam in cfg.cameras:
            for zone in cam.zones:
                for x, y in zone.polygon:
                    assert 0.0 <= x <= 1.0, f"{cam.id}/{zone.name}: x={x} out of range"
                    assert 0.0 <= y <= 1.0, f"{cam.id}/{zone.name}: y={y} out of range"

    def test_example_lines_are_normalised(self) -> None:
        """Every trip-line endpoint in the example must be in [0, 1]."""
        cfg = load_cameras_config(CAMERAS_EXAMPLE)
        for cam in cfg.cameras:
            for line in cam.lines:
                for x, y in line.points:
                    assert 0.0 <= x <= 1.0, f"{cam.id}/{line.name}: x={x} out of range"
                    assert 0.0 <= y <= 1.0, f"{cam.id}/{line.name}: y={y} out of range"

    def test_example_night_hours_valid(self) -> None:
        """NightHours in the example must parse without error."""
        cfg = load_cameras_config(CAMERAS_EXAMPLE)
        for cam in cfg.cameras:
            assert cam.night_hours.start
            assert cam.night_hours.end

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_cameras_config("configs/does_not_exist.yaml")


class TestLoadSystemConfig:
    def test_example_yaml_loads_and_validates(self) -> None:
        """system.example.yaml must parse into a valid SystemConfig."""
        cfg = load_system_config(SYSTEM_EXAMPLE)
        assert isinstance(cfg, SystemConfig)

    def test_example_target_fps(self) -> None:
        cfg = load_system_config(SYSTEM_EXAMPLE)
        assert 1 <= cfg.target_fps <= 30

    def test_example_coordinator_config(self) -> None:
        cfg = load_system_config(SYSTEM_EXAMPLE)
        assert cfg.coordinator.camera_timeout_seconds > 0
        assert cfg.coordinator.incident_link_window_seconds > 0

    def test_example_vlm_disabled_by_default(self) -> None:
        """VLM must be off in the example (privacy default)."""
        cfg = load_system_config(SYSTEM_EXAMPLE)
        assert cfg.vlm.enabled is False

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_system_config("configs/does_not_exist.yaml")
