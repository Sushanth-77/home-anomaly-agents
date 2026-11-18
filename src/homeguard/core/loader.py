"""
YAML config file loaders for HomeGuard.

This is the only module that imports PyYAML. Agents receive typed pydantic
models — not raw dicts — so YAML errors are caught at startup with clear
messages, not mid-run with KeyErrors.

Usage:
    cameras = load_cameras_config("configs/cameras.yaml")
    system  = load_system_config("configs/system.yaml")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from homeguard.core.config import CamerasConfig, SystemConfig


def load_cameras_config(path: str | Path) -> CamerasConfig:
    """Read cameras.yaml and validate it into a CamerasConfig.

    The YAML must have a top-level 'cameras' key containing a list.
    Raises pydantic.ValidationError with field-level messages on bad config.
    Raises FileNotFoundError if the path does not exist.
    """
    data = _read_yaml(path)
    return CamerasConfig.model_validate(data)


def load_system_config(path: str | Path) -> SystemConfig:
    """Read system.yaml and validate it into a SystemConfig.

    The YAML is a flat mapping of SystemConfig fields (target_fps, coordinator,
    vlm, etc.) — no top-level 'system' wrapper key.
    Raises pydantic.ValidationError with field-level messages on bad config.
    Raises FileNotFoundError if the path does not exist.
    """
    data = _read_yaml(path)
    return SystemConfig.model_validate(data)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return the parsed dict. Raises on bad YAML or missing file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as fh:
        result: dict[str, Any] = yaml.safe_load(fh)
        return result
