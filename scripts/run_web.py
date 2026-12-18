#!/usr/bin/env python3
"""Launch the HomeGuard live camera & video upload web dashboard."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from homeguard.core.loader import load_cameras_config, load_system_config
from homeguard.web import WebRuntimeManager, create_app


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HomeGuard web dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--cameras",
        type=Path,
        default=None,
        help="Optional cameras.yaml to auto-start on boot",
    )
    parser.add_argument(
        "--system",
        type=Path,
        default=Path("configs/system.example.yaml"),
        help="System config YAML (default: configs/system.example.yaml)",
    )
    parser.add_argument(
        "--normality-ckpt",
        type=Path,
        default=Path("models/encoder/contrastive_head.pt"),
        help="Contrastive head or calibrated camera checkpoint",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    sys_cfg = load_system_config(args.system) if args.system.exists() else None
    initial_cameras = load_cameras_config(args.cameras).cameras if args.cameras else []
    manager = WebRuntimeManager(
        normality_ckpt=args.normality_ckpt,
        target_fps=max(15, sys_cfg.target_fps) if sys_cfg else 15,
        coordinator_config=sys_cfg.coordinator if sys_cfg else None,
    )
    app = create_app(manager=manager, initial_cameras=initial_cameras)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
