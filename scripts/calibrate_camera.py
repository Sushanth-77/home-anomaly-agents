#!/usr/bin/env python3
"""
calibrate_camera.py — Fit a per-camera TimeConditionedMemoryBank + ScoreCalibrator.

Loads the shared contrastive_head.pt (trained on Kaggle), reads normal footage
for a single camera, populates its day/night memory bank, freezes the score
calibrator, and saves models/normality/<camera_id>.pt for CPU inference.

Usage:
    # Calibrate using daytime + nighttime normal clips
    uv run python scripts/calibrate_camera.py \
        --cameras configs/cameras.yaml \
        --camera-id cam_front_door \
        --day-videos data/videos/front_day_normal.mp4 \
        --night-videos data/videos/front_night_normal.mp4 \
        --head-ckpt models/encoder/contrastive_head.pt
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from homeguard.core.loader import load_cameras_config
from homeguard.normality import (
    ContrastiveHead,
    NormalityScorer,
    TimeConditionedMemoryBank,
    TorchvisionEncoder,
    head_from_checkpoint,
)

# Fixed UTC reference timestamps inside day (14:00) and night (23:00) windows
_DEFAULT_DAY_TS = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)
_DEFAULT_NIGHT_TS = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)


def _sample_video_frames(
    video_path: Path,
    stride: int,
    max_frames: int,
    timestamp: datetime,
) -> list[tuple[np.ndarray, datetime]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    items: list[tuple[np.ndarray, datetime]] = []
    idx = 0
    try:
        while len(items) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                items.append((bgr, timestamp + timedelta(seconds=len(items))))
            idx += 1
    finally:
        cap.release()
    return items


def calibrate(args: argparse.Namespace) -> Path:
    cfg = load_cameras_config(args.cameras)
    matches = [c for c in cfg.cameras if c.id == args.camera_id]
    if not matches:
        raise ValueError(f"camera_id {args.camera_id!r} not found in {args.cameras}")
    cam = matches[0]

    encoder = TorchvisionEncoder(pretrained=True)
    if args.head_ckpt is not None:
        ckpt = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        head = head_from_checkpoint(ckpt)
        print(f"Loaded contrastive head from {args.head_ckpt}")
    else:
        head = ContrastiveHead()

    bank = TimeConditionedMemoryBank(
        max_per_bucket=args.max_per_bucket,
        use_time_conditioning=not args.no_time_conditioning,
    )
    scorer = NormalityScorer(
        encoder=encoder,
        head=head,
        memory_bank=bank,
        night_hours=cam.night_hours,
        anomaly_threshold=args.threshold,
    )

    samples: list[tuple[np.ndarray, datetime]] = []
    for vp in args.day_videos:
        samples.extend(_sample_video_frames(vp, args.stride, args.max_frames, _DEFAULT_DAY_TS))
    for vp in args.night_videos:
        samples.extend(_sample_video_frames(vp, args.stride, args.max_frames, _DEFAULT_NIGHT_TS))

    if not samples:
        raise ValueError("No frames extracted; provide --day-videos and/or --night-videos")

    scorer.fit_normal_frames(samples, calibrate_split=args.calibrate_split)
    out_path = args.output or (
        Path(__file__).parent.parent / "models" / "normality" / f"{cam.id}.pt"
    )
    saved = scorer.save(out_path)
    print(
        f"Calibrated {cam.id}: total_frames={len(samples)} "
        f"(day={bank.size(False)}, night={bank.size(True)}) -> {saved}"
    )
    return saved


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).parent.parent
    parser = argparse.ArgumentParser(
        description="Calibrate a per-camera HomeGuard NormalityScorer checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cameras", type=Path, default=repo_root / "configs" / "cameras.yaml")
    parser.add_argument("--camera-id", type=str, required=True)
    parser.add_argument("--day-videos", type=Path, nargs="*", default=[])
    parser.add_argument("--night-videos", type=Path, nargs="*", default=[])
    parser.add_argument("--head-ckpt", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--max-per-bucket", type=int, default=500)
    parser.add_argument("--calibrate-split", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument(
        "--no-time-conditioning",
        action="store_true",
        help="Ablation mode: merge day and night into a single bucket",
    )
    return parser.parse_args()


if __name__ == "__main__":
    calibrate(_parse_args())
