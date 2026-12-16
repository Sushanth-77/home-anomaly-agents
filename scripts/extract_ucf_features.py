"""Extract compact 576-D MobileNetV3-Small feature pairs from local UCF-Crime normal videos.

Streams selected ``.mp4`` files one at a time from ``Training-Normal-Videos-Part-1.zip``
(or a local directory) without unpacking the full 35 GB archive, and saves float16
contrastive feature pairs ``(v1, v2, va, scenes)`` to a small ``.pt`` file (~30-50 MB)
ready to upload to Google Drive / Kaggle.
"""

from __future__ import annotations

import argparse
import logging
import random
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import v2

logger = logging.getLogger("homeguard.extract_ucf_features")

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def _build_backbone(device: torch.device) -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier = nn.Identity()  # type: ignore[assignment]
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _cutpaste_rgb(img: Image.Image, rng: random.Random) -> Image.Image:
    """Paste a random rectangular patch elsewhere to synthesize a local anomaly."""
    arr = np.array(img, copy=True)
    h, w, _ = arr.shape
    ph = max(16, int(h * rng.uniform(0.10, 0.25)))
    pw = max(16, int(w * rng.uniform(0.10, 0.25)))
    sy, sx = rng.randint(0, h - ph), rng.randint(0, w - pw)
    dy, dx = rng.randint(0, h - ph), rng.randint(0, w - pw)
    arr[dy : dy + ph, dx : dx + pw] = arr[sy : sy + ph, sx : sx + pw]
    return Image.fromarray(arr)


@torch.no_grad()
def _extract_video_features(
    video_path: Path,
    backbone: nn.Module,
    aug_tf: v2.Compose,
    clean_tf: v2.Compose,
    device: torch.device,
    stride: int,
    max_frames: int,
    batch_size: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Could not open video %s; skipping", video_path.name)
        return None

    v1_imgs: list[torch.Tensor] = []
    v2_imgs: list[torch.Tensor] = []
    va_imgs: list[torch.Tensor] = []

    frame_idx = 0
    try:
        while len(v1_imgs) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                v1_imgs.append(aug_tf(pil))
                v2_imgs.append(aug_tf(pil))
                va_imgs.append(clean_tf(_cutpaste_rgb(pil, rng)))
            frame_idx += 1
    finally:
        cap.release()

    if not v1_imgs:
        return None

    def _encode(tensors: list[torch.Tensor]) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i : i + batch_size]).to(device)
            outs.append(backbone(batch).cpu().half())
        return torch.cat(outs, dim=0)

    return _encode(v1_imgs), _encode(v2_imgs), _encode(va_imgs)


def _iter_video_paths(
    zip_path: Path | None,
    dir_path: Path | None,
    num_videos: int,
    rng: random.Random,
) -> list[tuple[str, str | Path]]:
    if zip_path is not None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = sorted(
                m for m in zf.namelist() if m.lower().endswith(".mp4") and not m.startswith("__")
            )
        if not members:
            raise RuntimeError(f"No .mp4 files found inside {zip_path}")
        chosen = rng.sample(members, min(num_videos, len(members)))
        return [(Path(m).name, m) for m in sorted(chosen)]

    assert dir_path is not None
    files = sorted(dir_path.rglob("*.mp4"))
    if not files:
        raise RuntimeError(f"No .mp4 files found under {dir_path}")
    chosen_files = rng.sample(files, min(num_videos, len(files)))
    return [(p.name, p) for p in sorted(chosen_files)]


def extract_features(
    zip_path: Path | None,
    dir_path: Path | None,
    output_path: Path,
    num_videos: int = 80,
    stride: int = 15,
    max_frames_per_video: int = 150,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, torch.Tensor | int]:
    """Extract and save compact float16 feature pairs from normal videos."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    backbone = _build_backbone(device)

    clean_tf = v2.Compose(
        [
            v2.Resize((224, 224), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=_MEAN, std=_STD),
        ]
    )
    aug_tf = v2.Compose(
        [
            v2.RandomResizedCrop((224, 224), scale=(0.8, 1.0), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=_MEAN, std=_STD),
        ]
    )

    items = _iter_video_paths(zip_path, dir_path, num_videos, rng)
    logger.info("Selected %d videos for feature extraction", len(items))

    all_v1: list[torch.Tensor] = []
    all_v2: list[torch.Tensor] = []
    all_va: list[torch.Tensor] = []
    all_scenes: list[torch.Tensor] = []

    zf = zipfile.ZipFile(zip_path, "r") if zip_path is not None else None
    try:
        for idx, (name, ref) in enumerate(items):
            scene_id = 1000 + idx
            if zf is not None:
                assert isinstance(ref, str)
                with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
                    with zf.open(ref) as src:
                        while chunk := src.read(4 * 1024 * 1024):
                            tmp.write(chunk)
                    tmp.flush()
                    res = _extract_video_features(
                        Path(tmp.name),
                        backbone,
                        aug_tf,
                        clean_tf,
                        device,
                        stride,
                        max_frames_per_video,
                        batch_size,
                        rng,
                    )
            else:
                assert isinstance(ref, Path)
                res = _extract_video_features(
                    ref,
                    backbone,
                    aug_tf,
                    clean_tf,
                    device,
                    stride,
                    max_frames_per_video,
                    batch_size,
                    rng,
                )

            if res is None:
                continue
            v1, v2_t, va = res
            all_v1.append(v1)
            all_v2.append(v2_t)
            all_va.append(va)
            all_scenes.append(torch.full((v1.shape[0],), scene_id, dtype=torch.long))
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                logger.info("[%d/%d] %s -> %d pairs", idx + 1, len(items), name, v1.shape[0])
    finally:
        if zf is not None:
            zf.close()

    if not all_v1:
        raise RuntimeError("No features extracted from any video")

    payload: dict[str, torch.Tensor | int] = {
        "v1": torch.cat(all_v1, dim=0),
        "v2": torch.cat(all_v2, dim=0),
        "va": torch.cat(all_va, dim=0),
        "scenes": torch.cat(all_scenes, dim=0),
        "num_videos": len(all_v1),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    v1_tensor = payload["v1"]
    assert isinstance(v1_tensor, torch.Tensor)
    logger.info(
        "Saved %d feature pairs from %d videos to %s (%.1f MB)",
        v1_tensor.shape[0],
        len(all_v1),
        output_path,
        size_mb,
    )
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract compact 576-D MobileNetV3-Small features from UCF normal videos."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path, help="Path to Training-Normal-Videos-Part-1.zip")
    src.add_argument("--dir", type=Path, help="Path to directory containing normal .mp4 videos")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/ucf_normal_features.pt"),
        help="Output .pt file path (default: data/ucf_normal_features.pt)",
    )
    parser.add_argument("--num-videos", type=int, default=80, help="Videos to sample (default: 80)")
    parser.add_argument("--stride", type=int, default=15, help="Frame stride (default: 15)")
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=150,
        help="Max sampled frames per video (default: 150)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="CPU batch size (default: 32)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    extract_features(
        zip_path=args.zip,
        dir_path=args.dir,
        output_path=args.output,
        num_videos=args.num_videos,
        stride=args.stride,
        max_frames_per_video=args.max_frames_per_video,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
