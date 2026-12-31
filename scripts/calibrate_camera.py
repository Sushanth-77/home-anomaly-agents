#!/usr/bin/env python3
"""
calibrate_camera.py — Fit a domain/camera NormalityScorer with video-level splitting.

Separates complete normal videos into disjoint memory-bank and calibration
subsets BEFORE frame extraction to prevent adjacent-frame leakage and stop the
final video from dominating calibration percentiles.

By default (for public datasets such as Avenue, ShanghaiTech, and UCF-Crime):
- Day/night conditioning is DISABLED (all frames use the single "all" bucket).
- One memory bank is built per dataset/camera domain.
- Mixing multiple known dataset domains is rejected unless --allow-mixed-domains is set.

Usage examples:
    # Public dataset baseline (time conditioning disabled by default)
    uv run python scripts/calibrate_camera.py \\
        --domain avenue_baseline \\
        --dataset avenue \\
        --video-dir data/avenue/training_videos \\
        --head-ckpt models/encoder/contrastive_head.pt \\
        --output models/normality/avenue_baseline.pt

    # Explicit video list
    uv run python scripts/calibrate_camera.py \\
        --domain ucf_crime_normal \\
        --dataset ucf-crime \\
        --videos data/ucf/normal_01.mp4 data/ucf/normal_02.mp4 data/ucf/normal_03.mp4 \\
        --head-ckpt models/encoder/contrastive_head.pt \\
        --calibration-fraction 0.25 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from homeguard.core.config import NightHours
from homeguard.core.loader import load_cameras_config
from homeguard.normality import (
    KNOWN_DATASETS,
    CalibrationDiagnostics,
    ContrastiveHead,
    DINOv2AppearanceScorer,
    DINOv2Encoder,
    NormalityScorer,
    TimeConditionedMemoryBank,
    TorchvisionEncoder,
    compute_calibration_diagnostics,
    head_from_checkpoint,
    split_videos,
    validate_single_domain,
)
from homeguard.normality.dinov2 import (
    DINOV2_INPUT_SIZE,
    DINOV2_INTERPOLATION,
    SUPPORTED_INTERPOLATIONS,
)

SUPPORTED_ENCODERS: tuple[str, ...] = ("mobilenet", "dinov2")
SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
DEFAULT_TILE_WEIGHTS: dict[str, float] = {
    "mobilenet": 0.5,
    "dinov2": 0.0,
}

# Neutral monotonic reference timestamp used when time conditioning is disabled.
_NEUTRAL_TS = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
# Explicit reference timestamps used ONLY when --enable-time-conditioning is set.
_DEFAULT_DAY_TS = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)
_DEFAULT_NIGHT_TS = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _is_macos_metadata(path: Path) -> bool:
    """Return True for macOS AppleDouble files or entries under ``__MACOSX``."""
    return "__MACOSX" in path.parts or path.name.startswith("._")


def _collect_videos(video_paths: list[Path], video_dir: Path | None) -> list[Path]:
    """Gather video files from explicit paths and/or a directory."""
    collected = [p for p in video_paths if not _is_macos_metadata(p)]
    if video_dir is not None:
        if not video_dir.is_dir():
            raise FileNotFoundError(f"Video directory not found: {video_dir}")
        dir_videos = sorted(
            p
            for p in video_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in _VIDEO_EXTENSIONS and not _is_macos_metadata(p)
        )
        collected.extend(dir_videos)
    return collected


def _sample_video_frames(
    video_path: Path,
    stride: int,
    max_frames: int,
    timestamp: datetime,
) -> list[tuple[np.ndarray, datetime]]:
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")
    if max_frames <= 0:
        raise ValueError(f"max_frames must be > 0, got {max_frames}")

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


def _extract_group_frames(
    videos: list[Path],
    stride: int,
    max_frames_per_video: int,
    timestamp: datetime,
) -> list[tuple[np.ndarray, datetime]]:
    frames: list[tuple[np.ndarray, datetime]] = []
    for vp in videos:
        extracted = _sample_video_frames(vp, stride, max_frames_per_video, timestamp)
        if not extracted:
            print(f"WARNING: 0 frames extracted from {vp}")
        frames.extend(extracted)
    return frames


def _print_split_summary(
    mem_videos: list[Path],
    cal_videos: list[Path],
    label: str = "all",
) -> None:
    print(f"\n[{label}] Memory-bank videos ({len(mem_videos)}):")
    for vp in mem_videos:
        print(f"  MEM: {vp}")
    print(f"[{label}] Calibration videos ({len(cal_videos)}):")
    for vp in cal_videos:
        print(f"  CAL: {vp}")


def _print_diagnostics(diag: CalibrationDiagnostics) -> None:
    print("\n=== Calibration Diagnostics ===")
    print(f"Encoder:                 {diag.encoder}")
    if diag.device is not None:
        print(f"Device:                  {diag.device}")
    print(f"Domain:                  {diag.domain}")
    print(f"Dataset:                 {diag.dataset or 'unspecified'}")
    print(f"Time conditioning:       {diag.time_conditioning_enabled}")
    print(f"Seed:                    {diag.seed}")
    print(f"Calibration fraction:    {diag.calibration_fraction}")
    print(f"Memory videos:           {diag.memory_video_count}")
    print(f"Calibration videos:      {diag.calibration_video_count}")
    print(f"Memory frames:           {diag.memory_frames}")
    print(f"Calibration frames:      {diag.calibration_frames}")
    print(f"Global bank prototypes:  {diag.global_bank_size}")
    print(f"Tile bank prototypes:    {diag.tile_bank_size} (tile_weight={diag.tile_weight})")
    print(
        f"Raw distance stats:      min={diag.raw_distance_min:.4f}, "
        f"max={diag.raw_distance_max:.4f}, mean={diag.raw_distance_mean:.4f}, "
        f"std={diag.raw_distance_std:.4f}"
    )
    print(
        f"Calibrated score stats:  min={diag.calibrated_score_min:.4f}, "
        f"max={diag.calibrated_score_max:.4f}, mean={diag.calibrated_score_mean:.4f}, "
        f"std={diag.calibrated_score_std:.4f}, p50={diag.calibrated_score_p50:.4f}, "
        f"p95={diag.calibrated_score_p95:.4f}, p99={diag.calibrated_score_p99:.4f}"
    )
    print(f"Threshold:               {diag.threshold}")
    print(f"Memory bank valid:       {diag.memory_bank_valid}")
    print(f"Tile bank valid:         {diag.tile_bank_valid}")
    print(f"Calibrator valid:        {diag.calibrator_valid}")
    print(f"Overall valid:           {diag.is_valid}")


def _load_contrastive_head(
    head_ckpt_path: Path | None,
    *,
    expected_in_dim: int,
    allow_random_head: bool,
) -> tuple[ContrastiveHead, str]:
    """Load and validate a trained ContrastiveHead checkpoint.

    Returns ``(head, head_initialized)`` where ``head_initialized`` is
    ``"checkpoint"`` or ``"random"``.
    """
    if head_ckpt_path is None:
        if not allow_random_head:
            raise ValueError(
                "--head-ckpt is required for calibration. Supply a trained contrastive head "
                "checkpoint, or pass --allow-random-head explicitly for debugging only."
            )
        print(
            "\nWARNING: --allow-random-head set; using randomly initialised ContrastiveHead. "
            "Do NOT use this checkpoint for operational anomaly detection."
        )
        return ContrastiveHead(in_dim=expected_in_dim), "random"

    if not head_ckpt_path.is_file():
        raise FileNotFoundError(f"Contrastive head checkpoint not found: {head_ckpt_path}")

    try:
        raw_ckpt = torch.load(head_ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(
            f"Failed to load contrastive head checkpoint {head_ckpt_path}: {exc}"
        ) from exc

    if not isinstance(raw_ckpt, dict):
        raise ValueError(
            f"Invalid contrastive head checkpoint {head_ckpt_path}: "
            f"expected dict, got {type(raw_ckpt).__name__}"
        )
    if "head_state" not in raw_ckpt:
        raise ValueError(
            f"Incompatible contrastive head checkpoint {head_ckpt_path}: missing 'head_state'"
        )

    try:
        head = head_from_checkpoint(raw_ckpt)
    except Exception as exc:
        raise ValueError(
            f"Incompatible contrastive head checkpoint {head_ckpt_path}: {exc}"
        ) from exc

    if head.in_dim != expected_in_dim:
        raise ValueError(
            f"Incompatible contrastive head checkpoint {head_ckpt_path}: "
            f"expected in_dim={expected_in_dim}, got in_dim={head.in_dim}"
        )

    print(f"\nLoaded contrastive head from {head_ckpt_path}")
    return head, "checkpoint"


def _resolve_device(device_arg: str) -> str:
    """Resolve ``auto`` / ``cpu`` / ``cuda`` into a concrete device string."""
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested via --device cuda, but CUDA is not available."
            )
        return "cuda"
    raise ValueError(f"Unsupported device {device_arg!r}; expected one of {SUPPORTED_DEVICES}")


def _resolve_tile_weight(encoder: str, tile_weight: float | None) -> float:
    """Resolve and validate the effective tile weight for the selected encoder."""
    resolved = DEFAULT_TILE_WEIGHTS[encoder] if tile_weight is None else float(tile_weight)
    if not 0.0 <= resolved <= 1.0:
        raise ValueError(f"tile_weight must be in [0, 1], got {resolved}")
    return resolved


def _validate_encoder_args(args: argparse.Namespace) -> None:
    """Validate encoder-specific CLI arguments and reject incompatible combinations."""
    encoder = str(args.encoder)
    if encoder not in SUPPORTED_ENCODERS:
        raise ValueError(f"Unsupported encoder {encoder!r}; expected one of {SUPPORTED_ENCODERS}")

    if encoder == "dinov2":
        if args.head_ckpt is not None:
            raise ValueError(
                "--head-ckpt is only valid with --encoder mobilenet; "
                "DINOv2 uses frozen pretrained CLS features without a contrastive head."
            )
        if args.allow_random_head:
            raise ValueError(
                "--allow-random-head is a MobileNet-only debugging option and cannot be used "
                "with --encoder dinov2."
            )
    else:
        if args.input_size is not None:
            raise ValueError("--input-size is only supported with --encoder dinov2.")
        if args.interpolation is not None:
            raise ValueError("--interpolation is only supported with --encoder dinov2.")
        if args.head_ckpt is None and not args.allow_random_head:
            raise ValueError(
                "--head-ckpt is required for calibration. Supply a trained contrastive head "
                "checkpoint, or pass --allow-random-head explicitly for debugging only."
            )


def calibrate(args: argparse.Namespace) -> Path:
    domain = args.domain or args.camera_id
    if not domain:
        raise ValueError("Provide --domain (or --camera-id for per-camera calibration).")

    _validate_encoder_args(args)
    encoder_name = str(args.encoder)
    resolved_device = _resolve_device(str(args.device))
    tile_weight = _resolve_tile_weight(encoder_name, args.tile_weight)

    night_hours = NightHours(start="22:00", end="06:00")
    if args.camera_id and args.cameras.exists():
        cfg = load_cameras_config(args.cameras)
        matches = [c for c in cfg.cameras if c.id == args.camera_id]
        if not matches:
            raise ValueError(f"camera_id {args.camera_id!r} not found in {args.cameras}")
        night_hours = matches[0].night_hours

    use_time_conditioning = bool(args.enable_time_conditioning)
    if args.no_time_conditioning:
        use_time_conditioning = False

    if use_time_conditioning:
        if not args.day_videos and not args.night_videos:
            raise ValueError(
                "--enable-time-conditioning requires --day-videos and/or --night-videos."
            )
        all_videos = [*args.day_videos, *args.night_videos]
    else:
        all_videos = _collect_videos(
            [*args.videos, *args.day_videos, *args.night_videos],
            args.video_dir,
        )

    if not all_videos:
        raise ValueError(
            "No videos provided. Pass --video-dir or --videos (or --day-videos / --night-videos)."
        )

    dataset_name = validate_single_domain(
        all_videos,
        explicit_dataset=args.dataset,
        allow_mixed_domains=args.allow_mixed_domains,
    )

    calibration_fraction = args.calibration_fraction
    if args.calibrate_split is not None:
        calibration_fraction = args.calibrate_split

    # Split complete videos BEFORE extracting frames.
    mem_videos: list[Path] = []
    cal_videos: list[Path] = []
    mem_frames: list[tuple[np.ndarray, datetime]] = []
    cal_frames: list[tuple[np.ndarray, datetime]] = []

    if use_time_conditioning:
        for label, group, ts in (
            ("day", list(args.day_videos), _DEFAULT_DAY_TS),
            ("night", list(args.night_videos), _DEFAULT_NIGHT_TS),
        ):
            if not group:
                continue
            g_mem, g_cal = split_videos(
                group,
                calibration_fraction=calibration_fraction,
                seed=args.seed,
            )
            _print_split_summary(g_mem, g_cal, label=label)
            mem_videos.extend(g_mem)
            cal_videos.extend(g_cal)
            mem_frames.extend(
                _extract_group_frames(g_mem, args.stride, args.max_frames_per_video, ts)
            )
            cal_frames.extend(
                _extract_group_frames(g_cal, args.stride, args.max_frames_per_video, ts)
            )
    else:
        mem_videos, cal_videos = split_videos(
            all_videos,
            calibration_fraction=calibration_fraction,
            seed=args.seed,
        )
        _print_split_summary(mem_videos, cal_videos, label="all")
        mem_frames = _extract_group_frames(
            mem_videos, args.stride, args.max_frames_per_video, _NEUTRAL_TS
        )
        cal_frames = _extract_group_frames(
            cal_videos, args.stride, args.max_frames_per_video, _NEUTRAL_TS
        )

    if not mem_frames:
        raise ValueError("No frames extracted from memory-bank videos.")
    if not cal_frames:
        raise ValueError("No frames extracted from calibration videos.")

    bank = TimeConditionedMemoryBank(
        max_per_bucket=args.max_per_bucket,
        use_time_conditioning=use_time_conditioning,
    )
    scorer: NormalityScorer
    head_initialized: str | None = None
    if encoder_name == "dinov2":
        input_size = DINOV2_INPUT_SIZE if args.input_size is None else int(args.input_size)
        interpolation = (
            DINOV2_INTERPOLATION if args.interpolation is None else str(args.interpolation)
        )
        dino_encoder = DINOv2Encoder(
            device=resolved_device,
            input_size=input_size,
            interpolation=interpolation,
        )
        scorer = DINOv2AppearanceScorer(
            encoder=dino_encoder,
            memory_bank=bank,
            night_hours=night_hours,
            anomaly_threshold=args.threshold,
            tile_weight=tile_weight,
        )
    else:
        encoder = TorchvisionEncoder(pretrained=True)
        head, head_initialized = _load_contrastive_head(
            args.head_ckpt,
            expected_in_dim=encoder.embedding_dim,
            allow_random_head=bool(args.allow_random_head),
        )
        scorer = NormalityScorer(
            encoder=encoder,
            head=head,
            memory_bank=bank,
            night_hours=night_hours,
            anomaly_threshold=args.threshold,
            tile_weight=tile_weight,
        )

    raw_distances, calibrated_scores = scorer.fit_memory_and_calibrator(mem_frames, cal_frames)

    diagnostics = compute_calibration_diagnostics(
        domain=domain,
        dataset=dataset_name,
        seed=args.seed,
        calibration_fraction=calibration_fraction,
        time_conditioning_enabled=use_time_conditioning,
        stride=args.stride,
        max_frames_per_video=args.max_frames_per_video,
        memory_videos=mem_videos,
        calibration_videos=cal_videos,
        memory_frames=len(mem_frames),
        calibration_frames=len(cal_frames),
        global_bank_size=scorer._bank.size(),  # noqa: SLF001
        tile_bank_size=scorer._tile_bank.size(),  # noqa: SLF001
        tile_weight=scorer.tile_weight,
        raw_distances=raw_distances,
        calibrated_scores=calibrated_scores,
        threshold=scorer.threshold,
        encoder=encoder_name,
        device=resolved_device,
    )
    _print_diagnostics(diagnostics)

    out_path = args.output or (
        Path(__file__).parent.parent / "models" / "normality" / f"{domain}.pt"
    )
    calibration_config = {
        "encoder": encoder_name,
        "device": resolved_device,
        "seed": args.seed,
        "calibration_fraction": calibration_fraction,
        "stride": args.stride,
        "max_frames_per_video": args.max_frames_per_video,
        "max_per_bucket": args.max_per_bucket,
        "tile_weight": tile_weight,
        "threshold": args.threshold,
        "use_time_conditioning": use_time_conditioning,
        "allow_mixed_domains": bool(args.allow_mixed_domains),
    }
    if encoder_name == "dinov2":
        calibration_config["input_size"] = (
            DINOV2_INPUT_SIZE if args.input_size is None else int(args.input_size)
        )
        calibration_config["interpolation"] = (
            DINOV2_INTERPOLATION if args.interpolation is None else str(args.interpolation)
        )
        # DINOv2AppearanceScorer.save() populates and protects canonical provenance fields.
        metadata: dict[str, object] = {
            "domain": domain,
            "dataset": dataset_name,
            "calibration_config": calibration_config,
            "diagnostics": diagnostics.to_dict(),
        }
    else:
        metadata = {
            "domain": domain,
            "dataset": dataset_name,
            "head_checkpoint": str(args.head_ckpt) if args.head_ckpt else None,
            "head_initialized": head_initialized,
            "calibration_config": calibration_config,
            "diagnostics": diagnostics.to_dict(),
        }

    saved = scorer.save(out_path, metadata=metadata)
    diag_path = args.diagnostics_output or saved.with_suffix(".diagnostics.json")
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.write_text(json.dumps(diagnostics.to_dict(), indent=2), encoding="utf-8")

    print(f"\nSaved calibrated checkpoint -> {saved}")
    print(f"Saved calibration diagnostics -> {diag_path}")
    return saved


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).parent.parent
    parser = argparse.ArgumentParser(
        description="Calibrate a HomeGuard NormalityScorer with video-level splitting",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cameras", type=Path, default=repo_root / "configs" / "cameras.yaml")
    parser.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Optional camera ID (defaults --domain when provided).",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Dataset/camera domain identifier saved in checkpoint metadata.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(KNOWN_DATASETS),
        default=None,
        help="Public dataset name for metadata and single-domain verification.",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        choices=list(SUPPORTED_ENCODERS),
        default="mobilenet",
        help="Feature encoder backbone (default: mobilenet; dinov2 uses frozen ViT-S/14 CLS).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=list(SUPPORTED_DEVICES),
        default="auto",
        help="Inference device for DINOv2 calibration: auto (CUDA if available), cpu, or cuda.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=None,
        help=(
            f"DINOv2 square input resolution (dinov2 only; default: {DINOV2_INPUT_SIZE}, "
            "use 224 for V5.1 reproduction)."
        ),
    )
    parser.add_argument(
        "--interpolation",
        type=str,
        choices=sorted(SUPPORTED_INTERPOLATIONS),
        default=None,
        help=(
            f"DINOv2 resize interpolation mode (dinov2 only; default: {DINOV2_INTERPOLATION}, "
            "use INTER_LINEAR for V5.1 reproduction)."
        ),
    )
    parser.add_argument("--videos", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=None,
        help="Directory to scan recursively for normal calibration videos.",
    )
    parser.add_argument("--day-videos", type=Path, nargs="*", default=[])
    parser.add_argument("--night-videos", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--head-ckpt",
        type=Path,
        default=None,
        help=(
            "Path to trained MobileNet contrastive_head.pt "
            "(mobilenet only; required unless --allow-random-head is set)."
        ),
    )
    parser.add_argument(
        "--allow-random-head",
        action="store_true",
        help=(
            "Explicitly allow calibrating with a randomly initialised MobileNet head "
            "(mobilenet only, debugging only)."
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--diagnostics-output", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument(
        "--max-frames-per-video",
        "--max-frames",
        dest="max_frames_per_video",
        type=int,
        default=600,
    )
    parser.add_argument("--max-per-bucket", type=int, default=500)
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.2,
        help="Fraction of complete videos held out for ScoreCalibrator fitting.",
    )
    parser.add_argument(
        "--calibrate-split",
        type=float,
        default=None,
        help="Alias for --calibration-fraction (backward compatibility).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tile-weight",
        type=float,
        default=None,
        help="Tile distance weight in [0, 1] (default: 0.5 for mobilenet, 0.0 for dinov2).",
    )
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument(
        "--enable-time-conditioning",
        action="store_true",
        help="Enable day/night buckets (requires --day-videos and/or --night-videos).",
    )
    parser.add_argument(
        "--no-time-conditioning",
        action="store_true",
        help="Explicitly disable day/night buckets (already the default).",
    )
    parser.add_argument(
        "--allow-mixed-domains",
        action="store_true",
        help="Allow mixing multiple detected public datasets into one memory bank.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    calibrate(_parse_args())
