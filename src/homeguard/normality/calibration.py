"""
Video-level calibration splitting, domain validation, and diagnostics.

Design rationale:
- Splitting frames chronologically inside a concatenated list leaks adjacent
  frames from the same video into both the memory bank and calibration set,
  and lets the final video dominate calibration percentiles.
- Separating complete videos deterministically before frame extraction keeps
  the two subsets independent and reproducible via a fixed random seed.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

KNOWN_DATASETS: tuple[str, ...] = ("avenue", "shanghaitech", "ucf-crime", "custom")


def split_videos(
    videos: Sequence[Path],
    calibration_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Deterministically partition complete video files into memory and calibration sets.

    Args:
        videos: Sequence of video file paths. Must contain at least 2 unique videos.
        calibration_fraction: Target fraction of videos reserved for calibration, in (0, 1).
        seed: Random seed for reproducible video assignment.

    Returns:
        ``(memory_videos, calibration_videos)`` — disjoint, sorted lists of paths.
    """
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(f"calibration_fraction must be in (0, 1), got {calibration_fraction}")

    if not videos:
        raise ValueError("Cannot split an empty video list; provide at least 2 videos")

    # Detect duplicate paths before splitting to prevent silent train/cal leakage.
    resolved_seen: dict[Path, Path] = {}
    unique_videos: list[Path] = []
    for vp in videos:
        resolved = vp.resolve()
        if resolved in resolved_seen:
            raise ValueError(f"Duplicate video path detected (would leak across split): {vp}")
        resolved_seen[resolved] = vp
        unique_videos.append(vp)

    if len(unique_videos) < 2:
        raise ValueError(
            f"Need at least 2 unique videos for a leak-free video-level split, "
            f"got {len(unique_videos)}"
        )

    # Sort before shuffling so the split depends only on the set of videos and seed.
    ordered = sorted(unique_videos, key=lambda p: str(p.resolve()))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n_cal = round(len(ordered) * calibration_fraction)
    n_cal = max(1, min(len(ordered) - 1, n_cal))

    cal_videos = sorted(ordered[:n_cal], key=lambda p: str(p.resolve()))
    mem_videos = sorted(ordered[n_cal:], key=lambda p: str(p.resolve()))
    return mem_videos, cal_videos


def detect_dataset_name(path: Path) -> str | None:
    """Best-effort detection of a known public dataset name from a video path."""
    lower_parts = [part.lower() for part in path.parts]
    joined = "/".join(lower_parts)
    if "shanghaitech" in joined or "shanghai_tech" in joined:
        return "shanghaitech"
    if "ucf" in joined and "crime" in joined:
        return "ucf-crime"
    if "avenue" in joined:
        return "avenue"
    return None


def validate_single_domain(
    videos: Sequence[Path],
    explicit_dataset: str | None = None,
    allow_mixed_domains: bool = False,
) -> str | None:
    """Check that input videos do not accidentally mix or mislabel known dataset domains.

    Returns the detected dataset name (or ``explicit_dataset``) when unambiguous.
    """
    detected = {name for vp in videos if (name := detect_dataset_name(vp)) is not None}
    if len(detected) > 1 and not allow_mixed_domains:
        names = ", ".join(sorted(detected))
        raise ValueError(
            f"Refusing to mix multiple dataset domains ({names}) into a single memory bank. "
            "Calibrate one domain per checkpoint, or pass --allow-mixed-domains explicitly."
        )
    if (
        len(detected) == 1
        and explicit_dataset is not None
        and explicit_dataset != "custom"
        and not allow_mixed_domains
    ):
        detected_name = next(iter(detected))
        if explicit_dataset != detected_name:
            raise ValueError(
                f"Dataset label mismatch: video paths match '{detected_name}' "
                f"but --dataset was set to '{explicit_dataset}'."
            )
    if explicit_dataset is not None:
        return explicit_dataset
    if len(detected) == 1:
        return next(iter(detected))
    return None


@dataclass(frozen=True)
class CalibrationDiagnostics:
    """Summary statistics and validity flags emitted for every calibration run."""

    domain: str
    dataset: str | None
    seed: int
    calibration_fraction: float
    time_conditioning_enabled: bool
    stride: int
    max_frames_per_video: int
    memory_video_count: int
    calibration_video_count: int
    memory_videos: list[str]
    calibration_videos: list[str]
    memory_frames: int
    calibration_frames: int
    global_bank_size: int
    tile_bank_size: int
    tile_weight: float
    raw_distance_min: float
    raw_distance_max: float
    raw_distance_mean: float
    raw_distance_std: float
    calibrated_score_min: float
    calibrated_score_max: float
    calibrated_score_mean: float
    calibrated_score_std: float
    calibrated_score_p50: float
    calibrated_score_p95: float
    calibrated_score_p99: float
    threshold: float
    memory_bank_valid: bool
    tile_bank_valid: bool
    calibrator_valid: bool
    is_valid: bool
    encoder: str = "mobilenet"
    device: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict representation."""
        return asdict(self)


def compute_calibration_diagnostics(
    *,
    domain: str,
    dataset: str | None,
    seed: int,
    calibration_fraction: float,
    time_conditioning_enabled: bool,
    stride: int,
    max_frames_per_video: int,
    memory_videos: Sequence[Path],
    calibration_videos: Sequence[Path],
    memory_frames: int,
    calibration_frames: int,
    global_bank_size: int,
    tile_bank_size: int,
    tile_weight: float,
    raw_distances: Sequence[float],
    calibrated_scores: Sequence[float],
    threshold: float,
    encoder: str = "mobilenet",
    device: str | None = None,
) -> CalibrationDiagnostics:
    """Compute distribution statistics and validity flags for a calibration run."""
    raw_arr = np.asarray(raw_distances, dtype=np.float64)
    cal_arr = np.asarray(calibrated_scores, dtype=np.float64)

    calibrator_valid = (
        raw_arr.size > 0
        and bool(np.all(np.isfinite(raw_arr)))
        and cal_arr.size > 0
        and bool(np.all(np.isfinite(cal_arr)))
    )
    memory_bank_valid = global_bank_size > 0
    tile_bank_valid = tile_weight <= 0.0 or tile_bank_size > 0
    is_valid = memory_bank_valid and tile_bank_valid and calibrator_valid

    def _safe_stat(arr: np.ndarray, fn: Any) -> float:
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return math.nan
        return float(fn(arr))

    return CalibrationDiagnostics(
        domain=domain,
        dataset=dataset,
        seed=seed,
        calibration_fraction=calibration_fraction,
        time_conditioning_enabled=time_conditioning_enabled,
        stride=stride,
        max_frames_per_video=max_frames_per_video,
        memory_video_count=len(memory_videos),
        calibration_video_count=len(calibration_videos),
        memory_videos=[str(p) for p in memory_videos],
        calibration_videos=[str(p) for p in calibration_videos],
        memory_frames=memory_frames,
        calibration_frames=calibration_frames,
        global_bank_size=global_bank_size,
        tile_bank_size=tile_bank_size,
        tile_weight=tile_weight,
        raw_distance_min=_safe_stat(raw_arr, np.min),
        raw_distance_max=_safe_stat(raw_arr, np.max),
        raw_distance_mean=_safe_stat(raw_arr, np.mean),
        raw_distance_std=_safe_stat(raw_arr, np.std),
        calibrated_score_min=_safe_stat(cal_arr, np.min),
        calibrated_score_max=_safe_stat(cal_arr, np.max),
        calibrated_score_mean=_safe_stat(cal_arr, np.mean),
        calibrated_score_std=_safe_stat(cal_arr, np.std),
        calibrated_score_p50=_safe_stat(cal_arr, lambda a: np.percentile(a, 50)),
        calibrated_score_p95=_safe_stat(cal_arr, lambda a: np.percentile(a, 95)),
        calibrated_score_p99=_safe_stat(cal_arr, lambda a: np.percentile(a, 99)),
        threshold=threshold,
        memory_bank_valid=memory_bank_valid,
        tile_bank_valid=tile_bank_valid,
        calibrator_valid=calibrator_valid,
        is_valid=is_valid,
        encoder=encoder,
        device=device,
    )
