"""
Time-of-day-conditioned memory bank and calibrated NormalityScorer.

Design rationale:
- Normal appearance at 2 PM differs sharply from 2 AM. Partitioning prototypes
  into day/night buckets (using NightHours) avoids daytime scenes masking night
  anomalies and vice versa.
- Coreset subsampling bounds memory size for fast CPU nearest-neighbor lookup.
- ScoreCalibrator maps raw cosine distance in [0, 2] to a calibrated [0, 1]
  percentile score against normal calibration footage, matching Event.score.
"""

from __future__ import annotations

import copy
import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from homeguard.core.config import NightHours
from homeguard.normality.contrastive import FrameEncoder


@dataclass(frozen=True)
class NormalityResult:
    """Output of NormalityScorer.score_frame()."""

    calibrated_score: float  # [0, 1] percentile against normal calibration data
    raw_distance: float  # 1 - max cosine similarity in [0, 2]
    is_anomaly: bool
    bucket: str  # "day" | "night" (or "all" when time-conditioning is disabled)


class TimeConditionedMemoryBank:
    """Stores L2-normalised normal prototype embeddings partitioned by time bucket."""

    def __init__(self, max_per_bucket: int = 500, use_time_conditioning: bool = True) -> None:
        if max_per_bucket <= 0:
            raise ValueError(f"max_per_bucket must be > 0, got {max_per_bucket}")
        self._max_per_bucket = max_per_bucket
        self._use_time_conditioning = use_time_conditioning
        self._buckets: dict[str, torch.Tensor] = {}

    def bucket_name(self, is_night: bool) -> str:
        """Return the bucket key for the given time-of-day flag."""
        if not self._use_time_conditioning:
            return "all"
        return "night" if is_night else "day"

    def add(self, embeddings: torch.Tensor, is_night: bool = False) -> None:
        """Add L2-normalised embeddings (N, D) or (D,) to the appropriate bucket."""
        if embeddings.ndim == 1:
            embeddings = embeddings.unsqueeze(0)
        normed = F.normalize(embeddings.detach().cpu(), dim=-1)
        key = self.bucket_name(is_night)

        if key in self._buckets:
            combined = torch.cat([self._buckets[key], normed], dim=0)
        else:
            combined = normed

        if combined.shape[0] > self._max_per_bucket:
            step = combined.shape[0] / self._max_per_bucket
            indices = [int(i * step) for i in range(self._max_per_bucket)]
            combined = combined[indices]

        self._buckets[key] = combined

    def distance(self, embedding: torch.Tensor, is_night: bool = False) -> float:
        """Return cosine distance (1 - max_sim) in [0, 2] to nearest normal prototype."""
        key = self.bucket_name(is_night)
        bank = self._buckets.get(key)
        if bank is None or bank.shape[0] == 0:
            # Fallback to any populated bucket if this bucket is empty
            for candidate in self._buckets.values():
                if candidate.shape[0] > 0:
                    bank = candidate
                    break
        if bank is None or bank.shape[0] == 0:
            return 1.0  # neutral distance when uncalibrated

        query = F.normalize(embedding.detach().cpu().view(1, -1), dim=-1)
        sims = torch.matmul(query, bank.T).squeeze(0)
        max_sim = float(sims.max().item())
        return max(0.0, min(2.0, 1.0 - max_sim))

    def size(self, is_night: bool | None = None) -> int:
        """Return number of stored prototypes (total or for a specific bucket)."""
        if is_night is None:
            return sum(t.shape[0] for t in self._buckets.values())
        key = self.bucket_name(is_night)
        return int(self._buckets[key].shape[0]) if key in self._buckets else 0

    def state_dict(self) -> dict[str, object]:
        """Serialisable representation of the memory bank."""
        return {
            "max_per_bucket": self._max_per_bucket,
            "use_time_conditioning": self._use_time_conditioning,
            "buckets": {k: v.clone() for k, v in self._buckets.items()},
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> TimeConditionedMemoryBank:
        """Restore a TimeConditionedMemoryBank from state_dict()."""
        bank = cls(
            max_per_bucket=cast(int, state["max_per_bucket"]),
            use_time_conditioning=bool(state["use_time_conditioning"]),
        )
        raw_buckets: dict[str, torch.Tensor] = state["buckets"]  # type: ignore[assignment]
        bank._buckets = {k: v.clone() for k, v in raw_buckets.items()}
        return bank


class ScoreCalibrator:
    """Maps raw distances to [0, 1] empirical percentiles on normal validation data."""

    def __init__(self, sorted_normal_distances: list[float] | None = None) -> None:
        self._sorted: list[float] = sorted(sorted_normal_distances or [])

    @property
    def is_valid(self) -> bool:
        """True when the calibrator holds at least one finite calibration distance."""
        return bool(self._sorted) and all(math.isfinite(d) for d in self._sorted)

    @property
    def count(self) -> int:
        """Number of stored calibration distances."""
        return len(self._sorted)

    def fit(self, normal_distances: list[float]) -> None:
        """Store sorted finite normal distances from calibration footage."""
        if not normal_distances:
            raise ValueError("normal_distances must not be empty")
        values = [float(d) for d in normal_distances]
        if not all(math.isfinite(d) for d in values):
            raise ValueError("normal_distances must contain only finite values")
        self._sorted = sorted(values)

    def calibrate(self, raw_distance: float) -> float:
        """Return empirical CDF percentile in [0.0, 1.0]."""
        if not self._sorted:
            # Uncalibrated fallback: map [0, 2] linearly into [0, 1]
            return max(0.0, min(1.0, raw_distance * 0.5))
        idx = bisect_left(self._sorted, raw_distance)
        return idx / len(self._sorted)

    def state_dict(self) -> list[float]:
        return list(self._sorted)


class NormalityScorer:
    """End-to-end per-camera normality scorer (encoder + head + memory bank)."""

    def __init__(
        self,
        encoder: FrameEncoder,
        head: nn.Module,
        memory_bank: TimeConditionedMemoryBank,
        calibrator: ScoreCalibrator | None = None,
        night_hours: NightHours | None = None,
        anomaly_threshold: float = 0.95,
        local_utc_offset_minutes: int = 0,
        tile_weight: float = 0.5,
    ) -> None:
        if not 0.0 <= tile_weight <= 1.0:
            raise ValueError(f"tile_weight must be in [0, 1], got {tile_weight}")
        self._encoder = encoder
        self._head: Any = head.eval()
        self._bank = memory_bank
        self._tile_bank = TimeConditionedMemoryBank(
            max_per_bucket=memory_bank._max_per_bucket * 4,
            use_time_conditioning=memory_bank._use_time_conditioning,
        )
        self._tile_weight = tile_weight
        self._calibrator = calibrator or ScoreCalibrator()
        self._night_hours = night_hours or NightHours(start="22:00", end="06:00")
        self._threshold = anomaly_threshold
        self._utc_offset = timedelta(minutes=local_utc_offset_minutes)
        self._metadata: dict[str, Any] = {}

    @property
    def tile_weight(self) -> float:
        return self._tile_weight

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    @property
    def is_memory_bank_valid(self) -> bool:
        """True when the global memory bank contains at least one prototype."""
        return self._bank.size() > 0

    @property
    def is_tile_bank_valid(self) -> bool:
        """True when tile scoring is disabled or the tile memory bank is nonempty."""
        return self._tile_weight <= 0.0 or self._tile_bank.size() > 0

    @property
    def is_calibrator_valid(self) -> bool:
        """True when the score calibrator holds nonempty finite distances."""
        return self._calibrator.is_valid

    @property
    def is_head_metadata_valid(self) -> bool:
        """True unless metadata records a random or invalid ``head_initialized`` value.

        Legacy checkpoints without ``metadata`` or ``head_initialized`` remain allowed.
        """
        if "head_initialized" not in self._metadata:
            return True
        return bool(self._metadata["head_initialized"] == "checkpoint")

    @property
    def is_calibrated(self) -> bool:
        """True only when head metadata, memory bank(s), and score calibrator are all valid."""
        return (
            self.is_head_metadata_valid
            and self.is_memory_bank_valid
            and self.is_tile_bank_valid
            and self.is_calibrator_valid
        )

    @property
    def calibration_status(self) -> dict[str, Any]:
        """Structured runtime status describing whether normality scoring is operational."""
        reasons: list[str] = []
        if not self.is_head_metadata_valid:
            head_init = self._metadata.get("head_initialized")
            if head_init == "random":
                reasons.append(
                    "checkpoint was calibrated with a randomly initialised head "
                    "(head_initialized='random')"
                )
            else:
                reasons.append(
                    f"checkpoint has invalid head_initialized metadata: {head_init!r} "
                    "(expected 'checkpoint')"
                )
        if not self.is_memory_bank_valid:
            reasons.append("global memory bank is empty")
        if not self.is_tile_bank_valid:
            reasons.append("tile memory bank is empty while tile_weight > 0")
        if not self.is_calibrator_valid:
            reasons.append("calibrator distances are missing or non-finite")
        return {
            "calibrated": not reasons,
            "head_metadata_valid": self.is_head_metadata_valid,
            "head_initialized": self._metadata.get("head_initialized"),
            "memory_bank_valid": self.is_memory_bank_valid,
            "tile_bank_valid": self.is_tile_bank_valid,
            "calibrator_valid": self.is_calibrator_valid,
            "global_bank_size": self._bank.size(),
            "tile_bank_size": self._tile_bank.size(),
            "calibrator_count": self._calibrator.count,
            "tile_weight": self._tile_weight,
            "threshold": self._threshold,
            "use_time_conditioning": self._bank._use_time_conditioning,
            "domain": self._metadata.get("domain"),
            "dataset": self._metadata.get("dataset"),
            "reason": "; ".join(reasons) if reasons else None,
        }

    def _is_night(self, now: datetime) -> bool:
        local_time = (now + self._utc_offset).time()
        return self._night_hours.is_night(local_time)

    def embed_frame(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Compute L2-normalised contrastive embedding for a BGR frame."""
        feat = self._encoder.encode(frame_bgr)
        with torch.no_grad():
            emb: torch.Tensor = self._head(feat.unsqueeze(0)).squeeze(0)
        return emb

    def _embed_tiles(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Compute L2-normalised contrastive embeddings (4, D) for 2x2 quadrants."""
        h, w = frame_bgr.shape[:2]
        mh, mw = h // 2, w // 2
        if mh == 0 or mw == 0:
            return self.embed_frame(frame_bgr).unsqueeze(0)
        quadrants = (
            frame_bgr[:mh, :mw],
            frame_bgr[:mh, mw:],
            frame_bgr[mh:, :mw],
            frame_bgr[mh:, mw:],
        )
        feats = torch.stack([self._encoder.encode(q) for q in quadrants], dim=0)
        with torch.no_grad():
            embs: torch.Tensor = self._head(feats)
        return embs

    def _combined_distance(self, frame_bgr: np.ndarray, is_night: bool) -> float:
        emb = self.embed_frame(frame_bgr)
        global_dist = self._bank.distance(emb, is_night=is_night)
        if self._tile_weight <= 0.0:
            return global_dist
        tile_embs = self._embed_tiles(frame_bgr)
        max_tile_dist = max(
            self._tile_bank.distance(tile_embs[i], is_night=is_night)
            for i in range(tile_embs.shape[0])
        )
        return (1.0 - self._tile_weight) * global_dist + self._tile_weight * max_tile_dist

    def fit_memory_and_calibrator(
        self,
        bank_frames: list[tuple[np.ndarray, datetime]],
        cal_frames: list[tuple[np.ndarray, datetime]],
    ) -> tuple[list[float], list[float]]:
        """Populate memory bank(s) from ``bank_frames`` and calibrate on ``cal_frames``.

        Callers performing video-level splits should use this method so frames
        from the same video are never mixed between the two subsets.

        Returns:
            ``(raw_distances, calibrated_scores)`` computed on ``cal_frames``.
        """
        if not bank_frames:
            raise ValueError("bank_frames must not be empty")
        if not cal_frames:
            raise ValueError("cal_frames must not be empty")

        for frame, ts in bank_frames:
            is_night = self._is_night(ts)
            self._bank.add(self.embed_frame(frame), is_night=is_night)
            if self._tile_weight > 0.0:
                self._tile_bank.add(self._embed_tiles(frame), is_night=is_night)

        raw_distances = [
            self._combined_distance(frame, is_night=self._is_night(ts)) for frame, ts in cal_frames
        ]
        self._calibrator.fit(raw_distances)
        calibrated_scores = [self._calibrator.calibrate(d) for d in raw_distances]
        return raw_distances, calibrated_scores

    def fit_normal_frames(
        self,
        frames_with_times: list[tuple[np.ndarray, datetime]],
        calibrate_split: float = 0.2,
    ) -> None:
        """Populate memory bank and fit score calibrator from normal footage.

        Deprecated for multi-video calibration: splits by frame index. Prefer
        ``split_videos()`` + ``fit_memory_and_calibrator()`` to avoid leakage.
        """
        if not frames_with_times:
            raise ValueError("frames_with_times must not be empty")

        split_idx = max(1, int(len(frames_with_times) * (1.0 - calibrate_split)))
        bank_items = frames_with_times[:split_idx]
        cal_items = frames_with_times[split_idx:] or bank_items
        self.fit_memory_and_calibrator(bank_items, cal_items)

    def score_frame(self, frame_bgr: np.ndarray, now: datetime) -> NormalityResult:
        """Score a single BGR frame against the time-conditioned memory bank."""
        is_night = self._is_night(now)
        raw_dist = self._combined_distance(frame_bgr, is_night=is_night)
        calibrated = self._calibrator.calibrate(raw_dist)
        return NormalityResult(
            calibrated_score=round(calibrated, 4),
            raw_distance=round(raw_dist, 4),
            is_anomaly=calibrated >= self._threshold,
            bucket=self._bank.bucket_name(is_night),
        )

    def validate_for_save(self) -> None:
        """Raise ValueError if memory bank(s) or calibrator are invalid."""
        if not self.is_memory_bank_valid:
            raise ValueError("Cannot save checkpoint: global memory bank is empty")
        if not self.is_tile_bank_valid:
            raise ValueError(
                "Cannot save checkpoint: tile memory bank is empty while tile_weight > 0"
            )
        if not self.is_calibrator_valid:
            raise ValueError(
                "Cannot save checkpoint: calibrator distances must be nonempty and finite"
            )

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Validate and save head weights, memory bank, calibrator, and optional metadata."""
        self.validate_for_save()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        merged_meta = dict(self._metadata)
        if metadata:
            merged_meta.update(metadata)
        self._metadata = merged_meta
        payload: dict[str, Any] = {
            "head_state": self._head.state_dict(),
            "bank_state": self._bank.state_dict(),
            "tile_bank_state": self._tile_bank.state_dict(),
            "tile_weight": self._tile_weight,
            "calibrator": self._calibrator.state_dict(),
            "threshold": self._threshold,
            "in_dim": self._head.in_dim,
            "hidden_dim": self._head.hidden_dim,
            "out_dim": self._head.out_dim,
            "residual_alpha": self._head.residual_alpha,
        }
        if merged_meta:
            payload["metadata"] = merged_meta
        torch.save(payload, dest)
        return dest

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        allow_random_head: bool = False,
    ) -> None:
        """Load head weights, memory bank, and calibrator from a checkpoint file.

        Production loading (``allow_random_head=False``) rejects checkpoints with
        invalid non-dict ``metadata``, ``head_initialized='random'``, or any
        non-``'checkpoint'`` ``head_initialized`` value. Legacy checkpoints that
        omit ``metadata`` or ``head_initialized`` remain supported.
        """
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(f"expected dict checkpoint, got {type(ckpt).__name__}")

        if "metadata" in ckpt and ckpt["metadata"] is not None:
            raw_meta = ckpt["metadata"]
            if not isinstance(raw_meta, dict):
                raise ValueError(
                    f"invalid checkpoint metadata: expected dict, got {type(raw_meta).__name__}"
                )
            parsed_meta = dict(raw_meta)
            if "head_initialized" in parsed_meta and not allow_random_head:
                head_init = parsed_meta["head_initialized"]
                if head_init == "random":
                    raise ValueError(
                        "refusing to load checkpoint calibrated with a randomly initialised head "
                        "(head_initialized='random')"
                    )
                if head_init != "checkpoint":
                    raise ValueError(
                        f"invalid head_initialized metadata: {head_init!r} (expected 'checkpoint')"
                    )
        else:
            parsed_meta = {}

        # Prevent cross-backbone loading (e.g., loading a DINOv2 checkpoint into a
        # MobileNet scorer) while keeping legacy checkpoints without encoder_type valid.
        ckpt_encoder_type = parsed_meta.get("encoder_type")
        if ckpt_encoder_type == "dinov2" and not getattr(self, "_expects_dinov2", False):
            raise ValueError(
                "incompatible checkpoint: checkpoint uses encoder_type='dinov2' and cannot "
                "be loaded into a MobileNet/contrastive NormalityScorer"
            )
        ckpt_in_dim = ckpt.get("in_dim")
        if ckpt_in_dim is not None and int(ckpt_in_dim) != self._encoder.embedding_dim:
            raise ValueError(
                f"incompatible checkpoint embedding dimension: checkpoint has "
                f"in_dim={ckpt_in_dim}, but encoder outputs {self._encoder.embedding_dim}"
            )

        # Load and validate everything into temporary objects before mutating self.
        for required_key in ("head_state", "bank_state", "calibrator", "threshold"):
            if required_key not in ckpt:
                raise ValueError(f"invalid checkpoint: missing required key {required_key!r}")

        new_head = copy.deepcopy(self._head)
        new_head.load_state_dict(ckpt["head_state"])
        new_head.eval()

        new_bank = TimeConditionedMemoryBank.from_state_dict(ckpt["bank_state"])

        if "tile_bank_state" in ckpt:
            new_tile_bank = TimeConditionedMemoryBank.from_state_dict(ckpt["tile_bank_state"])
            new_tile_weight = float(ckpt.get("tile_weight", self._tile_weight))
        else:
            new_tile_bank = TimeConditionedMemoryBank(
                max_per_bucket=new_bank._max_per_bucket * 4,
                use_time_conditioning=new_bank._use_time_conditioning,
            )
            new_tile_weight = 0.0

        if not 0.0 <= new_tile_weight <= 1.0:
            raise ValueError(f"tile_weight must be in [0, 1], got {new_tile_weight}")

        new_calibrator = ScoreCalibrator(ckpt["calibrator"])
        new_threshold = float(ckpt["threshold"])
        if not math.isfinite(new_threshold):
            raise ValueError(f"threshold must be finite, got {new_threshold!r}")

        self._head = new_head
        self._bank = new_bank
        self._tile_bank = new_tile_bank
        self._tile_weight = new_tile_weight
        self._calibrator = new_calibrator
        self._threshold = new_threshold
        self._metadata = parsed_meta
