"""DINOv2 ViT-S/14 appearance-based normality scorer.

Reuses ``TimeConditionedMemoryBank``, ``ScoreCalibrator``, and
``NormalityScorer`` directly so distance calculation, calibration, persistence,
and runtime status checks share a single implementation.

Design rationale:
- Frozen DINOv2 global CLS features (384-D) are L2-normalised directly without
  a trained contrastive projection head.
- ``tile_weight`` defaults to ``0.0`` (global CLS only) to match the global
  feature design and avoid 5x ViT forward passes per frame on CPU.
- Checkpoints carry and strictly validate canonical encoder, preprocessing,
  memory-bank, and calibration provenance metadata so DINOv2 and MobileNet
  checkpoints cannot be accidentally mixed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from homeguard.core.config import NightHours
from homeguard.normality.dinov2 import (
    DINOV2_COMMIT_SHA,
    DINOV2_EMBEDDING_DIM,
    DINOV2_MEAN,
    DINOV2_MODEL_NAME,
    DINOV2_PATCH_SIZE,
    DINOV2_REPO,
    DINOV2_STD,
    SUPPORTED_INTERPOLATIONS,
    DINOv2Encoder,
)
from homeguard.normality.memory_bank import (
    NormalityScorer,
    ScoreCalibrator,
    TimeConditionedMemoryBank,
)

DINOV2_ENCODER_TYPE = "dinov2"
CALIBRATION_VERSION = "empirical_cdf_v1"

PROTECTED_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {
        "encoder_type",
        "model_name",
        "repo",
        "commit_sha",
        "embedding_dim",
        "input_size",
        "token_selection",
        "preprocessing",
        "memory_bank",
        "calibration_version",
        "head_initialized",
    }
)

_REQUIRED_PREPROCESSING_KEYS: tuple[str, ...] = (
    "color",
    "interpolation",
    "mean",
    "std",
    "uint8_scale",
    "float_range",
)


def inspect_dinov2_checkpoint_config(path: str | Path) -> dict[str, Any]:
    """Validate DINOv2 checkpoint provenance before constructing an encoder.

    Raises ``ValueError`` (or ``FileNotFoundError`` / load error) if any
    required provenance or preprocessing field is missing or incompatible.
    """
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"expected dict checkpoint, got {type(ckpt).__name__}")
    meta = ckpt.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError(
            "incompatible checkpoint: missing 'metadata' dict required for DINOv2 checkpoints"
        )

    for required_key in (
        "encoder_type",
        "model_name",
        "repo",
        "commit_sha",
        "embedding_dim",
        "input_size",
        "preprocessing",
    ):
        if required_key not in meta:
            raise ValueError(
                f"incompatible checkpoint: missing required metadata field {required_key!r}"
            )

    if meta["encoder_type"] != DINOV2_ENCODER_TYPE:
        raise ValueError(
            f"incompatible checkpoint encoder_type={meta['encoder_type']!r} "
            f"(expected {DINOV2_ENCODER_TYPE!r})"
        )
    if meta["model_name"] != DINOV2_MODEL_NAME:
        raise ValueError(
            f"incompatible checkpoint model_name={meta['model_name']!r} "
            f"(expected {DINOV2_MODEL_NAME!r})"
        )
    if meta["repo"] != DINOV2_REPO:
        raise ValueError(
            f"incompatible checkpoint repo={meta['repo']!r} (expected {DINOV2_REPO!r})"
        )
    if meta["commit_sha"] != DINOV2_COMMIT_SHA:
        raise ValueError(
            f"incompatible checkpoint commit_sha={meta['commit_sha']!r} "
            f"(expected {DINOV2_COMMIT_SHA!r})"
        )
    emb_dim = meta["embedding_dim"]
    if not isinstance(emb_dim, int) or isinstance(emb_dim, bool) or emb_dim != DINOV2_EMBEDDING_DIM:
        raise ValueError(
            f"incompatible checkpoint embedding_dim={emb_dim!r} (expected {DINOV2_EMBEDDING_DIM!r})"
        )
    input_size = meta["input_size"]
    if (
        not isinstance(input_size, int)
        or isinstance(input_size, bool)
        or input_size <= 0
        or input_size % DINOV2_PATCH_SIZE != 0
    ):
        raise ValueError(
            f"incompatible checkpoint input_size={input_size!r} "
            f"(must be positive integer divisible by {DINOV2_PATCH_SIZE})"
        )
    if "token_selection" in meta and meta["token_selection"] != "cls":
        raise ValueError(
            f"incompatible checkpoint token_selection={meta['token_selection']!r} (expected 'cls')"
        )

    prep = meta["preprocessing"]
    if not isinstance(prep, dict):
        raise ValueError("incompatible checkpoint: 'preprocessing' metadata must be a dict")
    for key in _REQUIRED_PREPROCESSING_KEYS:
        if key not in prep:
            raise ValueError(f"incompatible checkpoint: missing preprocessing.{key!r} metadata")

    interpolation = prep["interpolation"]
    if not isinstance(interpolation, str) or interpolation not in SUPPORTED_INTERPOLATIONS:
        raise ValueError(
            f"incompatible checkpoint preprocessing.interpolation={interpolation!r} "
            f"(supported: {sorted(SUPPORTED_INTERPOLATIONS)})"
        )
    if prep["color"] != "BGR_to_RGB":
        raise ValueError(
            f"incompatible checkpoint preprocessing.color={prep['color']!r} (expected 'BGR_to_RGB')"
        )
    if prep["mean"] != list(DINOV2_MEAN):
        raise ValueError(
            f"incompatible checkpoint preprocessing.mean={prep['mean']!r} "
            f"(expected {list(DINOV2_MEAN)!r})"
        )
    if prep["std"] != list(DINOV2_STD):
        raise ValueError(
            f"incompatible checkpoint preprocessing.std={prep['std']!r} "
            f"(expected {list(DINOV2_STD)!r})"
        )
    scale = prep["uint8_scale"]
    if (
        not isinstance(scale, int | float)
        or isinstance(scale, bool)
        or not math.isclose(float(scale), 1.0 / 255.0, rel_tol=1e-9)
    ):
        raise ValueError(
            f"incompatible checkpoint preprocessing.uint8_scale={scale!r} "
            f"(expected {1.0 / 255.0!r})"
        )
    if prep["float_range"] != [0.0, 1.0]:
        raise ValueError(
            f"incompatible checkpoint preprocessing.float_range={prep['float_range']!r} "
            "(expected [0.0, 1.0])"
        )

    return {
        "input_size": input_size,
        "interpolation": interpolation,
        "repo": meta["repo"],
        "model_name": meta["model_name"],
        "commit_sha": meta["commit_sha"],
        "embedding_dim": emb_dim,
    }


class _NormalizedIdentityHead(nn.Module):
    """Parameter-free L2-normalisation head for direct DINOv2 CLS scoring."""

    def __init__(self, dim: int = DINOV2_EMBEDDING_DIM) -> None:
        super().__init__()
        self.in_dim = dim
        self.hidden_dim = 0
        self.out_dim = dim
        self.residual_alpha = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)


class DINOv2AppearanceScorer(NormalityScorer):
    """NormalityScorer backed by a frozen ``DINOv2Encoder`` (384-D global CLS)."""

    _expects_dinov2 = True

    def __init__(
        self,
        encoder: DINOv2Encoder,
        memory_bank: TimeConditionedMemoryBank | None = None,
        calibrator: ScoreCalibrator | None = None,
        night_hours: NightHours | None = None,
        anomaly_threshold: float = 0.95,
        local_utc_offset_minutes: int = 0,
        tile_weight: float = 0.0,
    ) -> None:
        bank = memory_bank if memory_bank is not None else TimeConditionedMemoryBank()
        head = _NormalizedIdentityHead(dim=encoder.embedding_dim)
        super().__init__(
            encoder=encoder,
            head=head,
            memory_bank=bank,
            calibrator=calibrator,
            night_hours=night_hours,
            anomaly_threshold=anomaly_threshold,
            local_utc_offset_minutes=local_utc_offset_minutes,
            tile_weight=tile_weight,
        )
        self._dinov2_encoder = encoder
        self._metadata = self.build_provenance_metadata()

    @property
    def encoder(self) -> DINOv2Encoder:
        """Underlying frozen DINOv2 encoder."""
        return self._dinov2_encoder

    def build_provenance_metadata(self) -> dict[str, Any]:
        """Return canonical provenance metadata for checkpoint validation."""
        return {
            "encoder_type": DINOV2_ENCODER_TYPE,
            "model_name": self._dinov2_encoder.model_name,
            "repo": self._dinov2_encoder.repo,
            "commit_sha": DINOV2_COMMIT_SHA,
            "embedding_dim": self._dinov2_encoder.embedding_dim,
            "input_size": self._dinov2_encoder.input_size,
            "token_selection": "cls",
            "preprocessing": {
                "color": "BGR_to_RGB",
                "interpolation": self._dinov2_encoder.interpolation,
                "mean": list(DINOV2_MEAN),
                "std": list(DINOV2_STD),
                "uint8_scale": 1.0 / 255.0,
                "float_range": [0.0, 1.0],
            },
            "memory_bank": {
                "max_per_bucket": self._bank._max_per_bucket,
                "use_time_conditioning": self._bank._use_time_conditioning,
                "tile_weight": self._tile_weight,
            },
            "calibration_version": CALIBRATION_VERSION,
            "head_initialized": "checkpoint",
        }

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save calibrated DINOv2 scorer checkpoint with protected provenance metadata."""
        merged = self.build_provenance_metadata()
        if metadata:
            for key, value in metadata.items():
                if key not in PROTECTED_PROVENANCE_KEYS:
                    merged[key] = value
        return super().save(path, metadata=merged)

    def _validate_dinov2_metadata(self, meta: dict[str, Any], ckpt: dict[str, Any]) -> None:
        """Strictly reject non-DINOv2, incomplete, or mismatched provenance metadata."""
        for required_key in (
            "encoder_type",
            "model_name",
            "repo",
            "commit_sha",
            "embedding_dim",
            "input_size",
            "preprocessing",
            "memory_bank",
            "calibration_version",
        ):
            if required_key not in meta:
                raise ValueError(
                    f"incompatible checkpoint: missing required metadata field {required_key!r}"
                )

        if meta["encoder_type"] != DINOV2_ENCODER_TYPE:
            raise ValueError(
                f"incompatible checkpoint encoder_type={meta['encoder_type']!r} "
                f"(expected {DINOV2_ENCODER_TYPE!r})"
            )
        if meta["model_name"] != self._dinov2_encoder.model_name:
            raise ValueError(
                f"incompatible checkpoint model_name={meta['model_name']!r} "
                f"(expected {self._dinov2_encoder.model_name!r})"
            )
        if meta["repo"] != self._dinov2_encoder.repo:
            raise ValueError(
                f"incompatible checkpoint repo={meta['repo']!r} "
                f"(expected {self._dinov2_encoder.repo!r})"
            )
        if meta["commit_sha"] != DINOV2_COMMIT_SHA:
            raise ValueError(
                f"incompatible checkpoint commit_sha={meta['commit_sha']!r} "
                f"(expected {DINOV2_COMMIT_SHA!r})"
            )
        if meta["embedding_dim"] != self._dinov2_encoder.embedding_dim:
            raise ValueError(
                f"incompatible checkpoint embedding_dim={meta['embedding_dim']!r} "
                f"(expected {self._dinov2_encoder.embedding_dim!r})"
            )
        if meta["input_size"] != self._dinov2_encoder.input_size:
            raise ValueError(
                f"incompatible checkpoint input_size={meta['input_size']!r} "
                f"(expected {self._dinov2_encoder.input_size!r})"
            )
        if "token_selection" in meta and meta["token_selection"] != "cls":
            raise ValueError(
                f"incompatible checkpoint token_selection={meta['token_selection']!r} "
                "(expected 'cls')"
            )
        if meta["calibration_version"] != CALIBRATION_VERSION:
            raise ValueError(
                f"incompatible checkpoint calibration_version={meta['calibration_version']!r} "
                f"(expected {CALIBRATION_VERSION!r})"
            )

        expected_prep = self.build_provenance_metadata()["preprocessing"]
        actual_prep = meta["preprocessing"]
        if not isinstance(actual_prep, dict):
            raise ValueError("incompatible checkpoint: 'preprocessing' metadata must be a dict")
        for key in _REQUIRED_PREPROCESSING_KEYS:
            if key not in actual_prep:
                raise ValueError(f"incompatible checkpoint: missing preprocessing.{key!r} metadata")
            if key == "uint8_scale":
                actual_scale = actual_prep[key]
                if not isinstance(actual_scale, int | float) or isinstance(actual_scale, bool):
                    raise ValueError(
                        f"incompatible checkpoint preprocessing.uint8_scale={actual_scale!r} "
                        f"(expected {expected_prep[key]!r})"
                    )
                if not math.isclose(float(actual_scale), float(expected_prep[key]), rel_tol=1e-9):
                    raise ValueError(
                        f"incompatible checkpoint preprocessing.uint8_scale={actual_scale!r} "
                        f"(expected {expected_prep[key]!r})"
                    )
            elif actual_prep[key] != expected_prep[key]:
                raise ValueError(
                    f"incompatible checkpoint preprocessing.{key}={actual_prep[key]!r} "
                    f"(expected {expected_prep[key]!r})"
                )

        mb_meta = meta["memory_bank"]
        if not isinstance(mb_meta, dict):
            raise ValueError("incompatible checkpoint: 'memory_bank' metadata must be a dict")
        for key in ("max_per_bucket", "use_time_conditioning", "tile_weight"):
            if key not in mb_meta:
                raise ValueError(f"incompatible checkpoint: missing memory_bank.{key!r} metadata")

        max_per_bucket = mb_meta["max_per_bucket"]
        if not isinstance(max_per_bucket, int) or isinstance(max_per_bucket, bool):
            raise ValueError(
                f"incompatible checkpoint: invalid memory_bank.max_per_bucket={max_per_bucket!r}"
            )
        if max_per_bucket <= 0:
            raise ValueError(
                f"incompatible checkpoint: memory_bank.max_per_bucket must be > 0, "
                f"got {max_per_bucket}"
            )
        use_tc = mb_meta["use_time_conditioning"]
        if not isinstance(use_tc, bool):
            raise ValueError(
                "incompatible checkpoint: memory_bank.use_time_conditioning must be a bool"
            )
        tw = mb_meta["tile_weight"]
        if not isinstance(tw, int | float) or isinstance(tw, bool) or not 0.0 <= float(tw) <= 1.0:
            raise ValueError(
                "incompatible checkpoint: memory_bank.tile_weight must be in [0.0, 1.0], "
                f"got {tw!r}"
            )

        # Require and strictly validate bank_state without coercing malformed values.
        if "bank_state" not in ckpt:
            raise ValueError("incompatible checkpoint: missing required 'bank_state'")
        bank_state = ckpt["bank_state"]
        if not isinstance(bank_state, dict):
            raise ValueError(
                f"incompatible checkpoint: 'bank_state' must be a dict, "
                f"got {type(bank_state).__name__}"
            )
        for required_bs_key in ("max_per_bucket", "use_time_conditioning", "buckets"):
            if required_bs_key not in bank_state:
                raise ValueError(f"incompatible checkpoint: missing bank_state.{required_bs_key!r}")
        bs_max_per_bucket = bank_state["max_per_bucket"]
        if (
            not isinstance(bs_max_per_bucket, int)
            or isinstance(bs_max_per_bucket, bool)
            or bs_max_per_bucket <= 0
        ):
            raise ValueError(
                f"incompatible checkpoint: bank_state.max_per_bucket must be a positive int, "
                f"got {bs_max_per_bucket!r}"
            )
        if bs_max_per_bucket != max_per_bucket:
            raise ValueError(
                "incompatible checkpoint: memory_bank.max_per_bucket does not match bank_state"
            )
        bs_use_tc = bank_state["use_time_conditioning"]
        if not isinstance(bs_use_tc, bool):
            raise ValueError(
                "incompatible checkpoint: bank_state.use_time_conditioning must be a bool, "
                f"got {bs_use_tc!r}"
            )
        if bs_use_tc != use_tc:
            raise ValueError(
                "incompatible checkpoint: memory_bank.use_time_conditioning "
                "does not match bank_state"
            )
        buckets = bank_state["buckets"]
        if not isinstance(buckets, dict):
            raise ValueError("incompatible checkpoint: bank_state.buckets must be a dict")
        if not buckets:
            raise ValueError("incompatible checkpoint: bank_state.buckets must not be empty")
        required_buckets = {"day", "night"} if bs_use_tc else {"all"}
        for bucket_name in buckets:
            if bucket_name not in required_buckets:
                raise ValueError(
                    f"incompatible checkpoint: invalid bucket name {bucket_name!r} "
                    f"for use_time_conditioning={bs_use_tc!r} "
                    f"(allowed: {sorted(required_buckets)})"
                )
        missing_buckets = required_buckets - set(buckets.keys())
        if missing_buckets:
            raise ValueError(
                f"incompatible checkpoint: missing required bucket(s) {sorted(missing_buckets)} "
                f"for use_time_conditioning={bs_use_tc!r}"
            )
        for bucket_name, tensor in buckets.items():
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"incompatible checkpoint: bank_state.buckets[{bucket_name!r}] "
                    f"must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.ndim != 2 or tensor.shape[1] != self._dinov2_encoder.embedding_dim:
                raise ValueError(
                    f"incompatible checkpoint: bank_state.buckets[{bucket_name!r}] "
                    f"must have shape (N, {self._dinov2_encoder.embedding_dim}), "
                    f"got {tuple(tensor.shape)}"
                )
            if tensor.shape[0] <= 0:
                raise ValueError(
                    f"incompatible checkpoint: bank_state.buckets[{bucket_name!r}] "
                    "must not be empty"
                )
            if not torch.isfinite(tensor).all():
                raise ValueError(
                    f"incompatible checkpoint: bank_state.buckets[{bucket_name!r}] "
                    "contains non-finite values"
                )

        if "tile_weight" not in ckpt:
            raise ValueError("incompatible checkpoint: missing required 'tile_weight'")
        ckpt_tw = ckpt["tile_weight"]
        if (
            not isinstance(ckpt_tw, int | float)
            or isinstance(ckpt_tw, bool)
            or not math.isclose(float(ckpt_tw), float(tw), rel_tol=1e-9)
        ):
            raise ValueError(
                "incompatible checkpoint: memory_bank.tile_weight does not match checkpoint "
                "tile_weight"
            )

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        allow_random_head: bool = False,
    ) -> None:
        """Load and strictly validate a calibrated DINOv2 checkpoint."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(f"expected dict checkpoint, got {type(ckpt).__name__}")
        raw_meta = ckpt.get("metadata")
        if not isinstance(raw_meta, dict):
            raise ValueError(
                "incompatible checkpoint: missing 'metadata' dict required for DINOv2 checkpoints"
            )
        self._validate_dinov2_metadata(raw_meta, ckpt)
        super().load_checkpoint(path, allow_random_head=allow_random_head)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        encoder: DINOv2Encoder,
        night_hours: NightHours | None = None,
    ) -> DINOv2AppearanceScorer:
        """Instantiate a ``DINOv2AppearanceScorer`` and load a validated checkpoint."""
        scorer = cls(encoder=encoder, night_hours=night_hours)
        scorer.load_checkpoint(path)
        return scorer
