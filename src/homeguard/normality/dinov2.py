"""Frozen DINOv2 ViT-S/14 global CLS feature encoder.

This module is intentionally standalone and is not yet wired into the
production normality scorer or camera agents. It implements the existing
``FrameEncoder`` interface so it can be integrated cleanly in a later milestone.

Pretrained model details:
- Source: ``torch.hub`` (no extra dependency beyond ``torch``/``torchvision``)
- Repository: ``facebookresearch/dinov2``
- Pinned commit SHA: ``7764ea0f912e53c92e82eb78a2a1631e92725fc8``
- Default hub ref: ``facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8``
- Local offline loading: pass a local cloned directory path as ``repo``
  (automatically uses ``source="local"`` in ``torch.hub.load``)
- Model identifier: ``dinov2_vits14`` (ViT-S/14, patch size 14, 384-D CLS token)
- Cache location: ``torch.hub.get_dir()`` (typically ``~/.cache/torch/hub``)
- Offline behaviour: fails loudly with ``RuntimeError`` if weights are not
  already cached or cannot be loaded. Never falls back to random weights.

Preprocessing (matches official DINOv2 evaluation transforms):
- Input: OpenCV BGR image array of shape ``(H, W, 3)`` with ``H > 0, W > 0``;
  supported dtypes are ``uint8`` (scaled by ``1/255``) and floating-point
  arrays with finite values strictly in ``[0.0, 1.0]``.
- Color conversion: BGR -> RGB via ``cv2.cvtColor``
- Resize: ``(input_size, input_size)`` using bicubic interpolation
  (``cv2.INTER_CUBIC``); default ``input_size = 518`` (37 * 14)
- Normalisation: ImageNet mean ``(0.485, 0.456, 0.406)`` and
  std ``(0.229, 0.224, 0.225)``
- Output: finite float32 CPU tensor of shape ``(384,)`` for ``encode()`` or
  ``(B, 384)`` for ``encode_batch()``
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from homeguard.normality.contrastive import FrameEncoder

DINOV2_COMMIT_SHA = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_REPO = f"facebookresearch/dinov2:{DINOV2_COMMIT_SHA}"
DINOV2_MODEL_NAME = "dinov2_vits14"
DINOV2_PATCH_SIZE = 14
DINOV2_EMBEDDING_DIM = 384
DINOV2_INPUT_SIZE = 518  # 37 * 14 (official DINOv2 default)
DINOV2_INTERPOLATION = "INTER_CUBIC"
SUPPORTED_INTERPOLATIONS: dict[str, int] = {
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_LINEAR": cv2.INTER_LINEAR,
}
DINOV2_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DINOV2_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

ModelLoader = Callable[[str, str], nn.Module]


def _default_dinov2_loader(repo: str, model_name: str) -> nn.Module:
    """Load official pretrained DINOv2 weights via ``torch.hub``."""
    source = "local" if Path(repo).is_dir() else "github"
    model: Any = torch.hub.load(
        repo,
        model_name,
        source=source,
        pretrained=True,
        trust_repo=True,
    )
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"Expected torch.nn.Module from torch.hub.load({repo!r}, {model_name!r}), "
            f"got {type(model).__name__}"
        )
    return model


def _resolve_device(device: str | torch.device) -> torch.device:
    """Validate and normalise the target inference device."""
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {resolved!s} requested, but CUDA is not available.")
    return resolved


class DINOv2Encoder(FrameEncoder):
    """Frozen DINOv2 ViT-S/14 encoder extracting 384-D global CLS embeddings.

    Args:
        device: Inference device (``"cpu"``, ``"cuda"``, or ``torch.device``).
        input_size: Square input resolution (must be positive and divisible by 14).
        repo: ``torch.hub`` repository identifier (can include a pinned ref or
            local path). Defaults to ``"facebookresearch/dinov2"``.
        model_name: Model entry point name. Defaults to ``"dinov2_vits14"``.
        backbone: Optional pre-instantiated ``nn.Module`` (e.g., for unit tests).
        model_loader: Optional callable ``(repo, model_name) -> nn.Module`` used
            instead of ``torch.hub.load`` when ``backbone`` is ``None``.
    """

    def __init__(
        self,
        device: str | torch.device = "cpu",
        input_size: int = DINOV2_INPUT_SIZE,
        interpolation: str = DINOV2_INTERPOLATION,
        repo: str = DINOV2_REPO,
        model_name: str = DINOV2_MODEL_NAME,
        backbone: nn.Module | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if input_size <= 0 or input_size % DINOV2_PATCH_SIZE != 0:
            raise ValueError(
                f"input_size must be positive and divisible by {DINOV2_PATCH_SIZE}, "
                f"got {input_size}"
            )
        if interpolation not in SUPPORTED_INTERPOLATIONS:
            raise ValueError(
                f"Unsupported interpolation {interpolation!r}; "
                f"expected one of {sorted(SUPPORTED_INTERPOLATIONS)}"
            )
        self._device = _resolve_device(device)
        self._input_size = input_size
        self._interpolation = interpolation
        self._cv2_interpolation = SUPPORTED_INTERPOLATIONS[interpolation]
        self._repo = repo
        self._model_name = model_name
        self._embedding_dim = DINOV2_EMBEDDING_DIM

        if backbone is not None:
            model = backbone
        else:
            loader = model_loader or _default_dinov2_loader
            try:
                model = loader(repo, model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load pretrained DINOv2 model '{model_name}' from '{repo}' "
                    f"(hub cache: '{torch.hub.get_dir()}'). "
                    "Ensure weights are cached locally or network access is available. "
                    f"Refusing to fall back to random weights. Original error: {exc}"
                ) from exc

        if not isinstance(model, nn.Module):
            raise TypeError(f"Expected nn.Module backbone, got {type(model).__name__}")

        model.to(self._device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self._model = model
        self._mean = torch.tensor(DINOV2_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(DINOV2_STD, dtype=torch.float32).view(3, 1, 1)

    @property
    def embedding_dim(self) -> int:
        """Dimension of the global CLS output vector (384 for ViT-S/14)."""
        return self._embedding_dim

    @property
    def device(self) -> torch.device:
        """Inference device used by the backbone."""
        return self._device

    @property
    def input_size(self) -> int:
        """Square spatial resolution expected after resizing."""
        return self._input_size

    @property
    def interpolation(self) -> str:
        """OpenCV interpolation mode name used for resizing."""
        return self._interpolation

    @property
    def model_name(self) -> str:
        """Configured pretrained model identifier."""
        return self._model_name

    @property
    def repo(self) -> str:
        """Configured model repository identifier."""
        return self._repo

    def preprocess_frame(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Validate and convert a single BGR frame into a normalised CHW float32 CPU tensor.

        Supported dtypes:
        - ``np.uint8``: scaled by ``1.0 / 255.0``.
        - Floating-point (``float16``, ``float32``, ``float64``, ...): values must
          be finite and within ``[0.0, 1.0]``.
        """
        if not isinstance(frame_bgr, np.ndarray):
            raise ValueError(f"Expected numpy.ndarray BGR frame, got {type(frame_bgr).__name__}")
        if frame_bgr.ndim != 3:
            raise ValueError(f"Expected 3-D BGR frame (H, W, 3), got shape {frame_bgr.shape}")
        height, width, channels = frame_bgr.shape
        if height <= 0 or width <= 0:
            raise ValueError(f"Frame spatial dimensions must be positive, got {frame_bgr.shape}")
        if channels != 3:
            raise ValueError(f"Expected 3-channel BGR frame (H, W, 3), got {channels} channels")

        if frame_bgr.dtype == np.uint8:
            rgb_input = frame_bgr.astype(np.float32) / 255.0
        elif np.issubdtype(frame_bgr.dtype, np.floating):
            rgb_input = frame_bgr.astype(np.float32)
            if not np.all(np.isfinite(rgb_input)):
                raise ValueError("Floating-point input frame contains non-finite values")
            min_val = float(rgb_input.min())
            max_val = float(rgb_input.max())
            if min_val < 0.0 or max_val > 1.0:
                raise ValueError(
                    f"Floating-point input frame values must be in [0.0, 1.0], "
                    f"got range [{min_val:.4f}, {max_val:.4f}]"
                )
        else:
            raise ValueError(
                f"Unsupported input frame dtype {frame_bgr.dtype!r}; "
                "expected uint8 or floating-point in [0.0, 1.0]"
            )

        rgb = cv2.cvtColor(rgb_input, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self._input_size, self._input_size),
            interpolation=self._cv2_interpolation,
        )
        tensor = torch.from_numpy(resized).permute(2, 0, 1).contiguous()
        return (tensor - self._mean) / self._std

    def _extract_cls_features(self, batch: torch.Tensor) -> torch.Tensor:
        """Run frozen eval-mode forward pass and validate (B, 384) finite CLS output."""
        batch_size = int(batch.shape[0])
        with torch.inference_mode():
            raw_out = self._model(batch)

        if isinstance(raw_out, dict):
            if "x_norm_clstoken" not in raw_out:
                raise ValueError("Backbone output dict does not contain 'x_norm_clstoken'")
            features = raw_out["x_norm_clstoken"]
        else:
            features = raw_out

        if not isinstance(features, torch.Tensor):
            raise ValueError(
                f"Expected tensor CLS output from backbone, got {type(features).__name__}"
            )
        if features.ndim != 2 or features.shape[0] != batch_size:
            raise ValueError(
                f"Expected CLS feature tensor of shape ({batch_size}, {self._embedding_dim}), "
                f"got {tuple(features.shape)}"
            )
        if features.shape[1] != self._embedding_dim:
            raise ValueError(
                f"Expected CLS feature dimension {self._embedding_dim}, got {features.shape[1]}"
            )
        out = features.detach().cpu().to(dtype=torch.float32)
        if not torch.isfinite(out).all():
            raise ValueError("DINOv2 encoder produced non-finite feature values")
        return out

    def encode_batch(self, frames_bgr: Sequence[np.ndarray]) -> torch.Tensor:
        """Extract 384-D global CLS features for a non-empty batch of BGR frames.

        Uses ``preprocess_frame()`` for every frame so single-frame and batched
        preprocessing are guaranteed identical.

        Returns:
            Finite float32 CPU tensor of shape ``(B, 384)``.
        """
        if not frames_bgr:
            raise ValueError("frames_bgr batch must not be empty")

        tensors = [self.preprocess_frame(frame) for frame in frames_bgr]
        batch = torch.stack(tensors, dim=0).to(self._device, dtype=torch.float32)
        return self._extract_cls_features(batch)

    def encode(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Extract a single 384-D global CLS feature vector from a BGR frame.

        Returns:
            Finite float32 CPU tensor of shape ``(384,)``.
        """
        return self.encode_batch([frame_bgr]).squeeze(0)
