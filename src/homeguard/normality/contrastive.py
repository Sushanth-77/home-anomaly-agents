"""
Contrastive normality encoder, projection head, and NT-Xent loss.

Design rationale:
- Frozen pretrained backbone (MobileNetV3-Small by default for CPU speed)
  extracts general visual features without fine-tuning on home footage.
- Small 2-layer MLP ContrastiveHead maps backbone features to an L2-normalised
  hypersphere where normal scenes cluster tightly.
- Heavy contrastive training runs on Kaggle/Colab via nt_xent_loss(), then
  only the lightweight head weights are exported to models/ for CPU inference.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


class FrameEncoder(ABC):
    """Abstract feature extractor mapping a BGR frame to a 1-D embedding tensor."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimension of the output feature vector."""
        ...

    @abstractmethod
    def encode(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Return a 1-D float32 tensor of shape (embedding_dim,)."""
        ...


class TorchvisionEncoder(FrameEncoder):
    """Frozen MobileNetV3-Small backbone for CPU-friendly feature extraction."""

    def __init__(self, pretrained: bool = True, input_size: int = 224) -> None:
        from torchvision.models import (  # noqa: PLC0415
            MobileNet_V3_Small_Weights,
            mobilenet_v3_small,
        )

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        # Replace classifier with Identity to get 576-D pooled features
        backbone.classifier = nn.Identity()
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad = False

        self._model = backbone
        self._input_size = input_size
        self._dim = 576

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Preprocess BGR frame and return a frozen 576-D feature vector."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self._input_size, self._input_size))
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        batch = ((tensor - mean) / std).unsqueeze(0)
        with torch.no_grad():
            feat: torch.Tensor = self._model(batch)
        return feat.squeeze(0)


class ContrastiveHead(nn.Module):
    """2-layer MLP projection head outputting L2-normalised embeddings.

    When residual_alpha > 0 and in_dim == out_dim, blends the frozen backbone
    features with the learned MLP delta to preserve cross-domain generalisation.
    """

    def __init__(
        self,
        in_dim: int = 576,
        hidden_dim: int = 256,
        out_dim: int = 128,
        residual_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.residual_alpha = residual_alpha
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project and L2-normalise feature embeddings."""
        projected: torch.Tensor = self.net(x)
        if self.residual_alpha > 0.0 and self.in_dim == self.out_dim:
            base = F.normalize(x, dim=-1)
            return F.normalize(base + self.residual_alpha * projected, dim=-1)
        return F.normalize(projected, dim=-1)


def head_from_checkpoint(ckpt: dict[str, Any]) -> ContrastiveHead:
    """Instantiate and load a ContrastiveHead from a saved checkpoint dict."""
    head = ContrastiveHead(
        in_dim=int(ckpt.get("in_dim", 576)),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        out_dim=int(ckpt.get("out_dim", 128)),
        residual_alpha=float(ckpt.get("residual_alpha", 0.0)),
    )
    head.load_state_dict(ckpt["head_state"])
    head.eval()
    return head


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric NT-Xent (InfoNCE) loss for two augmented views of a batch.

    Args:
        z1: L2-normalised embeddings of view 1, shape (B, D).
        z2: L2-normalised embeddings of view 2, shape (B, D).
        temperature: Softmax temperature scaling.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    batch_size = z1.shape[0]
    if batch_size < 2:
        raise ValueError("nt_xent_loss requires batch_size >= 2")

    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = torch.matmul(z, z.T) / temperature  # (2B, 2B)
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, float("-inf"))

    targets = torch.cat(
        [
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ]
    )
    return F.cross_entropy(sim, targets)
