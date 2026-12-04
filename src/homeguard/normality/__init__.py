"""homeguard.normality — contrastive normality model and time-conditioned memory bank."""

from homeguard.normality.contrastive import (
    ContrastiveHead,
    FrameEncoder,
    TorchvisionEncoder,
    nt_xent_loss,
)
from homeguard.normality.memory_bank import (
    NormalityResult,
    NormalityScorer,
    ScoreCalibrator,
    TimeConditionedMemoryBank,
)

__all__ = [
    "ContrastiveHead",
    "FrameEncoder",
    "TorchvisionEncoder",
    "nt_xent_loss",
    "NormalityResult",
    "NormalityScorer",
    "ScoreCalibrator",
    "TimeConditionedMemoryBank",
]
