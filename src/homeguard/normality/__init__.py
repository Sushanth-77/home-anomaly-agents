"""homeguard.normality — contrastive normality model and time-conditioned memory bank."""

from homeguard.normality.calibration import (
    KNOWN_DATASETS,
    CalibrationDiagnostics,
    compute_calibration_diagnostics,
    detect_dataset_name,
    split_videos,
    validate_single_domain,
)
from homeguard.normality.contrastive import (
    ContrastiveHead,
    FrameEncoder,
    TorchvisionEncoder,
    head_from_checkpoint,
    nt_xent_loss,
)
from homeguard.normality.dinov2 import DINOv2Encoder
from homeguard.normality.dinov2_scorer import (
    CALIBRATION_VERSION,
    DINOv2AppearanceScorer,
    inspect_dinov2_checkpoint_config,
)
from homeguard.normality.memory_bank import (
    NormalityResult,
    NormalityScorer,
    ScoreCalibrator,
    TimeConditionedMemoryBank,
)

__all__ = [
    "CALIBRATION_VERSION",
    "KNOWN_DATASETS",
    "CalibrationDiagnostics",
    "ContrastiveHead",
    "DINOv2AppearanceScorer",
    "DINOv2Encoder",
    "FrameEncoder",
    "TorchvisionEncoder",
    "compute_calibration_diagnostics",
    "detect_dataset_name",
    "head_from_checkpoint",
    "inspect_dinov2_checkpoint_config",
    "nt_xent_loss",
    "split_videos",
    "validate_single_domain",
    "NormalityResult",
    "NormalityScorer",
    "ScoreCalibrator",
    "TimeConditionedMemoryBank",
]
