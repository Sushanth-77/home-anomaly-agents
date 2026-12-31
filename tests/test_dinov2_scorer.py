"""Tests for DINOv2AppearanceScorer, checkpoint provenance, and runtime selection.

All tests use mocked/dummy backbones and never download pretrained weights or
require CUDA.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from homeguard.agents.perception_camera import PerceptionCameraAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig, NightHours
from homeguard.core.schemas import Envelope, EventType
from homeguard.normality import (
    CALIBRATION_VERSION,
    ContrastiveHead,
    DINOv2AppearanceScorer,
    DINOv2Encoder,
    FrameEncoder,
    NormalityScorer,
    TimeConditionedMemoryBank,
)
from homeguard.normality.dinov2 import (
    DINOV2_COMMIT_SHA,
    DINOV2_EMBEDDING_DIM,
    DINOV2_MEAN,
    DINOV2_MODEL_NAME,
    DINOV2_REPO,
    DINOV2_STD,
)
from homeguard.normality.dinov2_scorer import (
    PROTECTED_PROVENANCE_KEYS,
    _NormalizedIdentityHead,
)
from homeguard.perception.pipeline import PerceptionPipeline
from homeguard.video.source import Frame
from homeguard.web.manager import WebRuntimeManager

DAY = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)
NIGHT = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)


class _ColorDINOv2Backbone(nn.Module):
    """Deterministic stub encoding mean RGB colour into a 384-D CLS vector."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means = x.mean(dim=(2, 3))  # (B, 3)
        out = torch.zeros((x.shape[0], DINOV2_EMBEDDING_DIM), dtype=torch.float32, device=x.device)
        out[:, :3] = means
        out[:, 3] = 1.0  # ensure non-zero norm
        return out


class _DummyMobileNetEncoder(FrameEncoder):
    """Minimal 576-D encoder matching MobileNetV3-Small output dimension."""

    @property
    def embedding_dim(self) -> int:
        return 576

    def encode(self, frame_bgr: np.ndarray) -> torch.Tensor:
        vec = torch.zeros(576, dtype=torch.float32)
        vec[0] = float(frame_bgr.mean()) / 255.0
        vec[1] = 1.0
        return vec


def _make_dinov2_encoder(input_size: int = 224) -> DINOv2Encoder:
    return DINOv2Encoder(
        device="cpu",
        input_size=input_size,
        backbone=_ColorDINOv2Backbone(),
    )


def _fit_scorer(scorer: DINOv2AppearanceScorer) -> tuple[np.ndarray, np.ndarray]:
    normal_frame = np.full((32, 32, 3), 25, dtype=np.uint8)
    bank_frames = [(normal_frame, DAY) for _ in range(3)] + [
        (normal_frame, NIGHT) for _ in range(3)
    ]
    cal_frames = [(normal_frame, DAY) for _ in range(2)] + [(normal_frame, NIGHT) for _ in range(2)]
    scorer.fit_memory_and_calibrator(bank_frames, cal_frames)
    anomalous_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    anomalous_frame[:, :, 2] = 255  # bright red
    return normal_frame, anomalous_frame


class TestDINOv2AppearanceScorer:
    def test_construction_embedding_dim_and_default_global_mode(self) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(encoder=encoder)

        assert isinstance(scorer, NormalityScorer)
        assert scorer.encoder is encoder
        assert scorer.encoder.embedding_dim == 384
        assert scorer.tile_weight == 0.0
        assert not scorer.is_calibrated

    def test_memory_bank_calibration_and_scoring_normal_vs_anomalous(self) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(
            encoder=encoder,
            memory_bank=TimeConditionedMemoryBank(max_per_bucket=20, use_time_conditioning=True),
            night_hours=NightHours(start="22:00", end="06:00"),
            anomaly_threshold=0.9,
        )
        normal_frame, anomalous_frame = _fit_scorer(scorer)

        assert scorer.is_calibrated
        assert scorer.calibration_status["global_bank_size"] == 6
        assert scorer.calibration_status["calibrator_count"] == 4

        normal_res = scorer.score_frame(normal_frame, DAY)
        anom_res = scorer.score_frame(anomalous_frame, DAY)

        assert not normal_res.is_anomaly
        assert normal_res.bucket == "day"
        assert anom_res.raw_distance > normal_res.raw_distance
        assert anom_res.calibrated_score >= normal_res.calibrated_score

    def test_checkpoint_roundtrip_and_provenance_metadata(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder(input_size=224)
        scorer = DINOv2AppearanceScorer(encoder=encoder, anomaly_threshold=0.9)
        _, anomalous_frame = _fit_scorer(scorer)
        expected = scorer.score_frame(anomalous_frame, DAY)

        ckpt_path = scorer.save(tmp_path / "dinov2_cam.pt", metadata={"domain": "test_cam"})
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = raw_ckpt["metadata"]

        assert meta["encoder_type"] == "dinov2"
        assert meta["model_name"] == DINOV2_MODEL_NAME
        assert meta["repo"] == DINOV2_REPO
        assert meta["commit_sha"] == DINOV2_COMMIT_SHA
        assert meta["embedding_dim"] == 384
        assert meta["input_size"] == 224
        assert meta["preprocessing"]["color"] == "BGR_to_RGB"
        assert meta["preprocessing"]["interpolation"] == "INTER_CUBIC"
        assert meta["preprocessing"]["mean"] == list(DINOV2_MEAN)
        assert meta["preprocessing"]["std"] == list(DINOV2_STD)
        assert meta["memory_bank"]["tile_weight"] == 0.0
        assert meta["calibration_version"] == CALIBRATION_VERSION
        assert meta["domain"] == "test_cam"

        restored = DINOv2AppearanceScorer.from_checkpoint(ckpt_path, encoder=encoder)
        assert restored.is_calibrated
        assert restored.score_frame(anomalous_frame, DAY).raw_distance == pytest.approx(
            expected.raw_distance
        )

    def test_save_does_not_allow_overriding_protected_provenance(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(encoder=encoder)
        _fit_scorer(scorer)
        canonical = scorer.build_provenance_metadata()

        overrides: dict[str, object] = {
            "encoder_type": "mobilenet",
            "model_name": "other_model",
            "repo": "other/repo",
            "commit_sha": "0" * 40,
            "embedding_dim": 999,
            "input_size": 112,
            "preprocessing": {"color": "RGB"},
            "memory_bank": {"max_per_bucket": 1},
            "calibration_version": "tampered_v99",
            "head_initialized": "random",
            "domain": "custom_domain",
        }
        ckpt_path = scorer.save(tmp_path / "protected.pt", metadata=overrides)
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_meta = raw_ckpt["metadata"]
        for key in PROTECTED_PROVENANCE_KEYS:
            assert saved_meta[key] == canonical[key]
        assert saved_meta["domain"] == "custom_domain"

    def test_identity_head_shape_normalization_and_no_params(self) -> None:
        head = _NormalizedIdentityHead(dim=DINOV2_EMBEDDING_DIM)
        assert isinstance(head, nn.Module)
        assert not isinstance(head, ContrastiveHead)
        assert list(head.parameters()) == []

        x = torch.randn(4, DINOV2_EMBEDDING_DIM) * 5.0
        with torch.inference_mode():
            out = head(x)
        assert out.shape == (4, DINOV2_EMBEDDING_DIM)
        assert torch.allclose(torch.linalg.norm(out, dim=-1), torch.ones(4), atol=1e-5)

    def test_rejects_missing_or_mismatched_repo_and_commit_sha(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(encoder=encoder)
        _fit_scorer(scorer)
        valid_ckpt = torch.load(
            scorer.save(tmp_path / "valid.pt"), map_location="cpu", weights_only=False
        )

        # Missing repo
        p = tmp_path / "no_repo.pt"
        bad = dict(valid_ckpt)
        bad_meta = dict(valid_ckpt["metadata"])
        bad_meta.pop("repo")
        bad["metadata"] = bad_meta
        torch.save(bad, p)
        with pytest.raises(ValueError, match="repo"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Wrong repo
        p = tmp_path / "wrong_repo.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "repo": "other/dinov2"}
        torch.save(bad, p)
        with pytest.raises(ValueError, match="repo"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Missing commit_sha
        p = tmp_path / "no_sha.pt"
        bad = dict(valid_ckpt)
        bad_meta = dict(valid_ckpt["metadata"])
        bad_meta.pop("commit_sha")
        bad["metadata"] = bad_meta
        torch.save(bad, p)
        with pytest.raises(ValueError, match="commit_sha"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Wrong commit_sha
        p = tmp_path / "wrong_sha.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "commit_sha": "a" * 40}
        torch.save(bad, p)
        with pytest.raises(ValueError, match="commit_sha"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

    def test_rejects_missing_or_mismatched_preprocessing_and_memory_bank_fields(
        self, tmp_path: Path
    ) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(encoder=encoder)
        _fit_scorer(scorer)
        valid_ckpt = torch.load(
            scorer.save(tmp_path / "valid.pt"), map_location="cpu", weights_only=False
        )

        # Missing uint8_scale
        p = tmp_path / "no_scale.pt"
        bad = dict(valid_ckpt)
        prep = dict(valid_ckpt["metadata"]["preprocessing"])
        prep.pop("uint8_scale")
        bad["metadata"] = {**valid_ckpt["metadata"], "preprocessing": prep}
        torch.save(bad, p)
        with pytest.raises(ValueError, match="uint8_scale"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Wrong uint8_scale
        p = tmp_path / "bad_scale.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {
            **valid_ckpt["metadata"],
            "preprocessing": {**valid_ckpt["metadata"]["preprocessing"], "uint8_scale": 1.0},
        }
        torch.save(bad, p)
        with pytest.raises(ValueError, match="uint8_scale"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Wrong color / interpolation / std / float_range
        for field_name, bad_val in (
            ("color", "RGB"),
            ("interpolation", "INTER_LINEAR"),
            ("std", [0.5, 0.5, 0.5]),
            ("float_range", [0.0, 255.0]),
        ):
            p = tmp_path / f"bad_{field_name}.pt"
            bad = dict(valid_ckpt)
            bad["metadata"] = {
                **valid_ckpt["metadata"],
                "preprocessing": {
                    **valid_ckpt["metadata"]["preprocessing"],
                    field_name: bad_val,
                },
            }
            torch.save(bad, p)
            with pytest.raises(ValueError, match=f"preprocessing.{field_name}"):
                DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Missing memory_bank metadata
        p = tmp_path / "no_mb.pt"
        bad = dict(valid_ckpt)
        bad_meta = dict(valid_ckpt["metadata"])
        bad_meta.pop("memory_bank")
        bad["metadata"] = bad_meta
        torch.save(bad, p)
        with pytest.raises(ValueError, match="memory_bank"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Mismatched memory_bank vs bank_state / tile_weight
        p = tmp_path / "bad_mb.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {
            **valid_ckpt["metadata"],
            "memory_bank": {
                **valid_ckpt["metadata"]["memory_bank"],
                "max_per_bucket": 9999,
            },
        }
        torch.save(bad, p)
        with pytest.raises(ValueError, match="max_per_bucket"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        p = tmp_path / "bad_tw.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {
            **valid_ckpt["metadata"],
            "memory_bank": {
                **valid_ckpt["metadata"]["memory_bank"],
                "tile_weight": 0.5,
            },
        }
        torch.save(bad, p)
        with pytest.raises(ValueError, match="tile_weight"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

    def test_rejects_mobilenet_and_incompatible_metadata(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder(input_size=224)
        scorer = DINOv2AppearanceScorer(encoder=encoder)
        _fit_scorer(scorer)
        valid_path = scorer.save(tmp_path / "valid_dino.pt")
        valid_ckpt = torch.load(valid_path, map_location="cpu", weights_only=False)

        # Legacy MobileNet checkpoint (no metadata)
        legacy_path = tmp_path / "legacy_mobilenet.pt"
        legacy_ckpt = dict(valid_ckpt)
        legacy_ckpt.pop("metadata", None)
        torch.save(legacy_ckpt, legacy_path)
        with pytest.raises(ValueError, match="missing 'metadata'"):
            DINOv2AppearanceScorer.from_checkpoint(legacy_path, encoder=encoder)

        # Wrong encoder_type
        wrong_enc_path = tmp_path / "wrong_enc.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "encoder_type": "mobilenet"}
        torch.save(bad, wrong_enc_path)
        with pytest.raises(ValueError, match="encoder_type"):
            DINOv2AppearanceScorer.from_checkpoint(wrong_enc_path, encoder=encoder)

        # Wrong input_size
        wrong_size_path = tmp_path / "wrong_size.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "input_size": 518}
        torch.save(bad, wrong_size_path)
        with pytest.raises(ValueError, match="input_size"):
            DINOv2AppearanceScorer.from_checkpoint(wrong_size_path, encoder=encoder)

        # Wrong preprocessing mean
        wrong_prep_path = tmp_path / "wrong_prep.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {
            **valid_ckpt["metadata"],
            "preprocessing": {**valid_ckpt["metadata"]["preprocessing"], "mean": [0.5, 0.5, 0.5]},
        }
        torch.save(bad, wrong_prep_path)
        with pytest.raises(ValueError, match="preprocessing.mean"):
            DINOv2AppearanceScorer.from_checkpoint(wrong_prep_path, encoder=encoder)

        # Wrong calibration_version
        wrong_cal_path = tmp_path / "wrong_cal.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "calibration_version": "legacy_v0"}
        torch.save(bad, wrong_cal_path)
        with pytest.raises(ValueError, match="calibration_version"):
            DINOv2AppearanceScorer.from_checkpoint(wrong_cal_path, encoder=encoder)

    def test_mobilenet_scorer_rejects_dinov2_checkpoint(self, tmp_path: Path) -> None:
        dino_encoder = _make_dinov2_encoder()
        dino_scorer = DINOv2AppearanceScorer(encoder=dino_encoder)
        _fit_scorer(dino_scorer)
        dino_ckpt = dino_scorer.save(tmp_path / "dino.pt")

        mobile_scorer = NormalityScorer(
            encoder=_DummyMobileNetEncoder(),
            head=ContrastiveHead(in_dim=576, hidden_dim=256, out_dim=576),
            memory_bank=TimeConditionedMemoryBank(),
        )
        with pytest.raises(ValueError, match="encoder_type='dinov2'"):
            mobile_scorer.load_checkpoint(dino_ckpt)

    def test_mobilenet_legacy_checkpoint_remains_compatible(self, tmp_path: Path) -> None:
        encoder = _DummyMobileNetEncoder()
        scorer = NormalityScorer(
            encoder=encoder,
            head=ContrastiveHead(in_dim=576, hidden_dim=64, out_dim=576),
            memory_bank=TimeConditionedMemoryBank(max_per_bucket=10),
        )
        frame = np.full((16, 16, 3), 20, dtype=np.uint8)
        scorer.fit_memory_and_calibrator([(frame, DAY), (frame, DAY)], [(frame, DAY)])
        ckpt_path = scorer.save(tmp_path / "mobilenet_legacy.pt")

        restored = NormalityScorer(
            encoder=encoder,
            head=ContrastiveHead(in_dim=576, hidden_dim=64, out_dim=576),
            memory_bank=TimeConditionedMemoryBank(),
        )
        restored.load_checkpoint(ckpt_path)
        assert restored.is_calibrated

    def test_missing_or_corrupt_checkpoint_raises(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder()
        with pytest.raises(FileNotFoundError):
            DINOv2AppearanceScorer.from_checkpoint(tmp_path / "missing.pt", encoder=encoder)

        corrupt = tmp_path / "corrupt.pt"
        corrupt.write_bytes(b"not a valid torch checkpoint")
        with pytest.raises(Exception):  # noqa: B017
            DINOv2AppearanceScorer.from_checkpoint(corrupt, encoder=encoder)

    def test_camera_config_defaults_to_mobilenet_and_allows_dinov2(self) -> None:
        default_cam = CameraConfig(id="cam_01", source="0")
        assert default_cam.normality_encoder == "mobilenet"

        dino_cam = CameraConfig(
            id="cam_02", source="0", normality_encoder="dinov2", normality_checkpoint="dino.pt"
        )
        assert dino_cam.normality_encoder == "dinov2"

        with pytest.raises(ValueError):
            CameraConfig(id="cam_03", source="0", normality_encoder="invalid")  # type: ignore[arg-type]

    def test_web_manager_selects_dinov2_shares_encoder_and_handles_failures(
        self, tmp_path: Path
    ) -> None:
        encoder = _make_dinov2_encoder(input_size=224)
        scorer = DINOv2AppearanceScorer(encoder=encoder)
        _fit_scorer(scorer)
        dino_ckpt = scorer.save(tmp_path / "dino.pt")

        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        cam_a = CameraConfig(
            id="cam_a",
            source="0",
            normality_encoder="dinov2",
            normality_checkpoint=str(dino_ckpt),
        )
        cam_b = CameraConfig(
            id="cam_b",
            source="1",
            normality_encoder="dinov2",
            normality_checkpoint=str(dino_ckpt),
        )

        with patch("homeguard.web.manager.DINOv2Encoder", return_value=encoder) as mock_cls:
            scorer_a, status_a = manager._build_scorer(cam_a)  # noqa: SLF001
            scorer_b, status_b = manager._build_scorer(cam_b)  # noqa: SLF001

        mock_cls.assert_called_once()
        assert isinstance(scorer_a, DINOv2AppearanceScorer)
        assert isinstance(scorer_b, DINOv2AppearanceScorer)
        assert scorer_a is not scorer_b
        assert scorer_a.encoder is scorer_b.encoder
        assert status_a["calibrated"] is True
        assert status_b["calibrated"] is True

        # Encoder initialization failure must degrade gracefully without crashing.
        manager_fail = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads2")
        with patch(
            "homeguard.web.manager.DINOv2Encoder",
            side_effect=RuntimeError("hub rate limit"),
        ):
            failed_scorer, failed_status = manager_fail._build_scorer(cam_a)  # noqa: SLF001

        assert failed_scorer is None
        assert failed_status["calibrated"] is False
        assert failed_status["encoder_type"] == "dinov2"
        assert failed_status["normality_scoring_enabled"] is False
        assert failed_status["status"] == "uncalibrated_invalid"

    async def test_perception_camera_agent_integrates_with_dinov2_scorer(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=DAY)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_dino", collect)

        encoder = _make_dinov2_encoder(input_size=224)
        scorer = DINOv2AppearanceScorer(encoder=encoder, anomaly_threshold=0.5)
        _, anomalous_frame = _fit_scorer(scorer)

        pipeline = MagicMock(spec=PerceptionPipeline)
        pipeline.process.return_value = []

        agent = PerceptionCameraAgent(
            config=CameraConfig(id="cam_dino", source="0", normality_encoder="dinov2"),
            bus=bus,
            clock=clock,
            pipeline=pipeline,
            normality_scorer=scorer,
        )
        frame = Frame(
            image=anomalous_frame,
            frame_index=0,
            camera_id="cam_dino",
            timestamp=clock.now(),
            source="test.mp4",
        )
        await agent._on_frame(frame)  # noqa: SLF001

        assert agent.last_normality_result is not None
        assert agent.last_normality_result.is_anomaly is True
        assert [e.payload["event_type"] for e in received] == [EventType.NORMALITY_ANOMALY.value]

    def test_rejects_missing_or_malformed_bank_state(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(encoder=encoder)
        _fit_scorer(scorer)
        valid_ckpt = torch.load(
            scorer.save(tmp_path / "valid.pt"), map_location="cpu", weights_only=False
        )

        # Missing bank_state
        p = tmp_path / "missing_bs.pt"
        bad = dict(valid_ckpt)
        bad.pop("bank_state")
        torch.save(bad, p)
        with pytest.raises(ValueError, match="missing required 'bank_state'"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Non-dict bank_state
        p = tmp_path / "nondict_bs.pt"
        bad = dict(valid_ckpt)
        bad["bank_state"] = ["not", "a", "dict"]
        torch.save(bad, p)
        with pytest.raises(ValueError, match="'bank_state' must be a dict"):
            DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Missing required bank_state fields
        for field_name in ("max_per_bucket", "use_time_conditioning", "buckets"):
            p = tmp_path / f"missing_bs_{field_name}.pt"
            bad = dict(valid_ckpt)
            bs = dict(valid_ckpt["bank_state"])
            bs.pop(field_name)
            bad["bank_state"] = bs
            torch.save(bad, p)
            with pytest.raises(ValueError, match=f"bank_state.'{field_name}'"):
                DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Invalid boolean field type (must reject truthy int/str without coercion)
        for bad_bool in (1, 0, "true"):
            p = tmp_path / f"bad_bool_{bad_bool}.pt"
            bad = dict(valid_ckpt)
            bad["bank_state"] = {**valid_ckpt["bank_state"], "use_time_conditioning": bad_bool}
            torch.save(bad, p)
            with pytest.raises(ValueError, match="use_time_conditioning must be a bool"):
                DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

        # Invalid max_per_bucket types (bool, float, str, zero, negative)
        for bad_mpb in (True, 10.5, "500", 0, -5):
            p = tmp_path / f"bad_mpb_{bad_mpb}.pt"
            bad = dict(valid_ckpt)
            bad["bank_state"] = {**valid_ckpt["bank_state"], "max_per_bucket": bad_mpb}
            torch.save(bad, p)
            with pytest.raises(ValueError, match="max_per_bucket must be a positive int"):
                DINOv2AppearanceScorer.from_checkpoint(p, encoder=encoder)

    def test_failed_load_does_not_mutate_calibrated_scorer(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(encoder=encoder, anomaly_threshold=0.88)
        _, anomalous_frame = _fit_scorer(scorer)
        before_res = scorer.score_frame(anomalous_frame, DAY)
        before_status = scorer.calibration_status
        before_threshold = scorer.threshold

        # Load a checkpoint that passes metadata checks but fails calibrator/threshold validation.
        valid_ckpt = torch.load(
            scorer.save(tmp_path / "valid.pt"), map_location="cpu", weights_only=False
        )
        broken_path = tmp_path / "broken_cal.pt"
        broken_ckpt = dict(valid_ckpt)
        broken_ckpt["threshold"] = float("nan")
        torch.save(broken_ckpt, broken_path)

        with pytest.raises(ValueError, match="threshold must be finite"):
            scorer.load_checkpoint(broken_path)

        assert scorer.is_calibrated
        assert scorer.threshold == before_threshold
        assert scorer.calibration_status == before_status
        assert scorer.score_frame(anomalous_frame, DAY) == before_res

        # Also verify MobileNet NormalityScorer does not mutate on failing load.
        mobile_encoder = _DummyMobileNetEncoder()
        mobile = NormalityScorer(
            encoder=mobile_encoder,
            head=ContrastiveHead(in_dim=576, hidden_dim=64, out_dim=576),
            memory_bank=TimeConditionedMemoryBank(max_per_bucket=10),
            anomaly_threshold=0.77,
        )
        frame = np.full((16, 16, 3), 20, dtype=np.uint8)
        mobile.fit_memory_and_calibrator([(frame, DAY), (frame, DAY)], [(frame, DAY)])
        m_before = mobile.score_frame(frame, DAY)
        m_ckpt = torch.load(
            mobile.save(tmp_path / "mobile.pt"), map_location="cpu", weights_only=False
        )
        m_broken_path = tmp_path / "mobile_broken.pt"
        m_broken = dict(m_ckpt)
        m_broken.pop("calibrator")
        torch.save(m_broken, m_broken_path)

        with pytest.raises(ValueError, match="missing required key 'calibrator'"):
            mobile.load_checkpoint(m_broken_path)

        assert mobile.is_calibrated
        assert mobile.threshold == 0.77
        assert mobile.score_frame(frame, DAY) == m_before

    def test_rejects_missing_tile_weight_and_invalid_buckets_atomically(
        self, tmp_path: Path
    ) -> None:
        night = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(
            encoder=encoder,
            memory_bank=TimeConditionedMemoryBank(max_per_bucket=20, use_time_conditioning=True),
            anomaly_threshold=0.85,
        )
        normal_frame = np.full((32, 32, 3), 25, dtype=np.uint8)
        anomalous_frame = np.zeros((32, 32, 3), dtype=np.uint8)
        anomalous_frame[:, :, 2] = 255
        scorer.fit_memory_and_calibrator(
            [(normal_frame, DAY), (normal_frame, night)],
            [(normal_frame, DAY), (normal_frame, night)],
        )

        orig_head = scorer._head  # noqa: SLF001
        orig_bank = scorer._bank  # noqa: SLF001
        orig_tile_bank = scorer._tile_bank  # noqa: SLF001
        orig_calibrator = scorer._calibrator  # noqa: SLF001
        orig_threshold = scorer.threshold
        before_res = scorer.score_frame(anomalous_frame, DAY)
        before_status = scorer.calibration_status

        valid_ckpt = torch.load(
            scorer.save(tmp_path / "valid.pt"), map_location="cpu", weights_only=False
        )
        valid_day = valid_ckpt["bank_state"]["buckets"]["day"]
        valid_night = valid_ckpt["bank_state"]["buckets"]["night"]

        cases: list[tuple[str, dict[str, object], str]] = []

        # Missing required bucket ('night')
        c_missing_night = dict(valid_ckpt)
        c_missing_night["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": valid_day},
        }
        cases.append(("missing_night_bucket", c_missing_night, "missing required bucket"))

        # Empty buckets dictionary
        c_empty_dict = dict(valid_ckpt)
        c_empty_dict["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {},
        }
        cases.append(("empty_buckets_dict", c_empty_dict, "must not be empty"))

        # Unexpected bucket name when time conditioning is enabled
        c_bad_name = dict(valid_ckpt)
        c_bad_name["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": valid_day, "night": valid_night, "all": valid_day},
        }
        cases.append(("unexpected_bucket", c_bad_name, "invalid bucket name 'all'"))

        # Missing tile_weight
        c_no_tw = dict(valid_ckpt)
        c_no_tw.pop("tile_weight")
        cases.append(("no_tile_weight", c_no_tw, "missing required 'tile_weight'"))

        # tile_weight mismatch with metadata
        c_tw_mismatch = dict(valid_ckpt)
        c_tw_mismatch["tile_weight"] = 0.5
        cases.append(("tile_weight_mismatch", c_tw_mismatch, "does not match checkpoint"))

        # Wrong embedding dimension in bucket tensor
        c_dim = dict(valid_ckpt)
        c_dim["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": torch.ones((2, 128), dtype=torch.float32), "night": valid_night},
        }
        cases.append(("wrong_dim", c_dim, r"shape \(N, 384\)"))

        # Non-tensor bucket value
        c_non_tensor = dict(valid_ckpt)
        c_non_tensor["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": [[0.1] * 384], "night": valid_night},
        }
        cases.append(("non_tensor", c_non_tensor, "must be a torch.Tensor"))

        # Empty bucket tensor
        c_empty = dict(valid_ckpt)
        c_empty["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {
                "day": torch.empty((0, 384), dtype=torch.float32),
                "night": valid_night,
            },
        }
        cases.append(("empty_bucket", c_empty, "must not be empty"))

        # NaN and Inf bucket tensors
        nan_tensor = torch.ones((2, 384), dtype=torch.float32)
        nan_tensor[0, 5] = float("nan")
        c_nan = dict(valid_ckpt)
        c_nan["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": nan_tensor, "night": valid_night},
        }
        cases.append(("nan_bucket", c_nan, "non-finite"))

        inf_tensor = torch.ones((2, 384), dtype=torch.float32)
        inf_tensor[1, 10] = float("inf")
        c_inf = dict(valid_ckpt)
        c_inf["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": inf_tensor, "night": valid_night},
        }
        cases.append(("inf_bucket", c_inf, "non-finite"))

        for label, payload, pattern in cases:
            path = tmp_path / f"{label}.pt"
            torch.save(payload, path)
            with pytest.raises(ValueError, match=pattern):
                scorer.load_checkpoint(path)

            # Original head, memory bank, tile bank, calibrator, and threshold remain untouched.
            assert scorer._head is orig_head  # noqa: SLF001
            assert scorer._bank is orig_bank  # noqa: SLF001
            assert scorer._tile_bank is orig_tile_bank  # noqa: SLF001
            assert scorer._calibrator is orig_calibrator  # noqa: SLF001
            assert scorer.threshold == orig_threshold
            assert scorer.is_calibrated
            assert scorer.calibration_status == before_status
            assert scorer.score_frame(anomalous_frame, DAY) == before_res

    def test_rejects_day_night_bucket_when_time_conditioning_disabled(self, tmp_path: Path) -> None:
        encoder = _make_dinov2_encoder()
        scorer = DINOv2AppearanceScorer(
            encoder=encoder,
            memory_bank=TimeConditionedMemoryBank(max_per_bucket=20, use_time_conditioning=False),
        )
        _fit_scorer(scorer)
        valid_ckpt = torch.load(
            scorer.save(tmp_path / "valid_all.pt"), map_location="cpu", weights_only=False
        )
        bad_path = tmp_path / "bad_day_when_disabled.pt"
        bad_ckpt = dict(valid_ckpt)
        bad_ckpt["bank_state"] = {
            **valid_ckpt["bank_state"],
            "buckets": {"day": torch.ones((2, 384), dtype=torch.float32)},
        }
        torch.save(bad_ckpt, bad_path)
        with pytest.raises(ValueError, match="invalid bucket name 'day'"):
            DINOv2AppearanceScorer.from_checkpoint(bad_path, encoder=encoder)

    def test_checkpoint_roundtrip_518_cubic_and_224_linear_and_mismatch_rejected(
        self, tmp_path: Path
    ) -> None:
        # 518 + INTER_CUBIC (current repo default)
        enc_518 = DINOv2Encoder(
            device="cpu",
            input_size=518,
            interpolation="INTER_CUBIC",
            backbone=_ColorDINOv2Backbone(),
        )
        scorer_518 = DINOv2AppearanceScorer(encoder=enc_518)
        _, anom = _fit_scorer(scorer_518)
        path_518 = scorer_518.save(tmp_path / "dino_518_cubic.pt")
        ckpt_518 = torch.load(path_518, map_location="cpu", weights_only=False)
        assert ckpt_518["metadata"]["input_size"] == 518
        assert ckpt_518["metadata"]["token_selection"] == "cls"
        assert ckpt_518["metadata"]["preprocessing"]["interpolation"] == "INTER_CUBIC"
        restored_518 = DINOv2AppearanceScorer.from_checkpoint(path_518, encoder=enc_518)
        assert restored_518.score_frame(anom, DAY) == scorer_518.score_frame(anom, DAY)

        # Existing valid 518/INTER_CUBIC checkpoint without token_selection remains loadable.
        legacy_518_path = tmp_path / "legacy_518.pt"
        legacy_518 = dict(ckpt_518)
        legacy_meta = dict(ckpt_518["metadata"])
        legacy_meta.pop("token_selection")
        legacy_518["metadata"] = legacy_meta
        torch.save(legacy_518, legacy_518_path)
        assert DINOv2AppearanceScorer.from_checkpoint(
            legacy_518_path, encoder=enc_518
        ).is_calibrated

        # Wrong token_selection is rejected.
        bad_tok_path = tmp_path / "bad_tok.pt"
        bad_tok = dict(ckpt_518)
        bad_tok["metadata"] = {**ckpt_518["metadata"], "token_selection": "patch"}
        torch.save(bad_tok, bad_tok_path)
        with pytest.raises(ValueError, match="token_selection"):
            DINOv2AppearanceScorer.from_checkpoint(bad_tok_path, encoder=enc_518)

        # 224 + INTER_LINEAR (V5.1 reproduction)
        enc_224 = DINOv2Encoder(
            device="cpu",
            input_size=224,
            interpolation="INTER_LINEAR",
            backbone=_ColorDINOv2Backbone(),
        )
        scorer_224 = DINOv2AppearanceScorer(encoder=enc_224)
        _fit_scorer(scorer_224)
        path_224 = scorer_224.save(tmp_path / "dino_224_linear.pt")
        ckpt_224 = torch.load(path_224, map_location="cpu", weights_only=False)
        assert ckpt_224["metadata"]["input_size"] == 224
        assert ckpt_224["metadata"]["preprocessing"]["interpolation"] == "INTER_LINEAR"
        restored_224 = DINOv2AppearanceScorer.from_checkpoint(path_224, encoder=enc_224)
        assert restored_224.score_frame(anom, DAY) == scorer_224.score_frame(anom, DAY)

        # Cross-config loading must fail loudly.
        with pytest.raises(ValueError, match="input_size"):
            DINOv2AppearanceScorer.from_checkpoint(path_518, encoder=enc_224)
        with pytest.raises(ValueError, match="interpolation"):
            enc_224_cubic = DINOv2Encoder(
                device="cpu",
                input_size=224,
                interpolation="INTER_CUBIC",
                backbone=_ColorDINOv2Backbone(),
            )
            DINOv2AppearanceScorer.from_checkpoint(path_224, encoder=enc_224_cubic)

    def test_runtime_loads_518_cubic_and_224_linear_from_checkpoint_metadata(
        self, tmp_path: Path
    ) -> None:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from run_demo import _build_normality_scorer  # noqa: PLC0415

        enc_518 = DINOv2Encoder(
            device="cpu",
            input_size=518,
            interpolation="INTER_CUBIC",
            backbone=_ColorDINOv2Backbone(),
        )
        s_518 = DINOv2AppearanceScorer(encoder=enc_518)
        _fit_scorer(s_518)
        path_518 = s_518.save(tmp_path / "c518.pt")

        enc_224 = DINOv2Encoder(
            device="cpu",
            input_size=224,
            interpolation="INTER_LINEAR",
            backbone=_ColorDINOv2Backbone(),
        )
        s_224 = DINOv2AppearanceScorer(encoder=enc_224)
        _fit_scorer(s_224)
        path_224 = s_224.save(tmp_path / "c224.pt")

        def _fake_dino(
            device: str = "cpu",
            input_size: int = 518,
            interpolation: str = "INTER_CUBIC",
        ) -> DINOv2Encoder:
            return enc_518 if input_size == 518 and interpolation == "INTER_CUBIC" else enc_224

        # WebRuntimeManager caches encoders separately per (input_size, interpolation).
        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        cam_518 = CameraConfig(
            id="cam_518",
            source="0",
            normality_encoder="dinov2",
            normality_checkpoint=str(path_518),
        )
        cam_224 = CameraConfig(
            id="cam_224",
            source="1",
            normality_encoder="dinov2",
            normality_checkpoint=str(path_224),
        )
        with patch("homeguard.web.manager.DINOv2Encoder", side_effect=_fake_dino) as mock_web:
            loaded_518, st_518 = manager._build_scorer(cam_518)  # noqa: SLF001
            loaded_224, st_224 = manager._build_scorer(cam_224)  # noqa: SLF001

        assert mock_web.call_count == 2
        assert isinstance(loaded_518, DINOv2AppearanceScorer)
        assert isinstance(loaded_224, DINOv2AppearanceScorer)
        assert loaded_518.encoder.input_size == 518
        assert loaded_518.encoder.interpolation == "INTER_CUBIC"
        assert loaded_224.encoder.input_size == 224
        assert loaded_224.encoder.interpolation == "INTER_LINEAR"
        assert st_518["calibrated"] is True
        assert st_224["calibrated"] is True

        # run_demo._build_normality_scorer uses checkpoint metadata too.
        with patch("run_demo.DINOv2Encoder", side_effect=_fake_dino) as mock_demo:
            demo_224 = _build_normality_scorer(cam_224, None)
        mock_demo.assert_called_once_with(
            device="cpu", input_size=224, interpolation="INTER_LINEAR"
        )
        assert isinstance(demo_224, DINOv2AppearanceScorer)
        assert demo_224.is_calibrated

    def test_inspect_rejects_bad_metadata_before_constructing_encoder(self, tmp_path: Path) -> None:
        from homeguard.normality import inspect_dinov2_checkpoint_config  # noqa: PLC0415

        enc = _make_dinov2_encoder()
        s = DINOv2AppearanceScorer(encoder=enc)
        _fit_scorer(s)
        valid_ckpt = torch.load(
            s.save(tmp_path / "valid.pt"), map_location="cpu", weights_only=False
        )

        # Unsupported interpolation
        p = tmp_path / "bad_interp.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {
            **valid_ckpt["metadata"],
            "preprocessing": {
                **valid_ckpt["metadata"]["preprocessing"],
                "interpolation": "INTER_NEAREST",
            },
        }
        torch.save(bad, p)
        with pytest.raises(ValueError, match="interpolation"):
            inspect_dinov2_checkpoint_config(p)

        # Missing input_size
        p_no_sz = tmp_path / "no_size.pt"
        bad = dict(valid_ckpt)
        bad_meta = dict(valid_ckpt["metadata"])
        bad_meta.pop("input_size")
        bad["metadata"] = bad_meta
        torch.save(bad, p_no_sz)
        with pytest.raises(ValueError, match="input_size"):
            inspect_dinov2_checkpoint_config(p_no_sz)

        # Incorrect model revision
        p_rev = tmp_path / "bad_rev.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "commit_sha": "f" * 40}
        torch.save(bad, p_rev)
        with pytest.raises(ValueError, match="commit_sha"):
            inspect_dinov2_checkpoint_config(p_rev)

        # Incompatible embedding dimension
        p_dim = tmp_path / "bad_dim.pt"
        bad = dict(valid_ckpt)
        bad["metadata"] = {**valid_ckpt["metadata"], "embedding_dim": 768}
        torch.save(bad, p_dim)
        with pytest.raises(ValueError, match="embedding_dim"):
            inspect_dinov2_checkpoint_config(p_dim)

        # WebRuntimeManager must never construct DINOv2Encoder when metadata is invalid,
        # and existing cached encoders remain intact.
        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        manager._dinov2_encoders[(518, "INTER_CUBIC")] = enc  # noqa: SLF001
        bad_cam = CameraConfig(
            id="cam_bad",
            source="0",
            normality_encoder="dinov2",
            normality_checkpoint=str(p_rev),
        )
        with patch("homeguard.web.manager.DINOv2Encoder") as mock_cls:
            failed, status = manager._build_scorer(bad_cam)  # noqa: SLF001

        mock_cls.assert_not_called()
        assert failed is None
        assert status["calibrated"] is False
        assert status["normality_scoring_enabled"] is False
        assert manager._dinov2_encoders[(518, "INTER_CUBIC")] is enc  # noqa: SLF001
