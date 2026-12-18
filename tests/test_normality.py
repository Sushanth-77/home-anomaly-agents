"""Unit tests for the contrastive normality model, memory bank, and scorer."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from homeguard.agents.perception_camera import PerceptionCameraAgent
from homeguard.core.bus import AsyncMessageBus
from homeguard.core.clock import SimulatedClock
from homeguard.core.config import CameraConfig, NightHours
from homeguard.core.schemas import Envelope
from homeguard.normality import (
    ContrastiveHead,
    FrameEncoder,
    NormalityScorer,
    ScoreCalibrator,
    TimeConditionedMemoryBank,
    head_from_checkpoint,
    nt_xent_loss,
)
from homeguard.perception.pipeline import PerceptionPipeline
from homeguard.perception.tracker import Track
from homeguard.video.source import Frame

DAY = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)
NIGHT = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)


class _MeanChannelEncoder(FrameEncoder):
    """Fast deterministic encoder mapping BGR mean color to an 8-D vector."""

    @property
    def embedding_dim(self) -> int:
        return 8

    def encode(self, frame_bgr: np.ndarray) -> torch.Tensor:
        means = frame_bgr.mean(axis=(0, 1)) / 255.0
        vec = torch.zeros(8, dtype=torch.float32)
        vec[0] = float(means[0])
        vec[1] = float(means[1])
        vec[2] = float(means[2])
        return vec


class TestContrastiveHeadAndLoss:
    def test_head_outputs_l2_normalised_vectors(self) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=4)
        out = head(torch.randn(3, 8))
        assert out.shape == (3, 4)
        norms = torch.linalg.norm(out, dim=-1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    def test_nt_xent_loss_rewards_aligned_pairs(self) -> None:
        torch.manual_seed(0)
        z1 = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
        aligned_loss = nt_xent_loss(z1, z1.clone(), temperature=0.1)
        shuffled = z1[torch.tensor([1, 2, 3, 0])]
        misaligned_loss = nt_xent_loss(z1, shuffled, temperature=0.1)
        assert aligned_loss.item() < misaligned_loss.item()

    def test_nt_xent_loss_validates_inputs(self) -> None:
        z = torch.ones(1, 4)
        with pytest.raises(ValueError):
            nt_xent_loss(z, z)
        with pytest.raises(ValueError):
            nt_xent_loss(torch.ones(2, 4), torch.ones(2, 4), temperature=0.0)


class TestTimeConditionedMemoryBank:
    def test_day_and_night_buckets_are_isolated(self) -> None:
        bank = TimeConditionedMemoryBank(max_per_bucket=10, use_time_conditioning=True)
        day_vec = torch.tensor([1.0, 0.0, 0.0, 0.0])
        night_vec = torch.tensor([0.0, 1.0, 0.0, 0.0])

        bank.add(day_vec, is_night=False)
        bank.add(night_vec, is_night=True)

        assert bank.distance(day_vec, is_night=False) == pytest.approx(0.0, abs=1e-5)
        assert bank.distance(day_vec, is_night=True) == pytest.approx(1.0, abs=1e-5)

    def test_ablation_without_time_conditioning_merges_buckets(self) -> None:
        bank = TimeConditionedMemoryBank(max_per_bucket=10, use_time_conditioning=False)
        day_vec = torch.tensor([1.0, 0.0, 0.0, 0.0])
        bank.add(day_vec, is_night=False)
        assert bank.bucket_name(True) == "all"
        assert bank.distance(day_vec, is_night=True) == pytest.approx(0.0, abs=1e-5)

    def test_coreset_subsampling_caps_bucket_size(self) -> None:
        bank = TimeConditionedMemoryBank(max_per_bucket=5)
        bank.add(torch.randn(12, 4), is_night=False)
        assert bank.size(is_night=False) == 5


class TestScoreCalibratorAndScorer:
    def test_calibrator_percentile(self) -> None:
        cal = ScoreCalibrator()
        cal.fit([0.05, 0.10, 0.15, 0.20])
        assert cal.calibrate(0.01) == 0.0
        assert cal.calibrate(0.12) == pytest.approx(0.5)
        assert cal.calibrate(0.50) == 1.0

    def test_scorer_flags_anomaly_and_roundtrips_checkpoint(self, tmp_path: Path) -> None:
        torch.manual_seed(42)
        encoder = _MeanChannelEncoder()
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        bank = TimeConditionedMemoryBank(max_per_bucket=50)
        scorer = NormalityScorer(
            encoder=encoder,
            head=head,
            memory_bank=bank,
            night_hours=NightHours(start="22:00", end="06:00"),
            anomaly_threshold=0.9,
        )

        # Normal daytime scene: dark grey
        normal_day = np.full((32, 32, 3), 20, dtype=np.uint8)
        frames = [(normal_day, DAY) for _ in range(10)]
        scorer.fit_normal_frames(frames, calibrate_split=0.3)

        normal_res = scorer.score_frame(normal_day, DAY)
        assert not normal_res.is_anomaly
        assert normal_res.bucket == "day"

        # Anomalous scene: bright blue/green/red shift
        weird = np.zeros((32, 32, 3), dtype=np.uint8)
        weird[:, :] = (255, 0, 255)
        anom_res = scorer.score_frame(weird, DAY)
        assert anom_res.calibrated_score >= normal_res.calibrated_score

        ckpt = scorer.save(tmp_path / "cam_01.pt")
        restored = NormalityScorer(
            encoder=encoder,
            head=ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8),
            memory_bank=TimeConditionedMemoryBank(),
            anomaly_threshold=0.9,
        )
        restored.load_checkpoint(ckpt)
        assert restored.score_frame(weird, DAY).raw_distance == pytest.approx(anom_res.raw_distance)

    def test_head_only_checkpoint_loads_into_contrastive_head(self, tmp_path: Path) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=4)
        ckpt_path = tmp_path / "contrastive_head.pt"
        torch.save({"head_state": head.state_dict(), "in_dim": 8, "out_dim": 4}, ckpt_path)

        loaded = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=4)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        loaded.load_state_dict(ckpt["head_state"])
        x = torch.randn(2, 8)
        assert torch.allclose(head(x), loaded(x))

    def test_residual_head_and_head_from_checkpoint(self) -> None:
        x = torch.randn(3, 8)
        res_head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8, residual_alpha=0.5)
        out = res_head(x)
        assert out.shape == (3, 8)
        assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-5)

        res_ckpt = {
            "head_state": res_head.state_dict(),
            "in_dim": 8,
            "hidden_dim": 16,
            "out_dim": 8,
            "residual_alpha": 0.5,
        }
        restored_res = head_from_checkpoint(res_ckpt)
        assert restored_res.residual_alpha == pytest.approx(0.5)
        assert torch.allclose(res_head(x), restored_res(x))

        legacy_head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=4)
        legacy_ckpt = {
            "head_state": legacy_head.state_dict(),
            "in_dim": 8,
            "hidden_dim": 16,
            "out_dim": 4,
        }
        restored_legacy = head_from_checkpoint(legacy_ckpt)
        assert restored_legacy.residual_alpha == 0.0
        assert torch.allclose(legacy_head(x), restored_legacy(x))

    def test_tiled_scorer_catches_localized_quadrant_anomaly(self, tmp_path: Path) -> None:
        torch.manual_seed(42)
        encoder = _MeanChannelEncoder()
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        normal_day = np.full((32, 32, 3), 20, dtype=np.uint8)
        frames = [(normal_day, DAY) for _ in range(8)]

        global_only = NormalityScorer(
            encoder=encoder,
            head=head,
            memory_bank=TimeConditionedMemoryBank(),
            tile_weight=0.0,
        )
        global_only.fit_normal_frames(frames, calibrate_split=0.25)

        tiled = NormalityScorer(
            encoder=encoder,
            head=head,
            memory_bank=TimeConditionedMemoryBank(),
            tile_weight=0.5,
        )
        tiled.fit_normal_frames(frames, calibrate_split=0.25)

        # Put a bright anomaly in only the top-left quadrant
        local_anom = normal_day.copy()
        local_anom[:16, :16] = (255, 0, 255)
        res_global = global_only.score_frame(local_anom, DAY)
        res_tiled = tiled.score_frame(local_anom, DAY)
        assert res_tiled.raw_distance >= res_global.raw_distance

        ckpt = tiled.save(tmp_path / "tiled_cam.pt")
        restored = NormalityScorer(
            encoder=encoder,
            head=ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8),
            memory_bank=TimeConditionedMemoryBank(),
        )
        restored.load_checkpoint(ckpt)
        assert restored.score_frame(local_anom, DAY).raw_distance == pytest.approx(
            res_tiled.raw_distance
        )


class TestPerceptionAgentWithNormality:
    async def test_publishes_normality_anomaly_when_flagged(self) -> None:
        bus = AsyncMessageBus()
        clock = SimulatedClock(start=DAY)
        received: list[Envelope] = []

        async def collect(env: Envelope) -> None:
            received.append(env)

        await bus.subscribe("events/cam_01", collect)

        track = Track(track_id="t1", bbox=(0.2, 0.2, 0.5, 0.8), confidence=0.9)
        track.is_confirmed = True
        pipeline = MagicMock(spec=PerceptionPipeline)
        pipeline.process.return_value = [track]

        scorer = MagicMock(spec=NormalityScorer)
        scorer.score_frame.return_value = MagicMock(
            calibrated_score=0.97,
            raw_distance=0.82,
            is_anomaly=True,
            bucket="day",
        )

        agent = PerceptionCameraAgent(
            config=CameraConfig(id="cam_01", source="0"),
            bus=bus,
            clock=clock,
            pipeline=pipeline,
            normality_scorer=scorer,
        )
        frame = Frame(
            image=np.zeros((64, 64, 3), dtype=np.uint8),
            frame_index=0,
            camera_id="cam_01",
            timestamp=clock.now(),
            source="test.mp4",
        )
        await agent._on_frame(frame)  # noqa: SLF001

        types = [e.payload["event_type"] for e in received]
        assert "normality_anomaly" in types
