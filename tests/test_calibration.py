"""Tests for video-level calibration splitting, checkpoint validation, and inference safety."""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from homeguard.core.config import CameraConfig
from homeguard.normality import (
    ContrastiveHead,
    DINOv2Encoder,
    FrameEncoder,
    NormalityScorer,
    ScoreCalibrator,
    TimeConditionedMemoryBank,
    compute_calibration_diagnostics,
    detect_dataset_name,
    split_videos,
    validate_single_domain,
)
from homeguard.web import WebRuntimeManager

NEUTRAL_TS = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)


class _MeanEncoder(FrameEncoder):
    """Lightweight deterministic encoder for unit tests."""

    @property
    def embedding_dim(self) -> int:
        return 8

    def encode(self, frame_bgr: np.ndarray) -> torch.Tensor:
        means = frame_bgr.mean(axis=(0, 1)) / 255.0
        vec = torch.zeros(8, dtype=torch.float32)
        vec[:3] = torch.tensor(means, dtype=torch.float32)
        return vec


def _make_scorer(
    *,
    tile_weight: float = 0.5,
    use_time_conditioning: bool = False,
) -> NormalityScorer:
    torch.manual_seed(0)
    return NormalityScorer(
        encoder=_MeanEncoder(),
        head=ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8, residual_alpha=0.5),
        memory_bank=TimeConditionedMemoryBank(
            max_per_bucket=50,
            use_time_conditioning=use_time_conditioning,
        ),
        anomaly_threshold=0.95,
        tile_weight=tile_weight,
    )


class TestVideoLevelSplit:
    def test_split_is_deterministic_and_order_independent(self, tmp_path: Path) -> None:
        videos = [tmp_path / f"v_{i:02d}.mp4" for i in range(10)]
        for v in videos:
            v.touch()

        mem1, cal1 = split_videos(videos, calibration_fraction=0.2, seed=42)
        mem2, cal2 = split_videos(list(reversed(videos)), calibration_fraction=0.2, seed=42)

        assert mem1 == mem2
        assert cal1 == cal2
        assert len(cal1) == 2
        assert len(mem1) == 8
        # Disjoint and complete coverage
        assert set(mem1).isdisjoint(set(cal1))
        assert set(mem1) | set(cal1) == set(videos)

    def test_split_rejects_empty_and_single_video(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="empty"):
            split_videos([], calibration_fraction=0.2, seed=42)

        only_one = tmp_path / "single.mp4"
        only_one.touch()
        with pytest.raises(ValueError, match="at least 2"):
            split_videos([only_one], calibration_fraction=0.2, seed=42)

    def test_split_rejects_duplicate_paths(self, tmp_path: Path) -> None:
        v1 = tmp_path / "a.mp4"
        v1.touch()
        with pytest.raises(ValueError, match="Duplicate"):
            split_videos([v1, v1], calibration_fraction=0.5, seed=0)

    def test_split_rejects_invalid_fraction(self, tmp_path: Path) -> None:
        videos = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
        for v in videos:
            v.touch()
        with pytest.raises(ValueError, match="calibration_fraction"):
            split_videos(videos, calibration_fraction=0.0, seed=0)
        with pytest.raises(ValueError, match="calibration_fraction"):
            split_videos(videos, calibration_fraction=1.0, seed=0)
        with pytest.raises(ValueError, match="calibration_fraction"):
            split_videos(videos, calibration_fraction=-0.2, seed=0)
        with pytest.raises(ValueError, match="calibration_fraction"):
            split_videos(videos, calibration_fraction=1.5, seed=0)
        with pytest.raises(ValueError, match="calibration_fraction"):
            split_videos(videos, calibration_fraction=math.nan, seed=0)

    def test_two_videos_always_gives_one_each(self, tmp_path: Path) -> None:
        videos = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
        for v in videos:
            v.touch()
        mem, cal = split_videos(videos, calibration_fraction=0.1, seed=7)
        assert len(mem) == 1
        assert len(cal) == 1
        assert set(mem).isdisjoint(set(cal))


class TestDomainValidation:
    def test_detect_dataset_names(self) -> None:
        assert detect_dataset_name(Path("data/avenue/training_videos/01.avi")) == "avenue"
        assert detect_dataset_name(Path("data/ShanghaiTech/training/01_001.avi")) == "shanghaitech"
        assert detect_dataset_name(Path("data/UCF_Crime/Normal/n1.mp4")) == "ucf-crime"
        assert detect_dataset_name(Path("data/custom_home/front.mp4")) is None

    def test_rejects_mixed_datasets_unless_allowed(self) -> None:
        mixed = [
            Path("data/avenue/training_videos/01.avi"),
            Path("data/ShanghaiTech/training/01_001.avi"),
        ]
        with pytest.raises(ValueError, match="mix multiple dataset domains"):
            validate_single_domain(mixed, allow_mixed_domains=False)

        # Allowed explicitly
        validate_single_domain(mixed, explicit_dataset="custom", allow_mixed_domains=True)

    def test_single_domain_detected(self) -> None:
        paths = [
            Path("data/ucf_crime/Normal/n1.mp4"),
            Path("data/ucf_crime/Normal/n2.mp4"),
        ]
        assert validate_single_domain(paths) == "ucf-crime"

    def test_rejects_mismatched_explicit_dataset_labels(self) -> None:
        avenue_paths = [Path("data/avenue/training_videos/01.avi")]
        with pytest.raises(ValueError, match="mismatch"):
            validate_single_domain(avenue_paths, explicit_dataset="shanghaitech")

        ucf_paths = [Path("data/UCF_Crime/Normal/n1.mp4")]
        with pytest.raises(ValueError, match="mismatch"):
            validate_single_domain(ucf_paths, explicit_dataset="avenue")

        # Valid custom override and explicit matching labels still work.
        assert validate_single_domain(avenue_paths, explicit_dataset="custom") == "custom"
        assert validate_single_domain(avenue_paths, explicit_dataset="avenue") == "avenue"


class TestHeadCheckpointRequirement:
    def test_load_contrastive_head_validation(self, tmp_path: Path) -> None:
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _load_contrastive_head  # noqa: PLC0415

        # Missing --head-ckpt rejected by default
        with pytest.raises(ValueError, match="--head-ckpt is required"):
            _load_contrastive_head(None, expected_in_dim=8, allow_random_head=False)

        # Explicit opt-in returns randomly initialised head with marker
        rand_head, source = _load_contrastive_head(None, expected_in_dim=8, allow_random_head=True)
        assert source == "random"
        assert rand_head.in_dim == 8

        # Missing file rejected
        with pytest.raises(FileNotFoundError, match="not found"):
            _load_contrastive_head(
                tmp_path / "does_not_exist.pt",
                expected_in_dim=8,
                allow_random_head=False,
            )

        # Corrupt file rejected
        corrupt = tmp_path / "corrupt.pt"
        corrupt.write_bytes(b"not-a-checkpoint")
        with pytest.raises(ValueError, match="Failed to load"):
            _load_contrastive_head(corrupt, expected_in_dim=8, allow_random_head=False)

        # Non-dict payload rejected
        non_dict = tmp_path / "list.pt"
        torch.save([1, 2, 3], non_dict)
        with pytest.raises(ValueError, match="expected dict"):
            _load_contrastive_head(non_dict, expected_in_dim=8, allow_random_head=False)

        # Dict missing head_state rejected
        no_state = tmp_path / "no_state.pt"
        torch.save({"in_dim": 8}, no_state)
        with pytest.raises(ValueError, match="missing 'head_state'"):
            _load_contrastive_head(no_state, expected_in_dim=8, allow_random_head=False)

        # Incompatible in_dim rejected
        wrong_dim = tmp_path / "wrong_dim.pt"
        bad_head = ContrastiveHead(in_dim=16, hidden_dim=16, out_dim=8)
        torch.save(
            {
                "head_state": bad_head.state_dict(),
                "in_dim": 16,
                "hidden_dim": 16,
                "out_dim": 8,
            },
            wrong_dim,
        )
        with pytest.raises(ValueError, match="expected in_dim=8"):
            _load_contrastive_head(wrong_dim, expected_in_dim=8, allow_random_head=False)

        # Valid checkpoint accepted
        good_path = tmp_path / "good_head.pt"
        good_head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        torch.save(
            {
                "head_state": good_head.state_dict(),
                "in_dim": 8,
                "hidden_dim": 16,
                "out_dim": 8,
            },
            good_path,
        )
        loaded_head, loaded_src = _load_contrastive_head(
            good_path, expected_in_dim=8, allow_random_head=False
        )
        assert loaded_src == "checkpoint"
        assert loaded_head.in_dim == 8

    def test_collect_videos_ignores_macos_metadata(self, tmp_path: Path) -> None:
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _collect_videos  # noqa: PLC0415

        vid_dir = tmp_path / "avenue" / "training_videos"
        macosx_dir = vid_dir / "__MACOSX"
        vid_dir.mkdir(parents=True)
        macosx_dir.mkdir(parents=True)

        real_1 = vid_dir / "01.avi"
        real_2 = vid_dir / "02.mp4"
        apple_double = vid_dir / "._01.avi"
        macosx_file = macosx_dir / "01.avi"
        non_video = vid_dir / "notes.txt"
        for p in (real_1, real_2, apple_double, macosx_file, non_video):
            p.touch()

        # Recursive directory discovery filters out __MACOSX and ._* files
        discovered = _collect_videos([], vid_dir)
        assert discovered == [real_1, real_2]

        # Explicit --videos inputs also filter out __MACOSX and ._* files
        explicit = _collect_videos([real_1, apple_double, macosx_file, real_2], None)
        assert explicit == [real_1, real_2]

        # Duplicate detection is preserved when the same real video is passed twice
        duped = _collect_videos([real_1], vid_dir)
        assert duped.count(real_1) == 2

        # Missing --video-dir still raises FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Video directory not found"):
            _collect_videos([], tmp_path / "missing_dir")


class TestCheckpointValidationAndDiagnostics:
    def test_calibrator_rejects_empty_and_nonfinite(self) -> None:
        cal = ScoreCalibrator()
        assert not cal.is_valid
        with pytest.raises(ValueError, match="empty"):
            cal.fit([])
        with pytest.raises(ValueError, match="finite"):
            cal.fit([0.1, math.nan])
        with pytest.raises(ValueError, match="finite"):
            cal.fit([0.1, math.inf])

    def test_save_rejects_empty_global_memory_bank(self, tmp_path: Path) -> None:
        scorer = _make_scorer(tile_weight=0.0)
        scorer._calibrator.fit([0.1, 0.2])  # noqa: SLF001
        with pytest.raises(ValueError, match="global memory bank is empty"):
            scorer.save(tmp_path / "bad.pt")

    def test_save_rejects_empty_tile_bank_when_enabled(self, tmp_path: Path) -> None:
        scorer = _make_scorer(tile_weight=0.5)
        scorer._bank.add(torch.randn(3, 8), is_night=False)  # noqa: SLF001
        scorer._calibrator.fit([0.1, 0.2])  # noqa: SLF001
        with pytest.raises(ValueError, match="tile memory bank is empty"):
            scorer.save(tmp_path / "bad_tile.pt")

    def test_save_rejects_empty_calibrator(self, tmp_path: Path) -> None:
        scorer = _make_scorer(tile_weight=0.5)
        scorer._bank.add(torch.randn(3, 8), is_night=False)  # noqa: SLF001
        scorer._tile_bank.add(torch.randn(12, 8), is_night=False)  # noqa: SLF001
        with pytest.raises(ValueError, match="calibrator"):
            scorer.save(tmp_path / "bad_cal.pt")

    def test_fit_memory_and_calibrator_save_load_with_metadata(self, tmp_path: Path) -> None:
        scorer = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        mem_frames = [(np.full((16, 16, 3), 20 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(6)]
        cal_frames = [(np.full((16, 16, 3), 25 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(4)]

        raw_dists, cal_scores = scorer.fit_memory_and_calibrator(mem_frames, cal_frames)
        assert len(raw_dists) == 4
        assert len(cal_scores) == 4
        assert scorer.is_calibrated

        diag = compute_calibration_diagnostics(
            domain="avenue_baseline",
            dataset="avenue",
            seed=42,
            calibration_fraction=0.25,
            time_conditioning_enabled=False,
            stride=6,
            max_frames_per_video=600,
            memory_videos=[Path("mem_01.avi")],
            calibration_videos=[Path("cal_01.avi")],
            memory_frames=len(mem_frames),
            calibration_frames=len(cal_frames),
            global_bank_size=scorer._bank.size(),  # noqa: SLF001
            tile_bank_size=scorer._tile_bank.size(),  # noqa: SLF001
            tile_weight=scorer.tile_weight,
            raw_distances=raw_dists,
            calibrated_scores=cal_scores,
            threshold=scorer.threshold,
        )
        assert diag.is_valid
        assert diag.memory_bank_valid
        assert diag.tile_bank_valid
        assert diag.calibrator_valid
        assert diag.global_bank_size == 6
        assert diag.tile_bank_size == 24
        assert diag.raw_distance_min <= diag.raw_distance_mean <= diag.raw_distance_max

        ckpt_path = scorer.save(
            tmp_path / "avenue_baseline.pt",
            metadata={"domain": "avenue_baseline", "dataset": "avenue"},
        )
        restored = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        restored.load_checkpoint(ckpt_path)
        assert restored.is_calibrated
        assert restored.metadata["domain"] == "avenue_baseline"
        assert restored.metadata["dataset"] == "avenue"

        probe = np.full((16, 16, 3), 200, dtype=np.uint8)
        assert restored.score_frame(probe, NEUTRAL_TS).raw_distance == pytest.approx(
            scorer.score_frame(probe, NEUTRAL_TS).raw_distance
        )

    def test_legacy_checkpoint_without_tile_bank_or_metadata_loads(self, tmp_path: Path) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        bank = TimeConditionedMemoryBank(max_per_bucket=10, use_time_conditioning=False)
        bank.add(torch.randn(3, 8), is_night=False)
        legacy_path = tmp_path / "legacy.pt"
        torch.save(
            {
                "head_state": head.state_dict(),
                "bank_state": bank.state_dict(),
                "calibrator": [0.05, 0.10, 0.20],
                "threshold": 0.9,
            },
            legacy_path,
        )

        scorer = NormalityScorer(
            encoder=_MeanEncoder(),
            head=ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8),
            memory_bank=TimeConditionedMemoryBank(),
        )
        scorer.load_checkpoint(legacy_path)
        assert scorer.tile_weight == 0.0
        assert scorer.is_calibrated
        assert scorer.metadata == {}


class TestWebManagerInferenceSafety:
    def test_head_only_checkpoint_disables_scorer_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        head_only_ckpt = tmp_path / "contrastive_head.pt"
        torch.save(
            {"head_state": head.state_dict(), "in_dim": 8, "hidden_dim": 16, "out_dim": 8},
            head_only_ckpt,
        )

        manager = WebRuntimeManager(
            normality_ckpt=head_only_ckpt,
            upload_dir=tmp_path / "uploads",
        )
        manager._head_ckpt = torch.load(head_only_ckpt, map_location="cpu", weights_only=False)  # noqa: SLF001
        manager._encoder = _MeanEncoder()  # type: ignore[assignment]  # noqa: SLF001

        cam = CameraConfig(id="cam_01", source="0")
        with caplog.at_level(logging.WARNING, logger="homeguard.web"):
            scorer, status = manager._build_scorer(cam)  # noqa: SLF001

        assert scorer is None
        assert status["calibrated"] is False
        assert status["status"] == "uncalibrated_head_only"
        assert any("rule-based detection remains active" in rec.message for rec in caplog.records)

        snap = manager.snapshot()
        assert snap["normality_calibrated"] is False
        assert "normality_status" in snap

    def test_empty_bank_checkpoint_disables_scorer_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        empty_bank = TimeConditionedMemoryBank(max_per_bucket=10, use_time_conditioning=False)
        bad_ckpt = tmp_path / "empty_bank.pt"
        torch.save(
            {
                "head_state": head.state_dict(),
                "bank_state": empty_bank.state_dict(),
                "in_dim": 8,
                "hidden_dim": 16,
                "out_dim": 8,
                "calibrator": [],
                "threshold": 0.95,
            },
            bad_ckpt,
        )

        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        manager._encoder = _MeanEncoder()  # type: ignore[assignment]  # noqa: SLF001

        cam = CameraConfig(id="cam_01", source="0", normality_checkpoint=str(bad_ckpt))
        with caplog.at_level(logging.WARNING, logger="homeguard.web"):
            scorer, status = manager._build_scorer(cam)  # noqa: SLF001

        assert scorer is None
        assert status["calibrated"] is False
        assert status["status"] == "uncalibrated_invalid"
        assert any("not valid" in rec.message for rec in caplog.records)

    def test_valid_calibrated_checkpoint_returns_operational_scorer(self, tmp_path: Path) -> None:
        trained = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        mem = [(np.full((16, 16, 3), 20 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(4)]
        cal = [(np.full((16, 16, 3), 22 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(2)]
        trained.fit_memory_and_calibrator(mem, cal)
        ckpt_path = trained.save(tmp_path / "cam_01.pt", metadata={"domain": "cam_01"})

        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        manager._encoder = _MeanEncoder()  # type: ignore[assignment]  # noqa: SLF001

        cam = CameraConfig(id="cam_01", source="0", normality_checkpoint=str(ckpt_path))
        scorer, status = manager._build_scorer(cam)  # noqa: SLF001

        assert scorer is not None
        assert scorer.is_calibrated
        assert status["calibrated"] is True
        assert status["status"] == "calibrated"
        assert status["domain"] == "cam_01"

    async def test_startup_with_head_only_checkpoint_sets_uncalibrated_snapshot(
        self, tmp_path: Path
    ) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        head_only_ckpt = tmp_path / "contrastive_head.pt"
        torch.save(
            {"head_state": head.state_dict(), "in_dim": 8, "hidden_dim": 16, "out_dim": 8},
            head_only_ckpt,
        )

        manager = WebRuntimeManager(
            normality_ckpt=head_only_ckpt,
            upload_dir=tmp_path / "uploads",
        )
        with patch("homeguard.web.manager.TorchvisionEncoder", return_value=_MeanEncoder()):
            await manager.startup()
        try:
            snap = manager.snapshot()
            assert snap["contrastive_head_loaded"] is True
            assert snap["normality_calibrated"] is False
            assert snap["normality_status"] == "uncalibrated_head_only"
        finally:
            await manager.shutdown()

    def test_snapshot_reflects_per_camera_calibrated_checkpoints(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from homeguard.web.manager import CameraSession

        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        manager._default_normality_status = {  # noqa: SLF001
            "calibrated": False,
            "status": "uncalibrated_head_only",
            "reason": "default checkpoint is head-only",
        }

        def _fake_session(cam_id: str, calibrated: bool, status: str) -> CameraSession:
            agent = MagicMock()
            agent.recorded_frames = []
            agent.frames_processed = 0
            agent.last_people_count = 0
            agent.last_normality_score = None
            agent.last_is_anomaly = False
            agent.is_running = True
            return CameraSession(
                config=CameraConfig(id=cam_id, source="0"),
                agent=agent,
                normality_status={"calibrated": calibrated, "status": status},
            )

        # All active cameras calibrated -> top-level status must be "calibrated"
        manager.sessions["cam_01"] = _fake_session("cam_01", True, "calibrated")
        snap_all = manager.snapshot()
        assert snap_all["normality_calibrated"] is True
        assert snap_all["normality_status"] == "calibrated"
        assert snap_all["normality_details"]["calibrated_camera_count"] == 1
        assert snap_all["normality_details"]["total_camera_count"] == 1
        assert snap_all["normality_details"]["default_normality_status"] == "uncalibrated_head_only"

        # Mixed calibrated + uncalibrated -> top-level status must be "partially_calibrated"
        manager.sessions["cam_02"] = _fake_session("cam_02", False, "uncalibrated_head_only")
        snap_mixed = manager.snapshot()
        assert snap_mixed["normality_calibrated"] is True
        assert snap_mixed["normality_status"] == "partially_calibrated"
        assert snap_mixed["normality_details"]["calibrated_camera_count"] == 1
        assert snap_mixed["normality_details"]["total_camera_count"] == 2

    def test_corrupt_and_malformed_checkpoints_fail_safely(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        corrupt_path = tmp_path / "corrupt.pt"
        corrupt_path.write_bytes(b"not-a-valid-torch-checkpoint")

        non_dict_path = tmp_path / "list.pt"
        torch.save([1, 2, 3], non_dict_path)

        malformed_path = tmp_path / "malformed.pt"
        torch.save({"bank_state": {"broken": True}}, malformed_path)

        manager = WebRuntimeManager(normality_ckpt=None, upload_dir=tmp_path / "uploads")
        manager._encoder = _MeanEncoder()  # type: ignore[assignment]  # noqa: SLF001

        for path in (corrupt_path, non_dict_path, malformed_path):
            caplog.clear()
            cam = CameraConfig(id="cam_01", source="0", normality_checkpoint=str(path))
            with caplog.at_level(logging.WARNING, logger="homeguard.web"):
                scorer, status = manager._build_scorer(cam)  # noqa: SLF001
            assert scorer is None
            assert status["calibrated"] is False
            assert status["status"] == "uncalibrated_invalid"
            assert status["reason"]
            assert any("rule-based detection remains active" in r.message for r in caplog.records)

    async def test_startup_with_corrupt_default_checkpoint_fails_safely(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        corrupt_path = tmp_path / "corrupt_default.pt"
        corrupt_path.write_bytes(b"garbage")

        manager = WebRuntimeManager(normality_ckpt=corrupt_path, upload_dir=tmp_path / "uploads")
        with caplog.at_level(logging.WARNING, logger="homeguard.web"):
            await manager.startup()
        try:
            snap = manager.snapshot()
            assert snap["contrastive_head_loaded"] is False
            assert snap["normality_calibrated"] is False
            assert snap["normality_status"] == "uncalibrated_invalid"
            assert snap["normality_details"]["reason"]
        finally:
            await manager.shutdown()

    async def test_startup_with_malformed_bank_checkpoint_never_reports_calibrated(
        self, tmp_path: Path
    ) -> None:
        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        empty_bank = TimeConditionedMemoryBank(max_per_bucket=10, use_time_conditioning=False)
        malformed_path = tmp_path / "empty_bank_default.pt"
        torch.save(
            {
                "head_state": head.state_dict(),
                "bank_state": empty_bank.state_dict(),
                "in_dim": 8,
                "hidden_dim": 16,
                "out_dim": 8,
                "calibrator": [],
                "threshold": 0.95,
            },
            malformed_path,
        )

        manager = WebRuntimeManager(normality_ckpt=malformed_path, upload_dir=tmp_path / "uploads")
        with patch("homeguard.web.manager.TorchvisionEncoder", return_value=_MeanEncoder()):
            await manager.startup()
        try:
            snap = manager.snapshot()
            assert snap["contrastive_head_loaded"] is True
            assert snap["normality_calibrated"] is False
            assert snap["normality_status"] == "uncalibrated_invalid"
            assert snap["normality_details"]["reason"]
        finally:
            await manager.shutdown()

    async def test_startup_with_valid_default_checkpoint_reports_calibrated(
        self, tmp_path: Path
    ) -> None:
        trained = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        mem = [(np.full((16, 16, 3), 20 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(4)]
        cal = [(np.full((16, 16, 3), 22 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(2)]
        trained.fit_memory_and_calibrator(mem, cal)
        valid_path = trained.save(tmp_path / "valid_default.pt", metadata={"domain": "default"})

        manager = WebRuntimeManager(normality_ckpt=valid_path, upload_dir=tmp_path / "uploads")
        with patch("homeguard.web.manager.TorchvisionEncoder", return_value=_MeanEncoder()):
            await manager.startup()
        try:
            snap = manager.snapshot()
            assert snap["contrastive_head_loaded"] is True
            assert snap["normality_calibrated"] is True
            assert snap["normality_status"] == "calibrated"
            assert snap["normality_details"]["global_bank_size"] == 4
        finally:
            await manager.shutdown()

    def test_calibration_distances_match_inference_combined_distance(self) -> None:
        for tile_weight in (0.0, 0.5):
            scorer = _make_scorer(tile_weight=tile_weight, use_time_conditioning=False)
            mem = [(np.full((16, 16, 3), 20 + i * 5, dtype=np.uint8), NEUTRAL_TS) for i in range(4)]
            cal = [(np.full((16, 16, 3), 30 + i * 5, dtype=np.uint8), NEUTRAL_TS) for i in range(3)]
            raw_dists, _ = scorer.fit_memory_and_calibrator(mem, cal)
            for (frame, ts), cal_dist in zip(cal, raw_dists, strict=True):
                res = scorer.score_frame(frame, ts)
                assert res.raw_distance == pytest.approx(round(cal_dist, 4))

    def test_random_head_and_invalid_metadata_rejected_on_load(self, tmp_path: Path) -> None:
        trained = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        mem = [(np.full((16, 16, 3), 20 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(4)]
        cal = [(np.full((16, 16, 3), 22 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(2)]
        trained.fit_memory_and_calibrator(mem, cal)

        random_ckpt = trained.save(
            tmp_path / "random_head.pt",
            metadata={"domain": "debug", "head_initialized": "random"},
        )
        invalid_head_init_ckpt = trained.save(
            tmp_path / "invalid_head_init.pt",
            metadata={"domain": "debug", "head_initialized": "unknown"},
        )
        trained_ckpt = trained.save(
            tmp_path / "trained_head.pt",
            metadata={"domain": "prod", "head_initialized": "checkpoint"},
        )

        # Corrupt metadata (non-dict)
        non_dict_meta_ckpt = tmp_path / "non_dict_meta.pt"
        payload = torch.load(trained_ckpt, map_location="cpu", weights_only=False)
        payload["metadata"] = "not-a-dict"
        torch.save(payload, non_dict_meta_ckpt)

        # Direct NormalityScorer.load_checkpoint() rejects random/invalid metadata by default
        loader = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        with pytest.raises(ValueError, match="randomly initialised"):
            loader.load_checkpoint(random_ckpt)
        with pytest.raises(ValueError, match="invalid head_initialized"):
            loader.load_checkpoint(invalid_head_init_ckpt)
        with pytest.raises(ValueError, match="expected dict"):
            loader.load_checkpoint(non_dict_meta_ckpt)

        # Explicit opt-in still allows loading for debugging
        loader.load_checkpoint(random_ckpt, allow_random_head=True)
        assert not loader.is_calibrated
        assert not loader.is_head_metadata_valid

        # Valid trained checkpoint loads cleanly
        loader.load_checkpoint(trained_ckpt)
        assert loader.is_calibrated
        assert loader.is_head_metadata_valid

    async def test_web_manager_default_and_per_camera_reject_random_head(
        self, tmp_path: Path
    ) -> None:
        trained = _make_scorer(tile_weight=0.5, use_time_conditioning=False)
        mem = [(np.full((16, 16, 3), 20 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(4)]
        cal = [(np.full((16, 16, 3), 22 + i, dtype=np.uint8), NEUTRAL_TS) for i in range(2)]
        trained.fit_memory_and_calibrator(mem, cal)

        random_ckpt = trained.save(
            tmp_path / "random_head.pt",
            metadata={"domain": "debug", "head_initialized": "random"},
        )
        trained_ckpt = trained.save(
            tmp_path / "trained_head.pt",
            metadata={"domain": "prod", "head_initialized": "checkpoint"},
        )

        # Default checkpoint path rejects random head
        manager = WebRuntimeManager(normality_ckpt=random_ckpt, upload_dir=tmp_path / "uploads")
        with patch("homeguard.web.manager.TorchvisionEncoder", return_value=_MeanEncoder()):
            await manager.startup()
        try:
            snap = manager.snapshot()
            assert snap["normality_calibrated"] is False
            assert snap["normality_status"] == "uncalibrated_invalid"
            assert "randomly initialised" in snap["normality_details"]["reason"]

            # Per-camera path enforces the exact same rejection
            bad_cam = CameraConfig(id="cam_bad", source="0", normality_checkpoint=str(random_ckpt))
            scorer_bad, status_bad = manager._build_scorer(bad_cam)  # noqa: SLF001
            assert scorer_bad is None
            assert status_bad["calibrated"] is False
            assert status_bad["status"] == "uncalibrated_invalid"
            assert "randomly initialised" in status_bad["reason"]

            # Valid trained checkpoint succeeds on per-camera path
            ok_cam = CameraConfig(id="cam_ok", source="0", normality_checkpoint=str(trained_ckpt))
            scorer_ok, status_ok = manager._build_scorer(ok_cam)  # noqa: SLF001
            assert scorer_ok is not None
            assert scorer_ok.is_calibrated
            assert status_ok["calibrated"] is True
            assert status_ok["status"] == "calibrated"
        finally:
            await manager.shutdown()


class TestDINOv2CalibrationCLI:
    @staticmethod
    def _write_dummy_video(path: Path, color: tuple[int, int, int], num_frames: int = 12) -> None:
        import cv2  # noqa: PLC0415

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(str(path), fourcc, 6.0, (64, 64))
        assert writer.isOpened()
        frame = np.full((64, 64, 3), color, dtype=np.uint8)
        try:
            for _ in range(num_frames):
                writer.write(frame)
        finally:
            writer.release()

    @staticmethod
    def _make_mock_dinov2_encoder() -> DINOv2Encoder:
        import torch.nn as nn  # noqa: PLC0415

        from homeguard.normality.dinov2 import DINOV2_EMBEDDING_DIM, DINOv2Encoder  # noqa: PLC0415

        class _ColorStub(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                means = x.mean(dim=(2, 3))
                out = torch.zeros(
                    (x.shape[0], DINOV2_EMBEDDING_DIM), dtype=torch.float32, device=x.device
                )
                out[:, :3] = means
                out[:, 3] = 1.0
                return out

        return DINOv2Encoder(device="cpu", input_size=224, backbone=_ColorStub())

    def test_default_encoder_and_tile_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, _resolve_tile_weight  # noqa: PLC0415

        monkeypatch.setattr(sys, "argv", ["calibrate_camera.py", "--domain", "test_cam"])
        args = _parse_args()
        assert args.encoder == "mobilenet"
        assert args.tile_weight is None
        assert _resolve_tile_weight("mobilenet", None) == 0.5
        assert _resolve_tile_weight("dinov2", None) == 0.0
        assert _resolve_tile_weight("dinov2", 0.25) == 0.25

        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            _resolve_tile_weight("dinov2", -0.1)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            _resolve_tile_weight("mobilenet", 1.5)

    def test_dinov2_rejects_head_ckpt_and_allow_random_head(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, calibrate  # noqa: PLC0415

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "dinov2",
                "--domain",
                "d1",
                "--head-ckpt",
                str(tmp_path / "head.pt"),
            ],
        )
        with pytest.raises(ValueError, match="--head-ckpt is only valid"):
            calibrate(_parse_args())

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "dinov2",
                "--domain",
                "d1",
                "--allow-random-head",
            ],
        )
        with pytest.raises(ValueError, match="--allow-random-head"):
            calibrate(_parse_args())

        # MobileNet still requires --head-ckpt unless --allow-random-head is set.
        monkeypatch.setattr(
            sys,
            "argv",
            ["calibrate_camera.py", "--encoder", "mobilenet", "--domain", "m1"],
        )
        with pytest.raises(ValueError, match="--head-ckpt is required"):
            calibrate(_parse_args())

    def test_mocked_dinov2_calibration_roundtrip_and_diagnostics(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import json  # noqa: PLC0415
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, calibrate  # noqa: PLC0415
        from homeguard.normality import DINOv2AppearanceScorer  # noqa: PLC0415
        from homeguard.normality.dinov2 import DINOV2_COMMIT_SHA, DINOV2_MODEL_NAME  # noqa: PLC0415

        vid_dir = tmp_path / "avenue" / "training_videos"
        vid_dir.mkdir(parents=True)
        for i in range(4):
            self._write_dummy_video(vid_dir / f"v_{i:02d}.mp4", (30 + i * 5, 30, 30))

        out_ckpt = tmp_path / "out" / "avenue_dinov2.pt"
        out_diag = tmp_path / "out" / "avenue_dinov2.diagnostics.json"
        mock_encoder = self._make_mock_dinov2_encoder()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "dinov2",
                "--domain",
                "avenue_dinov2",
                "--dataset",
                "avenue",
                "--video-dir",
                str(vid_dir),
                "--stride",
                "6",
                "--max-frames-per-video",
                "2",
                "--seed",
                "42",
                "--output",
                str(out_ckpt),
                "--diagnostics-output",
                str(out_diag),
            ],
        )

        with patch("calibrate_camera.DINOv2Encoder", return_value=mock_encoder) as mock_cls:
            saved_path = calibrate(_parse_args())

        mock_cls.assert_called_once_with(device="cpu", input_size=518, interpolation="INTER_CUBIC")
        assert saved_path == out_ckpt
        assert out_ckpt.is_file()
        assert out_diag.is_file()

        diag = json.loads(out_diag.read_text(encoding="utf-8"))
        assert diag["encoder"] == "dinov2"
        assert diag["device"] == "cpu"
        assert diag["domain"] == "avenue_dinov2"
        assert diag["dataset"] == "avenue"
        assert diag["seed"] == 42
        assert diag["tile_weight"] == 0.0
        assert diag["tile_bank_size"] == 0
        assert diag["global_bank_size"] > 0
        assert diag["is_valid"] is True
        assert set(diag["memory_videos"]).isdisjoint(set(diag["calibration_videos"]))

        # Verify strict DINOv2AppearanceScorer loader accepts the generated checkpoint.
        raw_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        meta = raw_ckpt["metadata"]
        assert meta["encoder_type"] == "dinov2"
        assert meta["model_name"] == DINOV2_MODEL_NAME
        assert meta["commit_sha"] == DINOV2_COMMIT_SHA
        assert meta["embedding_dim"] == 384

        restored = DINOv2AppearanceScorer.from_checkpoint(out_ckpt, encoder=mock_encoder)
        assert restored.is_calibrated
        assert restored.tile_weight == 0.0

    def test_dinov2_calibration_failure_does_not_save_checkpoint(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, calibrate  # noqa: PLC0415

        vid_dir = tmp_path / "custom"
        vid_dir.mkdir(parents=True)
        self._write_dummy_video(vid_dir / "v1.mp4", (20, 20, 20))
        self._write_dummy_video(vid_dir / "v2.mp4", (25, 25, 25))

        out_ckpt = tmp_path / "should_not_exist.pt"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "dinov2",
                "--domain",
                "fail_test",
                "--video-dir",
                str(vid_dir),
                "--output",
                str(out_ckpt),
            ],
        )

        with (
            patch(
                "calibrate_camera.DINOv2Encoder",
                side_effect=RuntimeError("hub rate limit"),
            ),
            pytest.raises(RuntimeError, match="hub rate limit"),
        ):
            calibrate(_parse_args())

        assert not out_ckpt.exists()

    def test_mobilenet_calibration_cli_remains_compatible(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import json  # noqa: PLC0415
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, calibrate  # noqa: PLC0415

        vid_dir = tmp_path / "mobilenet_vids"
        vid_dir.mkdir(parents=True)
        self._write_dummy_video(vid_dir / "v1.mp4", (20, 20, 20))
        self._write_dummy_video(vid_dir / "v2.mp4", (30, 30, 30))

        head = ContrastiveHead(in_dim=8, hidden_dim=16, out_dim=8)
        head_path = tmp_path / "head.pt"
        torch.save(
            {"head_state": head.state_dict(), "in_dim": 8, "hidden_dim": 16, "out_dim": 8},
            head_path,
        )

        out_ckpt = tmp_path / "mobilenet_cal.pt"
        out_diag = tmp_path / "mobilenet_cal.diagnostics.json"

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--domain",
                "mobilenet_cam",
                "--video-dir",
                str(vid_dir),
                "--head-ckpt",
                str(head_path),
                "--stride",
                "6",
                "--max-frames-per-video",
                "2",
                "--output",
                str(out_ckpt),
                "--diagnostics-output",
                str(out_diag),
            ],
        )

        with patch("calibrate_camera.TorchvisionEncoder", return_value=_MeanEncoder()):
            saved_path = calibrate(_parse_args())

        assert saved_path == out_ckpt
        assert out_ckpt.is_file()
        diag = json.loads(out_diag.read_text(encoding="utf-8"))
        assert diag["encoder"] == "mobilenet"
        assert diag["tile_weight"] == 0.5
        assert diag["is_valid"] is True

        raw_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        assert raw_ckpt["metadata"]["head_initialized"] == "checkpoint"

    def test_device_resolution_auto_cpu_and_cuda(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, _resolve_device  # noqa: PLC0415

        monkeypatch.setattr(sys, "argv", ["calibrate_camera.py", "--domain", "d1"])
        assert _parse_args().device == "auto"

        # auto -> cpu when CUDA unavailable
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert _resolve_device("auto") == "cpu"
        assert _resolve_device("cpu") == "cpu"
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            _resolve_device("cuda")

        # auto -> cuda when CUDA available (mocked)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert _resolve_device("auto") == "cuda"
        assert _resolve_device("cuda") == "cuda"
        assert _resolve_device("cpu") == "cpu"

    def test_dinov2_calibration_passes_mocked_cuda_device(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import json  # noqa: PLC0415
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, calibrate  # noqa: PLC0415

        vid_dir = tmp_path / "cuda_vids"
        vid_dir.mkdir(parents=True)
        self._write_dummy_video(vid_dir / "v1.mp4", (20, 20, 20))
        self._write_dummy_video(vid_dir / "v2.mp4", (30, 30, 30))

        out_ckpt = tmp_path / "cuda_dinov2.pt"
        out_diag = tmp_path / "cuda_dinov2.diagnostics.json"
        mock_encoder = self._make_mock_dinov2_encoder()

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "dinov2",
                "--device",
                "auto",
                "--domain",
                "cuda_cam",
                "--video-dir",
                str(vid_dir),
                "--stride",
                "6",
                "--max-frames-per-video",
                "2",
                "--output",
                str(out_ckpt),
                "--diagnostics-output",
                str(out_diag),
            ],
        )

        with patch("calibrate_camera.DINOv2Encoder", return_value=mock_encoder) as mock_cls:
            calibrate(_parse_args())

        mock_cls.assert_called_once_with(device="cuda", input_size=518, interpolation="INTER_CUBIC")
        diag = json.loads(out_diag.read_text(encoding="utf-8"))
        assert diag["device"] == "cuda"
        raw_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        assert raw_ckpt["metadata"]["calibration_config"]["device"] == "cuda"

    def test_dinov2_cli_accepts_v51_preprocessing_and_mobilenet_rejects_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from calibrate_camera import _parse_args, calibrate  # noqa: PLC0415

        vid_dir = tmp_path / "v51_vids"
        vid_dir.mkdir(parents=True)
        self._write_dummy_video(vid_dir / "v1.mp4", (20, 20, 20))
        self._write_dummy_video(vid_dir / "v2.mp4", (30, 30, 30))

        out_ckpt = tmp_path / "v51_dinov2.pt"
        mock_encoder = self._make_mock_dinov2_encoder()
        mock_encoder._interpolation = "INTER_LINEAR"  # noqa: SLF001

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "dinov2",
                "--device",
                "cpu",
                "--input-size",
                "224",
                "--interpolation",
                "INTER_LINEAR",
                "--domain",
                "v51_cam",
                "--video-dir",
                str(vid_dir),
                "--stride",
                "6",
                "--max-frames-per-video",
                "2",
                "--output",
                str(out_ckpt),
            ],
        )
        with patch("calibrate_camera.DINOv2Encoder", return_value=mock_encoder) as mock_cls:
            calibrate(_parse_args())

        mock_cls.assert_called_once_with(device="cpu", input_size=224, interpolation="INTER_LINEAR")
        raw_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        assert raw_ckpt["metadata"]["input_size"] == 224
        assert raw_ckpt["metadata"]["preprocessing"]["interpolation"] == "INTER_LINEAR"
        assert raw_ckpt["metadata"]["calibration_config"]["input_size"] == 224
        assert raw_ckpt["metadata"]["calibration_config"]["interpolation"] == "INTER_LINEAR"

        # MobileNet rejects DINOv2-only preprocessing flags.
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "mobilenet",
                "--domain",
                "m1",
                "--input-size",
                "224",
            ],
        )
        with pytest.raises(ValueError, match="--input-size is only supported"):
            calibrate(_parse_args())

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "calibrate_camera.py",
                "--encoder",
                "mobilenet",
                "--domain",
                "m1",
                "--interpolation",
                "INTER_LINEAR",
            ],
        )
        with pytest.raises(ValueError, match="--interpolation is only supported"):
            calibrate(_parse_args())
