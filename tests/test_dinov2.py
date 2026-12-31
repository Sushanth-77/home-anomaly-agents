"""Unit tests for the standalone frozen DINOv2 ViT-S/14 feature encoder.

All tests use a small injected fake backbone or mocked loader and never
download pretrained weights from the internet.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from homeguard.normality.dinov2 import (
    DINOV2_COMMIT_SHA,
    DINOV2_EMBEDDING_DIM,
    DINOV2_INPUT_SIZE,
    DINOV2_MEAN,
    DINOV2_MODEL_NAME,
    DINOV2_REPO,
    DINOV2_STD,
    DINOv2Encoder,
)


class _DummyDINOv2Backbone(nn.Module):
    """Minimal ViT-S/14 stub returning deterministic (B, 384) CLS tensors."""

    def __init__(self, output_value: float | None = None, as_dict: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(3, DINOV2_EMBEDDING_DIM)
        self.output_value = output_value
        self.as_dict = as_dict
        self.last_input: torch.Tensor | None = None
        self.was_training_during_forward: bool | None = None
        self.grad_enabled_during_forward: bool | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        self.last_input = x.detach().clone()
        self.was_training_during_forward = self.training
        self.grad_enabled_during_forward = torch.is_grad_enabled()
        if self.output_value is not None:
            out = torch.full(
                (x.shape[0], DINOV2_EMBEDDING_DIM),
                self.output_value,
                dtype=torch.float32,
                device=x.device,
            )
        else:
            pooled = x.mean(dim=(2, 3))
            out = self.proj(pooled)
        if self.as_dict:
            return {"x_norm_clstoken": out}
        return out


class TestDINOv2Encoder:
    def test_single_frame_output_dimension_and_dtype(self) -> None:
        backbone = _DummyDINOv2Backbone()
        encoder = DINOv2Encoder(backbone=backbone, input_size=224)
        frame = np.zeros((64, 80, 3), dtype=np.uint8)

        feat = encoder.encode(frame)

        assert encoder.embedding_dim == DINOV2_EMBEDDING_DIM == 384
        assert feat.shape == (384,)
        assert feat.dtype == torch.float32
        assert feat.device.type == "cpu"
        assert torch.isfinite(feat).all()

    def test_batch_output_shape(self) -> None:
        backbone = _DummyDINOv2Backbone()
        encoder = DINOv2Encoder(backbone=backbone, input_size=224)
        frames = [
            np.full((32, 32, 3), 10, dtype=np.uint8),
            np.full((48, 64, 3), 120, dtype=np.uint8),
            np.full((64, 48, 3), 240, dtype=np.uint8),
        ]

        feats = encoder.encode_batch(frames)

        assert feats.shape == (3, 384)
        assert feats.dtype == torch.float32
        assert torch.isfinite(feats).all()

    def test_dict_cls_token_output_supported(self) -> None:
        backbone = _DummyDINOv2Backbone(as_dict=True)
        encoder = DINOv2Encoder(backbone=backbone, input_size=224)
        frame = np.zeros((32, 32, 3), dtype=np.uint8)

        feat = encoder.encode(frame)
        assert feat.shape == (384,)
        assert torch.isfinite(feat).all()

    def test_cpu_inference_runs_in_eval_and_inference_mode(self) -> None:
        backbone = _DummyDINOv2Backbone()
        backbone.train()
        encoder = DINOv2Encoder(device="cpu", backbone=backbone, input_size=224)

        assert encoder.device == torch.device("cpu")
        assert not backbone.training
        assert all(not p.requires_grad for p in backbone.parameters())

        _ = encoder.encode(np.zeros((32, 32, 3), dtype=np.uint8))

        assert backbone.was_training_during_forward is False
        assert backbone.grad_enabled_during_forward is False

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_inference_when_available(self) -> None:
        backbone = _DummyDINOv2Backbone()
        encoder = DINOv2Encoder(device="cuda", backbone=backbone, input_size=224)

        feat = encoder.encode(np.zeros((32, 32, 3), dtype=np.uint8))

        assert encoder.device.type == "cuda"
        assert feat.shape == (384,)
        assert feat.device.type == "cpu"
        assert torch.isfinite(feat).all()

    def test_cuda_request_without_cuda_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            DINOv2Encoder(device="cuda", backbone=_DummyDINOv2Backbone())

    def test_bgr_to_rgb_and_imagenet_normalization(self) -> None:
        backbone = _DummyDINOv2Backbone()
        encoder = DINOv2Encoder(backbone=backbone, input_size=224)
        # Pure red in BGR is (B=0, G=0, R=255) -> RGB must be (R=1.0, G=0.0, B=0.0).
        bgr_red = np.zeros((32, 32, 3), dtype=np.uint8)
        bgr_red[:, :, 2] = 255

        _ = encoder.encode(bgr_red)

        assert backbone.last_input is not None
        assert backbone.last_input.shape == (1, 3, 224, 224)
        expected_r = (1.0 - DINOV2_MEAN[0]) / DINOV2_STD[0]
        expected_g = (0.0 - DINOV2_MEAN[1]) / DINOV2_STD[1]
        expected_b = (0.0 - DINOV2_MEAN[2]) / DINOV2_STD[2]
        assert backbone.last_input[0, 0].mean().item() == pytest.approx(expected_r, abs=1e-4)
        assert backbone.last_input[0, 1].mean().item() == pytest.approx(expected_g, abs=1e-4)
        assert backbone.last_input[0, 2].mean().item() == pytest.approx(expected_b, abs=1e-4)

    def test_preprocess_frame_matches_default_input_size(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone())
        assert encoder.input_size == DINOV2_INPUT_SIZE == 518
        tensor = encoder.preprocess_frame(np.zeros((64, 48, 3), dtype=np.uint8))
        assert tensor.shape == (3, 518, 518)
        assert tensor.dtype == torch.float32

    def test_non_finite_output_raises(self) -> None:
        backbone = _DummyDINOv2Backbone(output_value=float("nan"))
        encoder = DINOv2Encoder(backbone=backbone, input_size=224)

        with pytest.raises(ValueError, match="non-finite"):
            encoder.encode(np.zeros((32, 32, 3), dtype=np.uint8))

    def test_invalid_output_dim_raises(self) -> None:
        class _WrongDimBackbone(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros((x.shape[0], 128), dtype=torch.float32)

        encoder = DINOv2Encoder(backbone=_WrongDimBackbone(), input_size=224)
        with pytest.raises(ValueError, match="384"):
            encoder.encode(np.zeros((32, 32, 3), dtype=np.uint8))

    def test_invalid_input_dimensions_raise(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=224)

        with pytest.raises(ValueError, match="3-D"):
            encoder.encode(np.zeros((32, 32), dtype=np.uint8))
        with pytest.raises(ValueError, match="3-channel"):
            encoder.encode(np.zeros((32, 32, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="positive"):
            encoder.encode(np.zeros((0, 32, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="divisible by 14"):
            DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=225)

    def test_empty_batch_raises(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=224)
        with pytest.raises(ValueError, match="empty"):
            encoder.encode_batch([])

    def test_model_loader_failure_does_not_fallback_to_random(self) -> None:
        def _failing_loader(repo: str, model_name: str) -> nn.Module:
            raise OSError(f"offline: cannot fetch {repo}/{model_name}")

        with pytest.raises(RuntimeError, match="Refusing to fall back to random weights"):
            DINOv2Encoder(model_loader=_failing_loader)

    def test_model_loader_called_with_expected_identifier_and_no_download(self) -> None:
        calls: list[tuple[str, str]] = []

        def _fake_loader(repo: str, model_name: str) -> nn.Module:
            calls.append((repo, model_name))
            return _DummyDINOv2Backbone()

        encoder = DINOv2Encoder(model_loader=_fake_loader, input_size=224)

        assert calls == [(DINOV2_REPO, DINOV2_MODEL_NAME)]
        assert encoder.repo == f"facebookresearch/dinov2:{DINOV2_COMMIT_SHA}"
        assert len(DINOV2_COMMIT_SHA) == 40
        assert encoder.model_name == "dinov2_vits14"

    def test_valid_uint8_and_float32_in_unit_range_match(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=224)
        frame_u8 = np.full((32, 48, 3), 127, dtype=np.uint8)
        frame_f32 = frame_u8.astype(np.float32) / 255.0

        t_u8 = encoder.preprocess_frame(frame_u8)
        t_f32 = encoder.preprocess_frame(frame_f32)

        assert torch.allclose(t_u8, t_f32, atol=1e-6)
        assert encoder.encode(frame_u8).shape == (384,)
        assert encoder.encode(frame_f32).shape == (384,)

    def test_float_values_outside_unit_range_raise(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=224)

        below_zero = np.full((16, 16, 3), -0.01, dtype=np.float32)
        above_one = np.full((16, 16, 3), 1.01, dtype=np.float32)

        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            encoder.preprocess_frame(below_zero)
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            encoder.preprocess_frame(above_one)

    def test_float_nan_and_inf_raise(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=224)

        with_nan = np.zeros((16, 16, 3), dtype=np.float32)
        with_nan[0, 0, 0] = np.nan
        with_inf = np.zeros((16, 16, 3), dtype=np.float32)
        with_inf[0, 0, 0] = np.inf

        with pytest.raises(ValueError, match="non-finite"):
            encoder.preprocess_frame(with_nan)
        with pytest.raises(ValueError, match="non-finite"):
            encoder.preprocess_frame(with_inf)

    def test_unsupported_integer_dtype_raises(self) -> None:
        encoder = DINOv2Encoder(backbone=_DummyDINOv2Backbone(), input_size=224)

        for dtype in (np.uint16, np.int16, np.int32):
            frame = np.zeros((16, 16, 3), dtype=dtype)
            with pytest.raises(ValueError, match="Unsupported input frame dtype"):
                encoder.preprocess_frame(frame)

    def test_preprocess_frame_and_encode_batch_are_consistent(self) -> None:
        backbone = _DummyDINOv2Backbone()
        encoder = DINOv2Encoder(backbone=backbone, input_size=224)
        frames: list[np.ndarray] = [
            np.full((24, 32, 3), 30, dtype=np.uint8),
            np.full((40, 20, 3), 0.75, dtype=np.float32),
        ]

        expected_batch = torch.stack([encoder.preprocess_frame(f) for f in frames], dim=0)
        _ = encoder.encode_batch(frames)

        assert backbone.last_input is not None
        assert torch.allclose(backbone.last_input, expected_batch, atol=1e-6)

    def test_default_and_explicit_v51_preprocessing_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import cv2  # noqa: PLC0415

        calls: list[tuple[tuple[int, int], int]] = []
        orig_resize = cv2.resize

        def _spy_resize(
            src: np.ndarray, dsize: tuple[int, int], *args: object, **kwargs: object
        ) -> np.ndarray:
            interp = kwargs.get("interpolation", -1)
            calls.append((dsize, int(interp) if isinstance(interp, int) else -1))
            return orig_resize(src, dsize, *args, **kwargs)  # type: ignore[call-overload,no-any-return]

        monkeypatch.setattr(cv2, "resize", _spy_resize)

        default_enc = DINOv2Encoder(backbone=_DummyDINOv2Backbone())
        assert default_enc.input_size == 518
        assert default_enc.interpolation == "INTER_CUBIC"
        default_enc.preprocess_frame(np.zeros((64, 48, 3), dtype=np.uint8))

        v51_enc = DINOv2Encoder(
            backbone=_DummyDINOv2Backbone(),
            input_size=224,
            interpolation="INTER_LINEAR",
        )
        assert v51_enc.input_size == 224
        assert v51_enc.interpolation == "INTER_LINEAR"
        v51_enc.preprocess_frame(np.zeros((64, 48, 3), dtype=np.uint8))

        assert calls == [((518, 518), cv2.INTER_CUBIC), ((224, 224), cv2.INTER_LINEAR)]

        with pytest.raises(ValueError, match="Unsupported interpolation"):
            DINOv2Encoder(backbone=_DummyDINOv2Backbone(), interpolation="INTER_NEAREST")
