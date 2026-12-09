"""Tests for single-backward-pass LayerCAM and contrastive Finer-CAM."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from seewhodis import CNNAdapter, LayerCAMAnalyzer, ViTAdapter


class _TwoFeatureCNN(nn.Module):
    """Maps RGB channels directly to spatial channels so gradients can be inspected cleanly."""

    def __init__(self) -> None:
        super().__init__()
        self.stage1 = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.stage1.weight.zero_()
            self.stage1.weight[0, 0, 0, 0] = 1.0  # Channel 0: Red (unique target)
            self.stage1.weight[1, 1, 0, 0] = 1.0  # Channel 1: Green (shared confuser)
            self.stage1.weight[2, 2, 0, 0] = 1.0  # Channel 2: Blue (neutral carrier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stage1(x)
        return feat.mean(dim=(2, 3))


def test_layercam_shapes_nonnegative_and_layer_filtering() -> None:
    model = _TwoFeatureCNN()
    adapter = CNNAdapter(model)
    cam = LayerCAMAnalyzer(adapter, normalize_mode="per_layer")

    x = torch.rand(2, 3, 16, 16)
    target = torch.tensor([1.0, 0.0, 0.0])
    res = cam.attribute(x, target_vec=target, layers=["stage1"])

    assert list(res.maps.keys()) == ["stage1"]
    hm = res.maps["stage1"]
    assert tuple(hm.shape) == (2, 16, 16)
    assert float(hm.min().item()) >= 0.0
    assert float(hm.max().item()) <= 1.0 + 1e-6


def test_finercam_suppresses_shared_confuser_region() -> None:
    model = _TwoFeatureCNN()
    adapter = CNNAdapter(model)
    cam = LayerCAMAnalyzer(adapter, normalize_mode="global")

    # Left half carries unique target signal (Red), right half carries shared confuser (Green)
    x = torch.zeros(1, 3, 16, 16)
    x[:, 0, :, :8] = 0.4
    x[:, 1, :, 8:] = 0.4
    x[:, 2, :, :] = 1.0

    target_vec = torch.tensor([1.0, 1.0, 0.0])
    confuser_vec = torch.tensor([0.0, 1.0, 0.0])

    plain_map = cam.attribute(
        x, target_vec=target_vec, confuser_vec=confuser_vec, alpha=0.0
    ).maps["stage1"][0]
    finer_map = cam.attribute(
        x, target_vec=target_vec, confuser_vec=confuser_vec, alpha=1.0
    ).maps["stage1"][0]

    right_plain = float(plain_map[:, 8:].mean().item())
    right_finer = float(finer_map[:, 8:].mean().item())
    left_finer = float(finer_map[:, :8].mean().item())

    assert right_plain > 0.5
    assert right_finer < 0.05
    assert left_finer > 0.8


def test_gradcam_mode_uses_global_channel_weights() -> None:
    model = _TwoFeatureCNN()
    adapter = CNNAdapter(model)
    gradcam = LayerCAMAnalyzer(adapter, cam_mode="gradcam", normalize_mode="per_layer")

    x = torch.zeros(1, 3, 16, 16)
    x[:, 0, :, :8] = 0.8
    x[:, 2, :, :] = 1.0
    res = gradcam.attribute(x, target_vec=torch.tensor([1.0, 0.0, 0.0]))
    hm = res.maps["stage1"][0]
    assert float(hm[:, :8].mean().item()) > 0.9
    assert float(hm[:, 8:].mean().item()) < 0.05


def test_selfnorm_warns_on_l2_normalized_outputs() -> None:
    class _L2NormCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.normalize(self.stage1(x).mean(dim=(2, 3)), p=2, dim=-1)

    adapter = CNNAdapter(_L2NormCNN())
    cam = LayerCAMAnalyzer(adapter)
    x = torch.rand(1, 3, 8, 8)
    with pytest.warns(UserWarning, match="already L2-normalized"):
        cam.attribute(x)


def test_signed_layercam_and_auto_mode_avoid_blank_vit_maps() -> None:
    """Signed residual ViT (-grad * -act > 0) collapses in raw layercam, works in signed/auto."""

    class _SignedResidualViT(nn.Module):
        def __init__(self, dim: int = 4) -> None:
            super().__init__()
            self.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4, bias=False)
            with torch.no_grad():
                self.proj.weight.zero_()
                # Negative embedding on red patches; second block preserves negative residual slope
                self.proj.weight[0, 0, 0, 0] = -1.0
                self.proj.weight[1, 1, 0, 0] = 1.0
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.blocks = nn.ModuleList([nn.Identity()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patches = self.proj(x).flatten(2).transpose(1, 2)
            tokens = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), patches], dim=1)
            tokens = self.blocks[0](tokens)
            # Invert channel 0 so output[0] increases when residual tokens[:, 1:, 0] are negative
            pooled = tokens[:, 1:, :].mean(dim=1)
            return torch.stack([-pooled[:, 0], pooled[:, 1], pooled[:, 2], pooled[:, 3]], dim=-1)

    model = _SignedResidualViT()
    vit_adapter = ViTAdapter(model)

    x = torch.zeros(1, 3, 16, 16)
    x[:, 0, :8, :8] = 2.0  # Top-left quadrant (4/16 patches) drives (-act) * (-grad) > 0
    x[:, 1, :, :] = 1.0  # Orthogonal channel ensures non-zero CosineTarget gradient
    target = torch.tensor([1.0, 0.0, 0.0, 0.0])

    # Classic layercam zeroes out negative gradient * negative activation and collapses to blank
    raw_res = LayerCAMAnalyzer(vit_adapter, cam_mode="layercam").attribute(x, target_vec=target)
    assert float(raw_res.maps["blocks.0"].max().item()) == 0.0

    # signed_layercam, layercam_abs, and auto (on BN_CLS_HW) recover the top-left quadrant cleanly
    for mode in ("signed_layercam", "layercam_abs", "auto"):
        res = LayerCAMAnalyzer(vit_adapter, cam_mode=mode).attribute(x, target_vec=target)
        hm = res.maps["blocks.0"][0]
        assert float(hm[:8, :8].mean().item()) > 0.8
        assert float(hm[8:, 8:].mean().item()) < 0.05
        assert res.layer_stats["blocks.0"]["nonzero_frac"] > 0.1

    # CNN BCHW still resolves cam_mode="auto" to classic layercam behavior
    cnn_adapter = CNNAdapter(_TwoFeatureCNN())
    res_cnn = LayerCAMAnalyzer(cnn_adapter, cam_mode="auto").attribute(
        x[:, :, :8, :8], target_vec=torch.tensor([1.0, 0.0, 0.0])
    )
    assert tuple(res_cnn.maps["stage1"].shape) == (1, 8, 8)
