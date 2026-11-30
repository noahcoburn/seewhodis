"""Tests for VisionJLensAnalyzer exact linearity recovery, erank, caching, and sketching."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from seewhodis import CNNAdapter, VisionJLensAnalyzer, ViTAdapter


class _ExactLinearProjNet(nn.Module):
    """Exact linear network z = W * GAP(stage1(x)) + b after stage1."""

    def __init__(self, in_ch: int = 8, out_dim: int = 6) -> None:
        super().__init__()
        self.stage1 = nn.Conv2d(3, in_ch, kernel_size=3, padding=1)
        self.proj = nn.Linear(in_ch, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stage1(x)
        pooled = h.mean(dim=(2, 3))
        return self.proj(pooled)


class _LinearViTNet(nn.Module):
    """Isotropic linear ViT verifying CLS preservation under channel delta perturbation."""

    def __init__(self, dim: int = 8, out_dim: int = 4) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.ModuleList([nn.Identity()])
        self.proj = nn.Linear(dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patch(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), patches], dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.proj(tokens[:, 1:, :].mean(dim=1))


def test_jlens_exact_linearity_recovery_and_zero_continuation() -> None:
    torch.manual_seed(0)
    model = _ExactLinearProjNet(in_ch=8, out_dim=6)
    adapter = CNNAdapter(model)
    jlens = VisionJLensAnalyzer(adapter)

    calib_batches = [torch.randn(8, 3, 16, 16) for _ in range(4)]
    jlens.fit(calib_batches, chunk_size=4)

    j_bar = jlens.state.jacobians["stage1"]  # type: ignore[union-attr]
    w_true = model.proj.weight.detach().cpu()
    max_err = float((j_bar - w_true).abs().max().item())
    assert max_err < 1e-5

    probe = torch.randn(5, 3, 16, 16)
    with torch.no_grad():
        true_out = F.normalize(model(probe), p=2, dim=-1)
    projected = jlens.project_embeddings(probe, center=True, l2_normalize=True)["stage1"]
    cos_agree = float((true_out * projected).sum(dim=-1).min().item())
    assert cos_agree >= 0.99999

    ranks = jlens.effective_ranks()
    assert 1.0 <= ranks["stage1"] <= min(6, 8)


def test_jlens_save_load_and_vit_cls_preservation(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _LinearViTNet(dim=8, out_dim=4)
    adapter = ViTAdapter(model)
    jlens = VisionJLensAnalyzer(adapter)

    calib = [torch.randn(6, 3, 16, 16) for _ in range(2)]
    lens_path = tmp_path / "vit_lens.pt"
    jlens.fit(calib, cache_path=lens_path)

    j_bar = jlens.state.jacobians["blocks.0"]  # type: ignore[union-attr]
    assert float((j_bar - model.proj.weight.detach().cpu()).abs().max().item()) < 1e-5

    reloaded = VisionJLensAnalyzer.from_file(adapter, lens_path)
    probe = torch.randn(2, 3, 16, 16)
    target = torch.randn(4)
    m1 = jlens.attribute(probe, target_vec=target).maps["blocks.0"]
    m2 = reloaded.attribute(probe, target_vec=target).maps["blocks.0"]
    assert torch.allclose(m1, m2, atol=1e-6)


def test_jlens_hutchinson_sketch_approximates_exact() -> None:
    torch.manual_seed(11)
    model = _ExactLinearProjNet(in_ch=6, out_dim=4)
    adapter = CNNAdapter(model)
    jlens = VisionJLensAnalyzer(adapter)
    calib = [torch.randn(16, 3, 12, 12)]
    jlens.fit(calib, sketch_probes=256)

    j_bar = jlens.state.jacobians["stage1"]  # type: ignore[union-attr]
    w_true = model.proj.weight.detach().cpu()
    rel_err = float((j_bar - w_true).norm() / w_true.norm())
    assert rel_err < 0.25


def test_jlens_centering_prevents_constant_offset_saturation() -> None:
    """Verify calib_mean centering prevents a large resting offset from swamping J-maps."""

    class _OffsetNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Conv2d(3, 4, kernel_size=1, bias=True)
            with torch.no_grad():
                self.stage1.weight.zero_()
                self.stage1.weight[0, 0, 0, 0] = 1.0  # Channel 0 reads Red
                self.stage1.bias.copy_(torch.tensor([0.0, 20.0, 20.0, 20.0]))
            self.proj = nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.tensor([[1.0, 0.2, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0]]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.stage1(x).mean(dim=(2, 3)))

    model = _OffsetNet()
    adapter = CNNAdapter(model)
    jlens = VisionJLensAnalyzer(adapter, normalize_mode="global")
    calib = [torch.zeros(4, 3, 8, 8)]
    events: list[tuple[int, int | None, str]] = []
    jlens.fit(calib, progress_callback=lambda step, total, msg: events.append((step, total, msg)))
    assert len(events) == 1 and events[0][0] == 1 and events[0][1] == 1

    # Query has Red signal only on the left half; right half is zero background
    query = torch.zeros(1, 3, 8, 8)
    query[:, 0, :, :4] = 1.0
    target = torch.tensor([1.0, 0.0])

    # Uncentered projection is swamped by positive bias on channels 1..3
    uncentered = jlens.attribute(query, target_vec=target, center="none").maps["stage1"][0]
    centered = jlens.attribute(query, target_vec=target, center="calib_mean").maps["stage1"][0]

    assert float(uncentered[:, 4:].mean().item()) > 0.8
    assert float(centered[:, 4:].mean().item()) < 0.05
    assert float(centered[:, :4].mean().item()) > 0.9

    signed = jlens.attribute(
        query, target_vec=target, center="spatial_mean", activation_mode="signed"
    ).maps["stage1"][0]
    assert float(signed[:, :4].mean().item()) > 0.5
    assert float(signed[:, 4:].mean().item()) < -0.5

    with pytest.raises(KeyError, match="not fitted"):
        jlens.attribute(query, target_vec=target, layers=["missing_layer"])
