"""Tests for CNNAdapter, SwinAdapter, ViTAdapter normalization and safety checks."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from seewhodis import CNNAdapter, SwinAdapter, ViTAdapter


class _SyntheticCNN(nn.Module):
    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 6, 3, stride=2, padding=1),
            nn.ReLU(inplace=inplace),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(6, 12, 3, stride=2, padding=1),
            nn.ReLU(inplace=inplace),
        )
        self.head = nn.Linear(12, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stage2(self.stage1(x)).mean(dim=(2, 3))
        return self.head(feat)


class _SyntheticSwinStage(nn.Module):
    def __init__(self, dim: int, downsample: bool) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
        self.downsample = nn.Linear(dim * 4, dim * 2) if downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + torch.tanh(blk(x))
        if self.downsample is not None:
            merged = torch.cat(
                [
                    x[:, 0::2, 0::2, :],
                    x[:, 1::2, 0::2, :],
                    x[:, 0::2, 1::2, :],
                    x[:, 1::2, 1::2, :],
                ],
                dim=-1,
            )
            x = self.downsample(merged)
        return x


class _SyntheticSwin(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.stages = nn.ModuleList(
            [_SyntheticSwinStage(8, downsample=True), _SyntheticSwinStage(16, downsample=False)]
        )
        self.head = nn.Linear(16, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch(x).permute(0, 2, 3, 1)
        for stage in self.stages:
            h = stage(h)
        return self.head(h.mean(dim=(1, 2)))


class _SyntheticViT(nn.Module):
    def __init__(self, img_size: int = 16, patch_size: int = 4, dim: int = 12) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
        self.head = nn.Linear(dim, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        for blk in self.blocks:
            tokens = tokens + torch.nn.functional.gelu(blk(tokens))
        return self.head(tokens[:, 1:, :].mean(dim=1))


def test_cnn_adapter_normalizes_and_cleans_hooks() -> None:
    model = _SyntheticCNN(inplace=False)
    adapter = CNNAdapter(model)
    acts = adapter.validate((3, 16, 16))
    assert [a.name for a in acts] == ["stage1", "stage2"]
    assert tuple(acts[0].spatial.shape) == (1, 6, 8, 8)
    assert tuple(acts[1].spatial.shape) == (1, 12, 4, 4)
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0


def test_swin_adapter_permutes_bhwc_to_bchw() -> None:
    model = _SyntheticSwin()
    adapter = SwinAdapter(model)
    acts = adapter.validate((3, 16, 16))
    assert [a.name for a in acts] == [
        "stages.0.blocks.0",
        "stages.0.blocks.1",
        "stages.0.downsample",
        "stages.1.blocks.0",
        "stages.1.blocks.1",
    ]
    assert tuple(acts[0].spatial.shape) == (1, 8, 8, 8)
    assert tuple(acts[2].spatial.shape) == (1, 16, 4, 4)


def test_vit_adapter_strips_cls_and_reshapes_2d() -> None:
    model = _SyntheticViT(img_size=16, patch_size=4, dim=12)
    adapter = ViTAdapter(model)
    acts = adapter.validate((3, 16, 16))
    assert [a.name for a in acts] == ["blocks.0", "blocks.1"]
    assert tuple(acts[0].spatial.shape) == (1, 12, 4, 4)
    assert acts[0].cls_token is not None
    assert tuple(acts[0].cls_token.shape) == (1, 12)


def test_adapter_rejects_inplace_modules() -> None:
    model = _SyntheticCNN(inplace=True)
    adapter = CNNAdapter(model)
    with pytest.raises(RuntimeError, match="inplace=True"):
        adapter.validate((3, 16, 16))
