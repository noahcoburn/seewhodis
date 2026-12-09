"""Tests for CNNAdapter, SwinAdapter, ViTAdapter normalization and safety checks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from seewhodis import (
    CNNAdapter,
    LayerCAMAnalyzer,
    SwinAdapter,
    VisionJLensAnalyzer,
    ViTAdapter,
    without_grad_checkpointing,
)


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


def test_grad_checkpointing_context_method_and_attribute_guard() -> None:
    class _CheckpointedBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(6, 6, 3, padding=1)
            self.use_checkpoint = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_checkpoint:
                return checkpoint(self.conv, x, use_reentrant=False)
            return self.conv(x)

    class _CheckpointedCNN(nn.Module):
        def __init__(self, expose_ctx: bool) -> None:
            super().__init__()
            self.stage1 = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.ReLU(inplace=False))
            self.stage2 = _CheckpointedBlock()
            self.head = nn.Linear(6, 4)
            self.grad_checkpointing = True
            self.ctx_calls = 0
            self._expose_ctx = expose_ctx

        @contextmanager
        def without_grad_checkpointing(self) -> Iterator[None]:
            self.ctx_calls += 1
            prev_top = self.grad_checkpointing
            prev_blk = self.stage2.use_checkpoint
            self.grad_checkpointing = False
            self.stage2.use_checkpoint = False
            try:
                yield
            finally:
                self.grad_checkpointing = prev_top
                self.stage2.use_checkpoint = prev_blk

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert not self.grad_checkpointing
            assert not self.stage2.use_checkpoint
            h = self.stage2(self.stage1(x))
            return self.head(h.mean(dim=(2, 3)))

    # Case 1: Model exposing without_grad_checkpointing()
    model_ctx = _CheckpointedCNN(expose_ctx=True)
    adapter_ctx = CNNAdapter(model_ctx, hook_specs=None)
    acts = adapter_ctx.validate((3, 16, 16))
    assert len(acts) == 2
    assert model_ctx.ctx_calls >= 1
    assert model_ctx.grad_checkpointing is True
    assert model_ctx.stage2.use_checkpoint is True

    cam = LayerCAMAnalyzer(adapter_ctx)
    x = torch.randn(1, 3, 16, 16)
    target = torch.tensor([1.0, 0.0, 0.0, 0.0])
    cam.attribute(x, target_vec=target)
    lens = VisionJLensAnalyzer(adapter_ctx).fit([torch.randn(2, 3, 16, 16)])
    lens.attribute(x, target_vec=target)
    assert model_ctx.grad_checkpointing is True
    assert model_ctx.stage2.use_checkpoint is True

    # Case 2: Model without custom context manager (attribute fallback)
    class _FlagOnlyCNN(_CheckpointedCNN):
        without_grad_checkpointing = None  # type: ignore[assignment]

    model_attr = _FlagOnlyCNN(expose_ctx=False)
    adapter_attr = CNNAdapter(model_attr)
    LayerCAMAnalyzer(adapter_attr).attribute(x, target_vec=target)
    VisionJLensAnalyzer(adapter_attr).fit([torch.randn(2, 3, 16, 16)])
    assert model_attr.grad_checkpointing is True
    assert model_attr.stage2.use_checkpoint is True

    with pytest.raises(RuntimeError, match="boom"):
        with without_grad_checkpointing(model_attr):
            assert not model_attr.grad_checkpointing
            assert not model_attr.stage2.use_checkpoint
            raise RuntimeError("boom")
    assert model_attr.grad_checkpointing is True
    assert model_attr.stage2.use_checkpoint is True


def test_vit_adapter_handles_register_prefix_tokens_and_zero_prefix() -> None:
    from seewhodis.adapters.base import inject_channel_delta

    class _RegisterViT(nn.Module):
        def __init__(self, dim: int = 12, num_reg: int = 4) -> None:
            super().__init__()
            self.num_prefix_tokens = 1 + num_reg
            self.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4)
            self.prefix = nn.Parameter(torch.randn(1, 1 + num_reg, dim) * 0.02)
            self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
            self.head = nn.Linear(dim, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patches = self.proj(x).flatten(2).transpose(1, 2)
            prefix = self.prefix.expand(x.shape[0], -1, -1)
            tokens = torch.cat([prefix, patches], dim=1)
            for blk in self.blocks:
                tokens = tokens + torch.nn.functional.gelu(blk(tokens))
            return self.head(tokens[:, 0, :] + tokens[:, self.num_prefix_tokens :, :].mean(dim=1))

    reg_model = _RegisterViT(dim=12, num_reg=4)
    adapter = ViTAdapter(reg_model)
    assert all(s.layout == "BN_CLS_HW" and s.prefix_tokens == 5 for s in adapter.hook_specs)
    acts = adapter.validate((3, 16, 16))
    assert tuple(acts[0].spatial.shape) == (1, 12, 4, 4)
    assert acts[0].cls_token is not None and tuple(acts[0].cls_token.shape) == (1, 12)

    # Confirm delta injection leaves both [CLS] and register prefix tokens untouched
    raw = torch.zeros(1, 21, 12)
    delta = torch.ones(1, 12)
    perturbed = inject_channel_delta(raw, delta, adapter.hook_specs[0])
    assert torch.all(perturbed[:, :5, :] == 0.0)
    assert torch.all(perturbed[:, 5:, :] == 1.0)

    x = torch.randn(1, 3, 16, 16)
    target = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    cam = LayerCAMAnalyzer(adapter).attribute(x, target_vec=target)
    assert tuple(cam.maps["blocks.0"].shape) == (1, 16, 16)
    lens = VisionJLensAnalyzer(adapter).fit([torch.randn(2, 3, 16, 16)])
    jlens_res = lens.attribute(x, target_vec=target)
    assert tuple(jlens_res.maps["blocks.0"].shape) == (1, 16, 16)

    # num_prefix_tokens == 0 discovers BN_HW layout cleanly
    class _NoPrefixViT(nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.num_prefix_tokens = 0
            self.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4)
            self.blocks = nn.ModuleList([nn.Linear(dim, dim)])
            self.head = nn.Linear(dim, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tokens = self.proj(x).flatten(2).transpose(1, 2)
            for blk in self.blocks:
                tokens = tokens + blk(tokens)
            return self.head(tokens.mean(dim=1))

    no_prefix_adapter = ViTAdapter(_NoPrefixViT())
    assert no_prefix_adapter.hook_specs[0].layout == "BN_HW"
    assert no_prefix_adapter.hook_specs[0].prefix_tokens == 0
    acts_np = no_prefix_adapter.validate((3, 16, 16))
    assert acts_np[0].cls_token is None
    assert tuple(acts_np[0].spatial.shape) == (1, 8, 4, 4)
