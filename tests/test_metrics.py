"""Tests for spatial agreement, effective rank, background leakage, faithfulness, and retrieval."""

from __future__ import annotations

import torch
import torch.nn as nn

from seewhodis import (
    CosineTargetObjective,
    background_leakage,
    deletion_auc,
    effective_rank,
    insertion_auc,
    retrieval_metrics,
    spatial_cosine_sim,
    top_k_iou,
)


class _QuadrantModel(nn.Module):
    """Outputs higher target similarity when top-left pixels remain intact."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tl = x[:, :, :8, :8].mean(dim=(2, 3))
        return tl


def test_spatial_similarity_and_iou() -> None:
    a = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    c = torch.tensor([[0.0, 0.0], [0.0, 1.0]])

    assert spatial_cosine_sim(a, b) > 0.9999
    assert spatial_cosine_sim(a, c) == 0.0
    assert top_k_iou(a, b, frac=0.25) == 1.0
    assert top_k_iou(a, c, frac=0.25) == 0.0


def test_effective_rank_bounds() -> None:
    eye = torch.eye(5)
    rank_one = torch.ones((4, 6))
    zeros = torch.zeros((4, 4))

    assert abs(effective_rank(eye) - 5.0) < 1e-4
    assert abs(effective_rank(rank_one) - 1.0) < 1e-4
    assert effective_rank(zeros) == 0.0


def test_background_leakage() -> None:
    mask = torch.zeros((4, 4))
    mask[:2, :2] = 1.0
    fg_only = mask.clone()
    bg_only = 1.0 - mask

    assert background_leakage(fg_only, mask) == 0.0
    assert background_leakage(bg_only, mask) == 1.0


def test_deletion_and_insertion_faithfulness() -> None:
    model = _QuadrantModel()
    x = torch.zeros(1, 3, 16, 16)
    x[:, :, :8, :8] = 1.0
    target = torch.tensor([1.0, 1.0, 1.0])
    obj = CosineTargetObjective(target)

    faithful_map = torch.zeros(16, 16)
    faithful_map[:8, :8] = 1.0
    inverted_map = 1.0 - faithful_map

    del_faithful = deletion_auc(model, x, faithful_map, obj, steps=8, baseline="zero")
    del_inverted = deletion_auc(model, x, inverted_map, obj, steps=8, baseline="zero")
    ins_faithful = insertion_auc(model, x, faithful_map, obj, steps=8, baseline="zero")
    ins_inverted = insertion_auc(model, x, inverted_map, obj, steps=8, baseline="zero")

    assert del_faithful < del_inverted
    assert ins_faithful > ins_inverted


def test_retrieval_metrics() -> None:
    gallery = torch.eye(3)
    queries = torch.tensor([[0.99, 0.1, 0.0], [0.0, 0.99, 0.1], [0.99, 0.0, 0.1]])
    metrics = retrieval_metrics(queries, gallery, ["a", "b", "c"], ["a", "b", "c"])
    assert abs(metrics["top1"] - 2.0 / 3.0) < 1e-6
    assert abs(metrics["top5"] - 1.0) < 1e-6
    assert metrics["map"] > 0.75
    assert metrics["mrr"] > 0.75
