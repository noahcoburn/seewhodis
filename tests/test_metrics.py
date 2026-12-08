"""Tests for spatial agreement, effective rank, background leakage, faithfulness, and retrieval."""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from seewhodis import (
    CNNAdapter,
    CosineTargetObjective,
    LayerCAMAnalyzer,
    ModelBundle,
    VisionJLensAnalyzer,
    WorkspaceEvaluator,
    background_leakage,
    deletion_auc,
    effective_rank,
    export_bundle,
    insertion_auc,
    retrieval_metrics,
    singular_spectrum,
    spatial_cosine_sim,
    top_k_iou,
)
from seewhodis.objectives import resolve_objective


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


def test_resolve_objective_uses_confuser_when_target_is_none() -> None:
    confuser = torch.tensor([0.0, 1.0, 0.0])
    obj = resolve_objective(target_vec=None, confuser_vec=confuser, alpha=0.5)
    assert isinstance(obj, CosineTargetObjective)


def test_workspace_evaluator_unseen_probe_avoids_selfnorm_zero_grad(tmp_path: Path) -> None:
    class _L2ReIDNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.stage1(x).mean(dim=(2, 3))
            return torch.nn.functional.normalize(feat, p=2, dim=-1)

    img_path = tmp_path / "unseen.png"
    Image.new("RGB", (16, 16), color=(180, 90, 40)).save(img_path)

    model = _L2ReIDNet()
    bundle_dir = export_bundle(
        output_dir=tmp_path / "bundle",
        model=model,
        arch_family="cnn",
        input_size=(3, 16, 16),
        calib_paths=[img_path],
        probe_payload={
            "gallery_ids": ["known_a", "known_b"],
            "gallery_vectors": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            "probes": [
                {
                    "image_path": str(img_path),
                    "true_id": "unseen_new_99",
                    "confuser_id": "known_b",
                    "split_type": "unseen_new_animal",
                }
            ],
        },
    )
    bundle = ModelBundle.load(bundle_dir, model=_L2ReIDNet(), validate=True)
    lens = VisionJLensAnalyzer(bundle.adapter).fit(bundle.make_calib_loader(batch_size=1))
    cam = LayerCAMAnalyzer(bundle.adapter)
    evaluator = WorkspaceEvaluator(bundle, cam, lens)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = evaluator.run()

    selfnorm_warnings = [w for w in caught if "SelfNormObjective" in str(w.message)]
    assert not selfnorm_warnings
    assert len(report.dataframe) == 1
    assert float(singular_spectrum(lens.state.jacobians["stage1"]).sum().item()) > 0.0  # type: ignore[union-attr]
    # Verify non-zero spatial heatmap was produced for the unseen probe
    assert not torch.isnan(torch.tensor(report.dataframe["spatial_cosine_sim"].iloc[0]))
    assert CNNAdapter(model).layer_names == ["stage1"]


def test_workspace_evaluator_sign_inversion_diagnostics(tmp_path: Path) -> None:
    class _InvertedBundleNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Conv2d(3, 2, kernel_size=1, bias=False)
            with torch.no_grad():
                self.stage1.weight.zero_()
                self.stage1.weight[0, 0, 0, 0] = 1.0
                self.stage1.weight[1, 1, 0, 0] = 1.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stage1(x)
            out = -h + 2.0 * torch.nn.functional.relu(h - 1.0)
            return out.mean(dim=(2, 3))

    calib_img = tmp_path / "calib.png"
    probe_img = tmp_path / "probe.png"
    Image.new("RGB", (16, 16), color=(64, 0, 0)).save(calib_img)
    probe_arr = torch.zeros(16, 16, 3, dtype=torch.uint8)
    probe_arr[:, :8, 0] = 255
    Image.fromarray(probe_arr.numpy()).save(probe_img)

    bundle_dir = export_bundle(
        output_dir=tmp_path / "bundle_inv",
        model=_InvertedBundleNet(),
        arch_family="cnn",
        input_size=(3, 16, 16),
        calib_paths=[calib_img],
        probe_payload={
            "gallery_ids": ["id_a", "id_b"],
            "gallery_vectors": [[1.0, 0.0], [0.0, 1.0]],
            "probes": [
                {
                    "image_path": str(probe_img),
                    "true_id": "id_a",
                    "confuser_id": "id_b",
                    "split_type": "seen",
                }
            ],
        },
    )
    bundle = ModelBundle.load(bundle_dir, model=_InvertedBundleNet(), validate=True)
    lens = VisionJLensAnalyzer(bundle.adapter).fit(bundle.make_calib_loader(batch_size=1))
    cam = LayerCAMAnalyzer(bundle.adapter)
    evaluator = WorkspaceEvaluator(bundle, cam, lens)

    rep_relu = evaluator.run(jlens_activation_mode="relu")
    rep_auto = evaluator.run(jlens_activation_mode="auto", jlens_normalize_mode="global")

    for col in ("jlens_signed_cam_cos", "jlens_neg_energy_frac", "jlens_sign_inverted_frac"):
        assert col in rep_relu.dataframe.columns
        assert col in rep_auto.dataframe.columns

    assert float(rep_relu.dataframe["jlens_signed_cam_cos"].iloc[0]) < 0.0
    assert float(rep_relu.dataframe["jlens_neg_energy_frac"].iloc[0]) > 0.5
    assert float(rep_auto.dataframe["spatial_cosine_sim"].iloc[0]) > float(
        rep_relu.dataframe["spatial_cosine_sim"].iloc[0]
    )
