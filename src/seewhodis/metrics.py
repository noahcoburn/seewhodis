"""Quantitative Global Identity Workspace metrics and evaluation harness."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from seewhodis.adapters.base import without_grad_checkpointing
from seewhodis.objectives import CosineTargetObjective, SaliencyObjective, resolve_objective

if TYPE_CHECKING:
    from seewhodis.adapters.bundle import ModelBundle
    from seewhodis.jlens import ActivationMode, CenterMode, VisionJLensAnalyzer
    from seewhodis.layercam import CAMMode, LayerCAMAnalyzer
    from seewhodis.projection import NormalizeMode


def _to_flat_float(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().float().reshape(-1)


def spatial_cosine_sim(map_a: torch.Tensor, map_b: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute cosine similarity between two flattened spatial heatmaps."""
    a = _to_flat_float(map_a)
    b = _to_flat_float(map_b)
    denom = a.norm(p=2) * b.norm(p=2)
    if float(denom) <= eps:
        return 0.0
    return float((a @ b) / denom)


def top_k_iou(map_a: torch.Tensor, map_b: torch.Tensor, frac: float = 0.20) -> float:
    """Compute Intersection-over-Union of the top `frac` most salient pixels."""
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must lie in (0, 1], got {frac}.")
    a = _to_flat_float(map_a)
    b = _to_flat_float(map_b)
    if a.numel() != b.numel():
        raise ValueError(f"Heatmap sizes differ: {a.numel()} vs {b.numel()}.")
    k = max(1, int(math.ceil(a.numel() * frac)))
    mask_a = torch.zeros_like(a, dtype=torch.bool)
    mask_b = torch.zeros_like(b, dtype=torch.bool)
    mask_a[torch.topk(a, k).indices] = True
    mask_b[torch.topk(b, k).indices] = True
    union = int((mask_a | mask_b).sum().item())
    if union == 0:
        return 0.0
    inter = int((mask_a & mask_b).sum().item())
    return float(inter / union)


def singular_spectrum(matrix: torch.Tensor) -> torch.Tensor:
    """Compute descending singular values of a 2D Jacobian matrix."""
    return torch.linalg.svdvals(matrix.detach().float())


def effective_rank(matrix: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Roy & Vetterli (2007) entropy-based effective rank of a 2D matrix."""
    sv = singular_spectrum(matrix)
    total = sv.sum()
    if float(total) <= eps:
        return 0.0
    probs = (sv / total).clamp(min=eps)
    entropy = -(probs * probs.log()).sum()
    return float(torch.exp(entropy).item())


def background_leakage(
    heatmap: torch.Tensor,
    foreground_mask: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """Fraction of non-negative saliency mass falling outside the foreground mask."""
    hm = heatmap.detach().float().clamp(min=0.0)
    mask = (foreground_mask.detach().float() > 0.5).to(hm.dtype)
    total = float(hm.sum().item())
    if total <= eps:
        return 0.0
    fg = float((hm * mask).sum().item())
    return float(max(0.0, min(1.0, 1.0 - fg / total)))


def _baseline_image(x: torch.Tensor, baseline: Literal["mean", "zero"]) -> torch.Tensor:
    if baseline == "zero":
        return torch.zeros_like(x)
    if baseline == "mean":
        return x.mean(dim=(2, 3), keepdim=True).expand_as(x)
    raise ValueError(f"Unsupported baseline {baseline!r}.")


def _faithfulness_auc(
    model: nn.Module,
    x: torch.Tensor,
    heatmap: torch.Tensor,
    objective: SaliencyObjective,
    mode: Literal["deletion", "insertion"],
    steps: int = 10,
    baseline: Literal["mean", "zero"] = "mean",
) -> float:
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"Expected single image tensor [1, C, H, W], got {tuple(x.shape)}.")
    if steps < 1:
        raise ValueError("steps must be >= 1.")

    h, w = x.shape[2], x.shape[3]
    flat_hm = heatmap.detach().float().reshape(-1).to(x.device)
    if flat_hm.numel() != h * w:
        raise ValueError(f"Heatmap size {flat_hm.numel()} does not match image {h}x{w}.")

    order = torch.argsort(flat_hm, descending=True)
    base = _baseline_image(x, baseline)
    num_pixels = h * w

    was_training = model.training
    model.eval()
    scores: list[float] = []
    try:
        with without_grad_checkpointing(model), torch.no_grad():
            for step in range(steps + 1):
                k = int(round((step / steps) * num_pixels))
                mask = torch.zeros(num_pixels, device=x.device, dtype=torch.bool)
                if k > 0:
                    mask[order[:k]] = True
                mask_2d = mask.view(1, 1, h, w)
                if mode == "deletion":
                    perturbed = torch.where(mask_2d, base, x)
                else:
                    perturbed = torch.where(mask_2d, x, base)
                val = float(objective(model(perturbed)).squeeze().item())
                scores.append(val)
    finally:
        model.train(was_training)

    xs = np.linspace(0.0, 1.0, steps + 1)
    return float(np.trapezoid(np.asarray(scores, dtype=np.float64), xs))


def deletion_auc(
    model: nn.Module,
    x: torch.Tensor,
    heatmap: torch.Tensor,
    objective: SaliencyObjective,
    steps: int = 10,
    baseline: Literal["mean", "zero"] = "mean",
) -> float:
    """Area under objective curve as top salient pixels are progressively masked out."""
    return _faithfulness_auc(
        model, x, heatmap, objective, "deletion", steps=steps, baseline=baseline
    )


def insertion_auc(
    model: nn.Module,
    x: torch.Tensor,
    heatmap: torch.Tensor,
    objective: SaliencyObjective,
    steps: int = 10,
    baseline: Literal["mean", "zero"] = "mean",
) -> float:
    """Area under objective curve as top salient pixels are progressively revealed."""
    return _faithfulness_auc(
        model, x, heatmap, objective, "insertion", steps=steps, baseline=baseline
    )


def retrieval_metrics(
    query_embs: torch.Tensor,
    gallery_embs: torch.Tensor,
    query_ids: list[str],
    gallery_ids: list[str],
) -> dict[str, float]:
    """Compute Top-1, Top-5, mAP, and MRR for L2-normalized query vs. gallery embeddings."""
    if len(query_ids) == 0 or len(gallery_ids) == 0:
        return {"top1": 0.0, "top5": 0.0, "map": 0.0, "mrr": 0.0}

    q = F.normalize(query_embs.detach().float(), p=2, dim=-1)
    g = F.normalize(gallery_embs.detach().float(), p=2, dim=-1)
    sims = q @ g.T
    order = torch.argsort(sims, dim=1, descending=True).cpu().numpy()

    g_arr = np.asarray(gallery_ids)
    top1_hits = 0
    top5_hits = 0
    aps: list[float] = []
    rrs: list[float] = []

    for i, qid in enumerate(query_ids):
        ranked_ids = g_arr[order[i]]
        matches = (ranked_ids == qid).astype(np.float64)
        if matches.sum() == 0:
            continue
        top1_hits += int(matches[0] > 0)
        top5_hits += int(matches[:5].sum() > 0)
        first_rank = int(np.argmax(matches)) + 1
        rrs.append(1.0 / first_rank)
        cum_hits = np.cumsum(matches)
        precisions = cum_hits / (np.arange(len(matches)) + 1)
        aps.append(float((precisions * matches).sum() / matches.sum()))

    if not aps:
        return {"top1": 0.0, "top5": 0.0, "map": 0.0, "mrr": 0.0}

    n = len(aps)
    return {
        "top1": float(top1_hits / n),
        "top5": float(top5_hits / n),
        "map": float(np.mean(aps)),
        "mrr": float(np.mean(rrs)),
    }


@dataclass
class WorkspaceReport:
    """Container for per-layer Global Identity Workspace evaluation metrics."""

    dataframe: pd.DataFrame

    def to_parquet(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_parquet(out_path, index=False)
        return out_path

    def to_csv(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_csv(out_path, index=False)
        return out_path


class WorkspaceEvaluator:
    """Runs the full layer-by-layer Global Identity Workspace benchmark on a ModelBundle."""

    def __init__(
        self,
        bundle: ModelBundle,
        cam_analyzer: LayerCAMAnalyzer,
        jlens_analyzer: VisionJLensAnalyzer,
    ) -> None:
        self.bundle = bundle
        self.cam = cam_analyzer
        self.jlens = jlens_analyzer

    def run(
        self,
        max_probes: int | None = None,
        alpha: float = 0.5,
        compute_faithfulness: bool = False,
        faithfulness_steps: int = 8,
        jlens_center: CenterMode = "calib_mean",
        jlens_activation_mode: ActivationMode = "relu",
        jlens_normalize_mode: NormalizeMode | None = None,
        mask_background: bool = False,
        cam_mode: CAMMode | None = None,
    ) -> WorkspaceReport:
        """Evaluate every hooked layer across bundle probes and return WorkspaceReport."""
        state = self.jlens._require_state()
        layers = state.layer_order
        num_layers = len(layers)
        eranks = self.jlens.effective_ranks()
        device = self.jlens._model_device()
        spec_stage = {spec.name: spec.stage_idx for spec in self.bundle.adapter.hook_specs}

        probe_loader = self.bundle.make_probe_loader(batch_size=1, max_samples=max_probes)
        layer_embs: dict[str, list[torch.Tensor]] = {name: [] for name in layers}
        known_query_ids: list[str] = []
        cos_sims: dict[str, list[float]] = {name: [] for name in layers}
        signed_cam_cos: dict[str, list[float]] = {name: [] for name in layers}
        neg_energy_fracs: dict[str, list[float]] = {name: [] for name in layers}
        sign_inverted_flags: dict[str, list[float]] = {name: [] for name in layers}
        ious: dict[str, list[float]] = {name: [] for name in layers}
        cam_del_aucs: dict[str, list[float]] = {name: [] for name in layers}
        jlens_del_aucs: dict[str, list[float]] = {name: [] for name in layers}
        bg_leaks_cam: dict[str, list[float]] = {name: [] for name in layers}
        bg_leaks_jlens: dict[str, list[float]] = {name: [] for name in layers}

        with without_grad_checkpointing(self.bundle.model):
            for x, meta in probe_loader:
                x = x.to(device)
                true_id = str(meta["true_id"][0])
                conf_id = str(meta["confuser_id"][0])
                split_type = str(meta["split_type"][0])
                mask_path = str(meta["mask_path"][0])

                target_vec = self.bundle.gallery_vector_for_id(true_id)
                confuser_vec = self.bundle.gallery_vector_for_id(conf_id) if conf_id else None
                if target_vec is None and confuser_vec is not None:
                    obj: SaliencyObjective = CosineTargetObjective(confuser_vec)
                else:
                    obj = resolve_objective(
                        target_vec=target_vec,
                        confuser_vec=confuser_vec,
                        alpha=alpha if confuser_vec is not None else 0.0,
                    )

                fg_mask: torch.Tensor | None = None
                if mask_path and Path(mask_path).exists():
                    with Image.open(mask_path) as m_img:
                        m_resized = m_img.convert("L").resize((x.shape[3], x.shape[2]))
                        fg_mask = torch.from_numpy(
                            np.asarray(m_resized, dtype=np.float32) / 255.0
                        )

                cam_res = self.cam.attribute(x, objective=obj, layers=layers, cam_mode=cam_mode)
                jlens_res = self.jlens.attribute(
                    x,
                    objective=obj,
                    layers=layers,
                    center=jlens_center,
                    activation_mode=jlens_activation_mode,
                    normalize_mode=jlens_normalize_mode,
                    reference_maps=cam_res.maps if jlens_activation_mode == "auto" else None,
                    foreground_mask=fg_mask,
                    mask_background=mask_background,
                    return_signed=True,
                )
                proj = self.jlens.project_embeddings(
                    x, center=True, l2_normalize=True, layers=layers
                )

                if split_type != "unseen_new_animal" and target_vec is not None:
                    known_query_ids.append(true_id)
                    for name in layers:
                        layer_embs[name].append(proj[name][0].cpu())

                for name in layers:
                    m_cam = cam_res.maps[name][0].cpu()
                    m_jl = jlens_res.maps[name][0].cpu()
                    m_signed = jlens_res.signed_maps[name][0].cpu()
                    signed_cos = spatial_cosine_sim(m_cam, m_signed)
                    cos_sims[name].append(spatial_cosine_sim(m_cam, m_jl))
                    signed_cam_cos[name].append(signed_cos)
                    neg_energy_fracs[name].append(jlens_res.layer_stats[name]["neg_energy_frac"])
                    sign_inverted_flags[name].append(1.0 if signed_cos < 0.0 else 0.0)
                    ious[name].append(top_k_iou(m_cam, m_jl, frac=0.20))
                    if fg_mask is not None:
                        bg_leaks_cam[name].append(background_leakage(m_cam, fg_mask))
                        bg_leaks_jlens[name].append(background_leakage(m_jl, fg_mask))
                    if compute_faithfulness:
                        cam_del_aucs[name].append(
                            deletion_auc(
                                self.bundle.model, x, m_cam, obj, steps=faithfulness_steps
                            )
                        )
                        jlens_del_aucs[name].append(
                            deletion_auc(
                                self.bundle.model, x, m_jl, obj, steps=faithfulness_steps
                            )
                        )

        rows: list[dict[str, Any]] = []
        gallery_embs = self.bundle.gallery_vectors
        for idx, name in enumerate(layers):
            ret = {
                "top1": float("nan"),
                "top5": float("nan"),
                "map": float("nan"),
                "mrr": float("nan"),
            }
            if gallery_embs is not None and known_query_ids and layer_embs[name]:
                q_mat = torch.stack(layer_embs[name], dim=0)
                ret = retrieval_metrics(
                    q_mat, gallery_embs, known_query_ids, self.bundle.gallery_ids
                )

            row: dict[str, Any] = {
                "layer_idx": idx,
                "layer_name": name,
                "stage_idx": spec_stage.get(name, idx + 1),
                "depth_fraction": float((idx + 1) / max(1, num_layers)),
                "jlens_top1": ret["top1"],
                "jlens_top5": ret["top5"],
                "jlens_map": ret["map"],
                "jlens_mrr": ret["mrr"],
                "spatial_cosine_sim": (
                    float(np.mean(cos_sims[name])) if cos_sims[name] else float("nan")
                ),
                "jlens_signed_cam_cos": (
                    float(np.mean(signed_cam_cos[name]))
                    if signed_cam_cos[name]
                    else float("nan")
                ),
                "jlens_neg_energy_frac": (
                    float(np.mean(neg_energy_fracs[name]))
                    if neg_energy_fracs[name]
                    else float("nan")
                ),
                "jlens_sign_inverted_frac": (
                    float(np.mean(sign_inverted_flags[name]))
                    if sign_inverted_flags[name]
                    else float("nan")
                ),
                "top20_iou": float(np.mean(ious[name])) if ious[name] else float("nan"),
                "erank": eranks[name],
            }
            if cam_del_aucs[name]:
                row["cam_deletion_auc"] = float(np.mean(cam_del_aucs[name]))
                row["jlens_deletion_auc"] = float(np.mean(jlens_del_aucs[name]))
            if bg_leaks_cam[name]:
                row["cam_bg_leakage"] = float(np.mean(bg_leaks_cam[name]))
                row["jlens_bg_leakage"] = float(np.mean(bg_leaks_jlens[name]))
            rows.append(row)

        return WorkspaceReport(dataframe=pd.DataFrame(rows))
