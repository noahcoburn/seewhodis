"""Mode 1: Single-backward-pass LayerCAM and contrastive Finer-CAM attribution."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F

from seewhodis.adapters.base import ModelAdapter
from seewhodis.objectives import SaliencyObjective, SelfNormObjective, resolve_objective
from seewhodis.projection import NormalizeMode, normalize_heatmaps, upsample_map

CAMMode = Literal["layercam", "signed_layercam", "layercam_abs", "gradcam", "auto"]
_VALID_CAM_MODES = ("layercam", "signed_layercam", "layercam_abs", "gradcam", "auto")


@dataclass
class AttributionResult:
    """Layer-wise spatial saliency maps `[B, H_0, W_0]` and raw feature grid shapes."""

    maps: dict[str, torch.Tensor]
    raw_shapes: dict[str, tuple[int, int]]
    output: torch.Tensor
    layer_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    signed_maps: dict[str, torch.Tensor] = field(default_factory=dict)


class LayerCAMAnalyzer:
    """Extracts LayerCAM, signed LayerCAM, Finer-CAM, or Grad-CAM heatmaps in one backward pass."""

    def __init__(
        self,
        adapter: ModelAdapter,
        normalize_mode: NormalizeMode = "per_layer",
        smooth_sigma: float = 0.0,
        cam_mode: CAMMode = "auto",
    ) -> None:
        if cam_mode not in _VALID_CAM_MODES:
            raise ValueError(f"Unsupported cam_mode {cam_mode!r}. Use one of {_VALID_CAM_MODES}.")
        self.adapter = adapter
        self.normalize_mode = normalize_mode
        self.smooth_sigma = float(smooth_sigma)
        self.cam_mode: CAMMode = cam_mode

    def attribute(
        self,
        x: torch.Tensor,
        objective: SaliencyObjective | None = None,
        target_vec: torch.Tensor | None = None,
        confuser_vec: torch.Tensor | None = None,
        alpha: float = 0.5,
        target_class: int | None = None,
        confuser_class: int | None = None,
        layers: Sequence[str] | None = None,
        cam_mode: CAMMode | None = None,
        normalize_mode: NormalizeMode | None = None,
    ) -> AttributionResult:
        """Compute normalized `[B, H_0, W_0]` saliency maps across requested layers."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor [B, C, H, W], got {tuple(x.shape)}.")
        active_mode = cam_mode if cam_mode is not None else self.cam_mode
        if active_mode not in _VALID_CAM_MODES:
            raise ValueError(
                f"Unsupported cam_mode {active_mode!r}. Use one of {_VALID_CAM_MODES}."
            )
        active_norm = normalize_mode if normalize_mode is not None else self.normalize_mode
        spec_map = {spec.name: spec for spec in self.adapter.select_specs(layers)}

        obj = resolve_objective(
            objective=objective,
            target_vec=target_vec,
            confuser_vec=confuser_vec,
            alpha=alpha,
            target_class=target_class,
            confuser_class=confuser_class,
        )
        target_hw = (x.shape[2], x.shape[3])

        output, activations, gradients = self.adapter.capture_activations_and_grads(
            x,
            score_fn=obj,
            layers=layers,
        )

        if isinstance(obj, SelfNormObjective):
            norms = output.detach().float().norm(p=2, dim=-1)
            if float((norms - 1.0).abs().max().item()) < 1e-3:
                warnings.warn(
                    "SelfNormObjective produces identically zero gradients when model outputs are "
                    "already L2-normalized (||output||_2 == 1). Use pre-normalization embeddings "
                    "or supply a non-parallel target_vec / FinerDiffObjective.",
                    UserWarning,
                    stacklevel=2,
                )

        raw_maps: dict[str, torch.Tensor] = {}
        raw_shapes: dict[str, tuple[int, int]] = {}
        layer_stats: dict[str, dict[str, float]] = {}
        for name, act in activations.items():
            grad = gradients[name]
            raw_shapes[name] = (act.spatial.shape[2], act.spatial.shape[3])
            layer_mode = active_mode
            if layer_mode == "auto":
                layout = spec_map[name].layout
                layer_mode = "signed_layercam" if layout in ("BN_CLS_HW", "BN_HW") else "layercam"

            if layer_mode == "layercam":
                # LayerCAM weights each spatial position by ReLU(grad) before channel sum
                cam = F.relu((F.relu(grad) * act.spatial).sum(dim=1))
            elif layer_mode == "signed_layercam":
                # Preserve (-grad) * (-act) > 0 contributions in zero-centered Transformer streams
                cam = F.relu((grad * act.spatial).sum(dim=1))
            elif layer_mode == "layercam_abs":
                cam = (grad * act.spatial).sum(dim=1).abs()
            else:
                # Classic Grad-CAM pools channel importance globally before weighting activations
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * act.spatial).sum(dim=1))
            layer_stats[name] = {"nonzero_frac": float((cam > 0).float().mean().item())}
            raw_maps[name] = upsample_map(
                cam,
                target_hw=target_hw,
                mode="bilinear",
                smooth_sigma=self.smooth_sigma,
            )

        normed = normalize_heatmaps(raw_maps, mode=active_norm)
        return AttributionResult(
            maps=normed,
            raw_shapes=raw_shapes,
            output=output,
            layer_stats=layer_stats,
        )
