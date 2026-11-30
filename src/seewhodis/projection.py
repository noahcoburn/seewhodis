"""Spatial upsampling, optional smoothing, and heatmap normalization utilities."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

NormalizeMode = Literal["per_layer", "global"]


def _gaussian_kernel_2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    return kernel_1d[:, None] * kernel_1d[None, :]


def upsample_map(
    heatmap: torch.Tensor,
    target_hw: tuple[int, int],
    mode: str = "bilinear",
    smooth_sigma: float = 0.0,
) -> torch.Tensor:
    """Upsample `[B, H_l, W_l]` or `[H_l, W_l]` map to `target_hw`."""
    squeezed = heatmap.ndim == 2
    tensor = heatmap.unsqueeze(0) if squeezed else heatmap
    if tensor.ndim != 3:
        raise ValueError(f"Expected 2D or 3D heatmap, got shape {tuple(heatmap.shape)}.")

    align = False if mode in ("bilinear", "bicubic") else None
    upsampled = F.interpolate(
        tensor.unsqueeze(1).float(),
        size=target_hw,
        mode=mode,
        align_corners=align,
    )
    if smooth_sigma > 0.0:
        kernel = _gaussian_kernel_2d(smooth_sigma, upsampled.device, upsampled.dtype)
        pad = kernel.shape[0] // 2
        upsampled = F.conv2d(upsampled, kernel.view(1, 1, *kernel.shape), padding=pad)

    out = upsampled.squeeze(1)
    return out.squeeze(0) if squeezed else out


def normalize_heatmaps(
    maps: dict[str, torch.Tensor],
    mode: NormalizeMode = "per_layer",
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Normalize per-layer `[B, H, W]` heatmaps independently or globally across layers."""
    if not maps:
        return {}

    if mode == "per_layer":
        normalized: dict[str, torch.Tensor] = {}
        for name, m in maps.items():
            flat = m.flatten(1)
            mins = flat.min(dim=1).values.view(-1, 1, 1)
            maxs = flat.max(dim=1).values.view(-1, 1, 1)
            denom = (maxs - mins).clamp(min=eps)
            # Keep all-zero layers at zero rather than amplifying numerical noise
            is_flat = (maxs - mins) <= eps
            normed = torch.where(is_flat, torch.zeros_like(m), (m - mins) / denom)
            normalized[name] = normed.clamp(0.0, 1.0)
        return normalized

    if mode == "global":
        stacked = torch.stack([m.flatten(1).max(dim=1).values for m in maps.values()], dim=0)
        global_max = stacked.max(dim=0).values.view(-1, 1, 1).clamp(min=eps)
        return {name: (m / global_max).clamp(0.0, 1.0) for name, m in maps.items()}

    raise ValueError(f"Unsupported normalize mode {mode!r}. Use 'per_layer' or 'global'.")
