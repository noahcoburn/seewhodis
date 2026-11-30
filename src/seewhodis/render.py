"""Headless rendering for single-layer maps, animated trajectory GIFs, and storyboards."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

matplotlib.use("Agg")


def _to_numpy_2d(heatmap: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = (
        heatmap.detach().cpu().numpy()
        if isinstance(heatmap, torch.Tensor)
        else np.asarray(heatmap)
    )
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {arr.shape}.")
    arr = arr.astype(np.float32)
    # Map signed [-1, 1] heatmaps symmetrically around 0.5 for diverging colormaps
    if arr.min() < 0.0:
        return np.clip(0.5 + 0.5 * arr, 0.0, 1.0)
    return np.clip(arr, 0.0, 1.0)


def overlay_heatmap(
    image: Image.Image,
    heatmap: torch.Tensor | np.ndarray,
    alpha: float = 0.45,
    cmap: str = "turbo",
) -> Image.Image:
    """Blend a normalized `[H, W]` heatmap onto an RGB PIL image."""
    rgb = image.convert("RGB")
    hm = _to_numpy_2d(heatmap)
    if hm.shape != (rgb.height, rgb.width):
        hm_img = Image.fromarray((hm * 255.0).astype(np.uint8), mode="L").resize(
            (rgb.width, rgb.height), Image.Resampling.BILINEAR
        )
        hm = np.asarray(hm_img, dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps.get_cmap(cmap)
    colored = (colormap(hm)[..., :3] * 255.0).astype(np.float32)
    base = np.asarray(rgb, dtype=np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def _figure_to_pil(fig: Figure) -> Image.Image:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def render_layer_map(
    image: Image.Image,
    heatmap: torch.Tensor | np.ndarray,
    title: str = "",
    output_path: str | Path | None = None,
    alpha: float = 0.45,
    cmap: str = "turbo",
) -> Image.Image:
    """Render a clean single-layer saliency overlay image and optionally save to disk."""
    blended = overlay_heatmap(image, heatmap, alpha=alpha, cmap=cmap)
    fig = Figure(figsize=(4.5, 4.5), dpi=150)
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(blended)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    fig.tight_layout(pad=0.3)
    rendered = _figure_to_pil(fig)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rendered.save(out)
    return rendered


def _compose_trajectory_frame(
    image: Image.Image,
    layer_idx: int,
    total_layers: int,
    layer_name: str,
    primary_map: torch.Tensor | np.ndarray,
    secondary_map: torch.Tensor | np.ndarray | None,
    primary_label: str,
    secondary_label: str,
    grid_hw: tuple[int, int] | None,
    metric_history: Sequence[tuple[float, float | None]] | None,
    alpha: float,
    cmap: str,
) -> Image.Image:
    dual = secondary_map is not None
    cols = 2 if dual else 1
    has_spark = metric_history is not None and len(metric_history) > 0
    fig_w = 8.4 if dual else 4.6
    fig_h = 5.4 if has_spark else 4.5
    fig = Figure(figsize=(fig_w, fig_h), dpi=130)

    if has_spark:
        gs = fig.add_gridspec(2, cols, height_ratios=[3.6, 1.15], hspace=0.28, wspace=0.08)
        ax_left = fig.add_subplot(gs[0, 0])
        ax_right = fig.add_subplot(gs[0, 1]) if dual else None
        ax_spark = fig.add_subplot(gs[1, :])
    else:
        gs = fig.add_gridspec(1, cols, wspace=0.08)
        ax_left = fig.add_subplot(gs[0, 0])
        ax_right = fig.add_subplot(gs[0, 1]) if dual else None
        ax_spark = None

    grid_txt = f" | grid {grid_hw[0]}x{grid_hw[1]}" if grid_hw is not None else ""
    fig.suptitle(
        f"[{layer_idx + 1}/{total_layers}] {layer_name}{grid_txt}",
        fontsize=11,
        fontweight="bold",
        y=0.97,
    )

    ax_left.imshow(overlay_heatmap(image, primary_map, alpha=alpha, cmap=cmap))
    ax_left.set_title(primary_label, fontsize=10, pad=4)
    ax_left.axis("off")

    if ax_right is not None and secondary_map is not None:
        ax_right.imshow(overlay_heatmap(image, secondary_map, alpha=alpha, cmap=cmap))
        ax_right.set_title(secondary_label, fontsize=10, pad=4)
        ax_right.axis("off")

    if ax_spark is not None and metric_history is not None:
        xs = np.arange(1, total_layers + 1)
        cur = layer_idx + 1
        vals_a = [m[0] for m in metric_history[:cur]]
        ax_spark.plot(xs[:cur], vals_a, marker="o", linewidth=2, color="#1f77b4", label="CosSim")
        vals_b = [m[1] for m in metric_history[:cur] if m[1] is not None]
        if len(vals_b) == cur:
            ax_spark.plot(
                xs[:cur], vals_b, marker="s", linewidth=2, color="#d62728", label="JLens cos"
            )
        ax_spark.set_xlim(0.8, total_layers + 0.2)
        ax_spark.set_ylim(-0.05, 1.05)
        ax_spark.set_xlabel("Layer", fontsize=8)
        ax_spark.tick_params(labelsize=8)
        ax_spark.grid(alpha=0.25)
        ax_spark.legend(loc="lower right", fontsize=7, frameon=False)

    fig.subplots_adjust(top=0.88, bottom=0.10 if has_spark else 0.04, left=0.04, right=0.96)
    return _figure_to_pil(fig)


def render_trajectory_gif(
    image: Image.Image,
    primary_maps: Mapping[str, torch.Tensor | np.ndarray],
    secondary_maps: Mapping[str, torch.Tensor | np.ndarray] | None = None,
    output_path: str | Path = "trajectory.gif",
    raw_shapes: Mapping[str, tuple[int, int]] | None = None,
    layer_metrics: Sequence[tuple[float, float | None]] | None = None,
    primary_label: str = "LayerCAM",
    secondary_label: str = "J-Lens",
    duration_ms: int = 400,
    alpha: float = 0.45,
    cmap: str = "turbo",
    return_frames: bool = False,
) -> Path | tuple[Path, list[Image.Image]]:
    """Compose and save an animated layer-by-layer trajectory GIF."""
    layer_names = list(primary_maps.keys())
    if not layer_names:
        raise ValueError("primary_maps must contain at least one layer.")

    frames: list[Image.Image] = []
    total = len(layer_names)
    for idx, name in enumerate(layer_names):
        sec = secondary_maps.get(name) if secondary_maps is not None else None
        grid_hw = raw_shapes.get(name) if raw_shapes is not None else None
        frame = _compose_trajectory_frame(
            image=image,
            layer_idx=idx,
            total_layers=total,
            layer_name=name,
            primary_map=primary_maps[name],
            secondary_map=sec,
            primary_label=primary_label,
            secondary_label=secondary_label,
            grid_hw=grid_hw,
            metric_history=layer_metrics,
            alpha=alpha,
            cmap=cmap,
        )
        frames.append(frame)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    if return_frames:
        return out_path, frames
    return out_path


def render_storyboard(
    image: Image.Image,
    primary_maps: Mapping[str, torch.Tensor | np.ndarray],
    secondary_maps: Mapping[str, torch.Tensor | np.ndarray] | None = None,
    output_path: str | Path = "storyboard.png",
    raw_shapes: Mapping[str, tuple[int, int]] | None = None,
    primary_label: str = "LayerCAM",
    secondary_label: str = "J-Lens",
    max_cols: int | None = 6,
    cols_per_row: int | None = None,
    alpha: float = 0.45,
    cmap: str = "turbo",
) -> Path:
    """Render a static horizontal or multi-row wrapped storyboard PNG across layers."""
    layer_names = list(primary_maps.keys())
    if not layer_names:
        raise ValueError("primary_maps must contain at least one layer.")

    selected = layer_names
    if max_cols is not None and len(layer_names) > max_cols:
        indices = np.linspace(0, len(layer_names) - 1, max_cols, dtype=int)
        selected = [layer_names[int(i)] for i in indices]

    dual = secondary_maps is not None
    row_cols = cols_per_row if cols_per_row is not None and cols_per_row > 0 else len(selected)
    num_bands = math.ceil(len(selected) / row_cols)
    rows_per_band = 2 if dual else 1
    total_rows = num_bands * rows_per_band

    fig = Figure(figsize=(2.6 * row_cols, 2.8 * total_rows), dpi=150)

    for idx, name in enumerate(selected):
        band = idx // row_cols
        col = idx % row_cols
        base_row = band * rows_per_band

        grid_hw = raw_shapes.get(name) if raw_shapes is not None else None
        title = f"{name}\n({grid_hw[0]}x{grid_hw[1]})" if grid_hw else name

        ax_top = fig.add_subplot(total_rows, row_cols, base_row * row_cols + col + 1)
        ax_top.imshow(overlay_heatmap(image, primary_maps[name], alpha=alpha, cmap=cmap))
        ax_top.set_title(title, fontsize=8)
        ax_top.axis("off")
        if col == 0:
            ax_top.text(
                -0.08,
                0.5,
                primary_label,
                transform=ax_top.transAxes,
                rotation=90,
                va="center",
                ha="right",
                fontsize=9,
                fontweight="bold",
            )

        if dual and secondary_maps is not None:
            ax_bot = fig.add_subplot(total_rows, row_cols, (base_row + 1) * row_cols + col + 1)
            ax_bot.imshow(overlay_heatmap(image, secondary_maps[name], alpha=alpha, cmap=cmap))
            ax_bot.axis("off")
            if col == 0:
                ax_bot.text(
                    -0.08,
                    0.5,
                    secondary_label,
                    transform=ax_bot.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=9,
                    fontweight="bold",
                )

    fig.tight_layout(pad=0.6)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _figure_to_pil(fig).save(out_path)
    return out_path


def render_trajectory_plot(
    report_df: pd.DataFrame,
    output_path: str | Path = "workspace_trajectories.png",
) -> Path:
    """Plot Global Identity Workspace depth trajectories from WorkspaceReport dataframe."""
    if report_df.empty:
        raise ValueError("Cannot plot an empty workspace report.")

    fig = Figure(figsize=(10.5, 4.0), dpi=150)
    x = report_df["depth_fraction"].to_numpy()

    panels = [
        ("jlens_map", "Zero-Continuation J-Lens mAP", (0.0, 1.05)),
        ("spatial_cosine_sim", "Spatial Agreement (LayerCAM vs J-Lens)", (-0.05, 1.05)),
        ("erank", "Effective Rank (erank)", None),
    ]
    for idx, (col, title, ylim) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, idx)
        if col in report_df.columns and not report_df[col].isna().all():
            ax.plot(x, report_df[col].to_numpy(), marker="o", linewidth=2)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Normalized Depth (l / L)", fontsize=8)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)

    fig.tight_layout(pad=1.0)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _figure_to_pil(fig).save(out_path)
    return out_path
