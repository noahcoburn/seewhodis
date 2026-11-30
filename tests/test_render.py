"""Tests for headless single-layer PNG, animated GIF, storyboard, and trajectory plotting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from seewhodis import (
    render_layer_map,
    render_storyboard,
    render_trajectory_gif,
    render_trajectory_plot,
)


def test_render_outputs_valid_gif_and_pngs(tmp_path: Path) -> None:
    img = Image.new("RGB", (64, 64), color=(80, 120, 160))
    primary = {
        "stage1": torch.rand(64, 64),
        "stage2": torch.rand(64, 64),
        "stage3": torch.rand(64, 64),
    }
    secondary = {
        "stage1": torch.rand(64, 64),
        "stage2": torch.rand(64, 64),
        "stage3": torch.rand(64, 64),
    }
    shapes = {"stage1": (16, 16), "stage2": (8, 8), "stage3": (4, 4)}

    layer_png = tmp_path / "layer.png"
    render_layer_map(img, primary["stage2"], title="stage2", output_path=layer_png)
    assert layer_png.exists() and layer_png.stat().st_size > 0

    gif_path = tmp_path / "traj.gif"
    returned_path, frames = render_trajectory_gif(
        image=img,
        primary_maps=primary,
        secondary_maps=secondary,
        output_path=gif_path,
        raw_shapes=shapes,
        layer_metrics=[(0.3, 0.4), (0.6, 0.7), (0.9, 0.95)],
        duration_ms=250,
        return_frames=True,
    )
    assert returned_path == gif_path
    assert len(frames) == 3
    assert gif_path.exists()
    with Image.open(gif_path) as loaded_gif:
        assert loaded_gif.n_frames == 3
        assert loaded_gif.info.get("loop") == 0

    sb_path = tmp_path / "storyboard.png"
    render_storyboard(
        image=img,
        primary_maps=primary,
        secondary_maps=secondary,
        output_path=sb_path,
        raw_shapes=shapes,
        max_cols=None,
        cols_per_row=2,
    )
    assert sb_path.exists() and sb_path.stat().st_size > 0

    df = pd.DataFrame(
        {
            "depth_fraction": [0.33, 0.66, 1.0],
            "jlens_map": [0.2, 0.5, 0.8],
            "spatial_cosine_sim": [0.3, 0.6, 0.85],
            "erank": [12.0, 7.0, 3.2],
        }
    )
    plot_path = tmp_path / "traj_plot.png"
    render_trajectory_plot(df, output_path=plot_path)
    assert plot_path.exists() and plot_path.stat().st_size > 0
