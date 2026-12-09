"""End-to-end CLI tests across validate, layers, fit, map, gif, and analyze."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from seewhodis import export_bundle
from seewhodis.cli import main


def _make_cli_bundle(root: Path) -> tuple[Path, Path]:
    class _MiniCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(inplace=False))
            self.stage2 = nn.Sequential(nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(inplace=False))
            self.head = nn.Linear(6, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.stage2(self.stage1(x)).mean(dim=(2, 3))
            return torch.nn.functional.normalize(self.head(feat), p=2, dim=-1)

    img_dir = root / "imgs"
    img_dir.mkdir(parents=True)
    img_paths = []
    for idx, color in enumerate([(200, 30, 30), (30, 200, 30), (30, 30, 200)]):
        p = img_dir / f"img_{idx}.png"
        Image.new("RGB", (32, 32), color=color).save(p)
        img_paths.append(p)

    bundle_dir = export_bundle(
        output_dir=root / "bundle",
        model=_MiniCNN(),
        arch_family="cnn",
        input_size=(3, 16, 16),
        calib_paths=img_paths,
        probe_payload={
            "gallery_ids": ["a", "b"],
            "gallery_vectors": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            "probes": [
                {
                    "image_path": str(img_paths[0]),
                    "true_id": "a",
                    "confuser_id": "b",
                    "split_type": "known_match",
                }
            ],
        },
    )
    (bundle_dir / "model.py").write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "def build_model(cfg):\n"
        "    class _MiniCNN(nn.Module):\n"
        "        def __init__(self):\n"
        "            super().__init__()\n"
        "            self.stage1 = nn.Sequential(\n"
        "                nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(inplace=False)\n"
        "            )\n"
        "            self.stage2 = nn.Sequential(\n"
        "                nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(inplace=False)\n"
        "            )\n"
        "            self.head = nn.Linear(6, 4)\n"
        "        def forward(self, x):\n"
        "            feat = self.stage2(self.stage1(x)).mean(dim=(2, 3))\n"
        "            return torch.nn.functional.normalize(self.head(feat), p=2, dim=-1)\n"
        "    return _MiniCNN()\n",
        encoding="utf-8",
    )
    return bundle_dir, img_paths[0]


def test_cli_full_workflow(tmp_path: Path) -> None:
    bundle_dir, query_img = _make_cli_bundle(tmp_path)
    lens_path = tmp_path / "lens.pt"
    out_dir = tmp_path / "out"

    assert (
        main(
            [
                "validate",
                "--bundle",
                str(bundle_dir),
                "--require-calib",
                "--require-probes",
                "--trust-remote-code",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "layers",
                "--bundle",
                str(bundle_dir),
                "--trust-remote-code",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "fit",
                "--bundle",
                str(bundle_dir),
                "--output",
                str(lens_path),
                "--trust-remote-code",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert lens_path.exists()

    for mode in ("layercam", "signed_layercam", "layercam_abs", "finercam", "gradcam", "jlens"):
        map_png = out_dir / f"stage1_{mode}.png"
        assert (
            main(
                [
                    "map",
                    "--bundle",
                    str(bundle_dir),
                    "--lens",
                    str(lens_path),
                    "--image",
                    str(query_img),
                    "--target-image",
                    str(bundle_dir.parent / "imgs" / "img_1.png"),
                    "--layer",
                    "stage1",
                    "--mode",
                    mode,
                    "--output",
                    str(map_png),
                    "--trust-remote-code",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )
        assert map_png.exists()

    gif_path = out_dir / "traj.gif"
    sb_path = out_dir / "storyboard.png"
    assert (
        main(
            [
                "gif",
                "--bundle",
                str(bundle_dir),
                "--lens",
                str(lens_path),
                "--probe-idx",
                "0",
                "--mode",
                "both",
                "--normalize-mode",
                "per_layer",
                "--jlens-normalize-mode",
                "global",
                "--cam-mode",
                "auto",
                "--jlens-activation",
                "auto",
                "--output",
                str(gif_path),
                "--storyboard",
                str(sb_path),
                "--trust-remote-code",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert gif_path.exists() and sb_path.exists()

    parquet_path = out_dir / "metrics.parquet"
    plot_path = out_dir / "traj_plot.png"
    assert (
        main(
            [
                "analyze",
                "--bundle",
                str(bundle_dir),
                "--lens",
                str(lens_path),
                "--output",
                str(parquet_path),
                "--plot",
                str(plot_path),
                "--compute-faithfulness",
                "--cam-mode",
                "auto",
                "--jlens-activation",
                "auto",
                "--jlens-normalize-mode",
                "global",
                "--mask-background",
                "--trust-remote-code",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    df = pd.read_parquet(parquet_path)
    assert len(df) == 2
    assert "erank" in df.columns
    for col in ("jlens_signed_cam_cos", "jlens_neg_energy_frac", "jlens_sign_inverted_frac"):
        assert col in df.columns
    assert plot_path.exists()
