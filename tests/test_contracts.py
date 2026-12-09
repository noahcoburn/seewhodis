"""Tests for BundleContract validation, export_bundle, and ModelBundle loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image

from seewhodis import (
    BundleValidationError,
    ModelBundle,
    export_bundle,
    register_model_builder,
    validate_bundle,
)


class _TinyCNN(nn.Module):
    def __init__(self, embed_dim: int = 8) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(inplace=False))
        self.stage2 = nn.Sequential(nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(inplace=False))
        self.head = nn.Linear(6, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        pooled = x.mean(dim=(2, 3))
        return torch.nn.functional.normalize(self.head(pooled), p=2, dim=-1)


def _save_dummy_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(120, 80, 40)).save(path)
    return path


def test_export_and_load_with_colocated_model_py(tmp_path: Path) -> None:
    model = _TinyCNN(embed_dim=8)
    img1 = _save_dummy_image(tmp_path / "imgs" / "a.png")
    img2 = _save_dummy_image(tmp_path / "imgs" / "b.png")
    bundle_dir = export_bundle(
        output_dir=tmp_path / "bundle",
        model=model,
        arch_family="cnn",
        input_size=(3, 16, 16),
        calib_paths=[img1, img2],
        probe_payload={
            "gallery_ids": ["id1"],
            "gallery_vectors": [[1.0] + [0.0] * 7],
            "probes": [{"image_path": str(img1), "true_id": "id1", "split_type": "known_match"}],
        },
    )
    (bundle_dir / "model.py").write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "def build_model(cfg):\n"
        "    class _TinyCNN(nn.Module):\n"
        "        def __init__(self):\n"
        "            super().__init__()\n"
        "            self.stage1 = nn.Sequential(\n"
        "                nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(inplace=False)\n"
        "            )\n"
        "            self.stage2 = nn.Sequential(\n"
        "                nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(inplace=False)\n"
        "            )\n"
        "            self.head = nn.Linear(6, 8)\n"
        "        def forward(self, x):\n"
        "            x = self.stage2(self.stage1(x)).mean(dim=(2, 3))\n"
        "            return torch.nn.functional.normalize(self.head(x), p=2, dim=-1)\n"
        "    return _TinyCNN()\n",
        encoding="utf-8",
    )

    manifest = validate_bundle(bundle_dir, require_calib=True, require_probes=True)
    assert manifest.arch_family == "cnn"
    with pytest.raises(BundleValidationError, match="trust_remote_code=True"):
        ModelBundle.load(bundle_dir)

    bundle = ModelBundle.load(bundle_dir, trust_remote_code=True)
    assert len(bundle.calib_records) == 2
    assert len(bundle.probes) == 1
    assert bundle.adapter.layer_names == ["stage1", "stage2"]


def test_load_via_registered_builder(tmp_path: Path) -> None:
    register_model_builder("test_tiny_cnn", lambda cfg: _TinyCNN(embed_dim=cfg["embed_dim"]))
    model = _TinyCNN(embed_dim=6)
    bundle_dir = export_bundle(
        output_dir=tmp_path / "bundle_reg",
        model=model,
        arch_family="cnn",
        input_size=(3, 16, 16),
        model_factory="test_tiny_cnn",
        model_config={"embed_dim": 6},
    )
    bundle = ModelBundle.load(bundle_dir)
    out = bundle.model(torch.randn(1, 3, 16, 16))
    assert out.shape == (1, 6)


def test_validate_bundle_rejects_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(BundleValidationError, match="does not exist"):
        validate_bundle(tmp_path / "missing")

    bad_dir = tmp_path / "bad_bundle"
    bad_dir.mkdir()
    with pytest.raises(BundleValidationError, match="model_manifest.json"):
        validate_bundle(bad_dir)

    (bad_dir / "model_manifest.json").write_text(
        json.dumps({"arch_family": "unknown", "input_size": [3, 16, 16]}),
        encoding="utf-8",
    )
    with pytest.raises(BundleValidationError, match="arch_family"):
        validate_bundle(bad_dir)

    (bad_dir / "model_manifest.json").write_text(
        json.dumps(
            {
                "arch_family": "cnn",
                "input_size": [3, 16, 16],
                "normalize_mean": [0.5, 0.5, 0.5],
                "normalize_std": [0.2, 0.2, 0.2],
                "weights_path": "missing.safetensors",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(BundleValidationError, match="Weights file"):
        validate_bundle(bad_dir)

    (bad_dir / "missing.safetensors").write_bytes(b"")
    (bad_dir / "calib_manifest.csv").write_text("wrong_col\nx.png\n", encoding="utf-8")
    with pytest.raises(BundleValidationError, match="image_path"):
        validate_bundle(bad_dir, require_calib=True)


def test_load_bundle_requires_instantiation_mechanism(tmp_path: Path) -> None:
    model = _TinyCNN(embed_dim=4)
    bundle_dir = export_bundle(
        output_dir=tmp_path / "no_factory",
        model=model,
        arch_family="custom",
        input_size=(3, 16, 16),
    )
    with pytest.raises(BundleValidationError, match="Cannot instantiate model"):
        ModelBundle.load(bundle_dir)

    # Caller-supplied model= still works cleanly
    bundle = ModelBundle.load(bundle_dir, model=_TinyCNN(embed_dim=4))
    assert bundle.adapter.layer_names == ["stage1", "stage2"]


def test_bundle_preserves_and_validates_prefix_tokens(tmp_path: Path) -> None:
    class _RegViTBundleModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patches = torch.zeros(x.shape[0], 16, 4, device=x.device)
            prefix = torch.ones(x.shape[0], 5, 4, device=x.device)
            tokens = torch.cat([prefix, patches], dim=1) + x.mean(dim=(2, 3))[:, :1].unsqueeze(1)
            tokens = self.blocks[0](tokens)
            return tokens.mean(dim=1)

    bundle_dir = export_bundle(
        output_dir=tmp_path / "reg_vit_bundle",
        model=_RegViTBundleModel(),
        arch_family="vit",
        input_size=(3, 16, 16),
        hook_specs=[
            {"name": "blocks.0", "stage_idx": 1, "layout": "BN_CLS_HW", "prefix_tokens": 5}
        ],
    )
    bundle = ModelBundle.load(bundle_dir, model=_RegViTBundleModel(), validate=True)
    assert bundle.adapter.hook_specs[0].prefix_tokens == 5

    # Invalid prefix_tokens=0 for BN_CLS_HW fails manifest validation
    bad_manifest_path = bundle_dir / "model_manifest.json"
    bad_manifest = json.loads(bad_manifest_path.read_text(encoding="utf-8"))
    bad_manifest["hook_specs"][0]["prefix_tokens"] = 0
    bad_manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(BundleValidationError, match="prefix_tokens"):
        validate_bundle(bundle_dir)
