# `seewhodis`

Layer-wise interpretability and **Global Identity Workspace (`J-space`)** diagnostics for PyTorch image classification and metric-learning / re-identification models.

`seewhodis` compares complementary attribution lenses across every hooked layer or block:
1. **Contrastive `LayerCAM` / `Finer-CAM` ($J_l(x)$) & Classic `Grad-CAM`**: Single-backward-pass gradient saliency, supporting target-minus-confuser contrastive attribution (`Finer-CAM`) and global channel-pooled `Grad-CAM` (`cam_mode="gradcam"`).
2. **Vision Jacobian Lens ($\bar{J}_l$)**: Corpus-averaged linear transport from layer $l$ to the final embedding/logit space, enabling calibration-centered spatial `J-space` heatmaps, zero-continuation early retrieval, and SVD effective rank (`erank`) analysis.

## Installation

Install in editable mode inside your active `conda` environment or `venv`:

```bash
pip install -e ".[dev]"
```

Include `timm` support if loading `timm:*` model factories:

```bash
pip install -e ".[timm,dev]"
```

## Quickstart (Python API)

```python
from PIL import Image
from seewhodis import (
    CNNAdapter,
    LayerCAMAnalyzer,
    VisionJLensAnalyzer,
    render_layer_map,
    render_storyboard,
    render_trajectory_gif,
)

# 1. Wrap any PyTorch model (no export format required)
adapter = CNNAdapter(model)
adapter.validate(input_size=(3, 224, 224))

# 2. Fit and store a Vision Jacobian Lens on held-out calibration images
lens = VisionJLensAnalyzer(adapter).fit(calib_loader, chunk_size=32, show_progress=True)
lens.save("lenses/my_model_lens.pt")

# 3. Attribute a single layer or full depth trajectory (cam_mode="auto" uses signed_layercam on ViTs)
cam = LayerCAMAnalyzer(adapter, cam_mode="auto")
gradcam = LayerCAMAnalyzer(adapter, cam_mode="gradcam")
finer_maps = cam.attribute(x, target_vec=z_target, confuser_vec=z_confuser, alpha=0.5)
jlens_maps = lens.attribute(
    x,
    target_vec=z_target,
    confuser_vec=z_confuser,
    alpha=0.5,
    center="calib_mean",
    activation_mode="auto",
    normalize_mode="global",
    reference_maps=finer_maps.maps,
)

img = Image.open("query.jpg").convert("RGB")
render_layer_map(img, finer_maps.maps["stage3"], title="stage3 (Finer-CAM)", output_path="stage3.png")
out_path, frames = render_trajectory_gif(
    image=img,
    primary_maps=finer_maps.maps,
    secondary_maps=jlens_maps.maps,
    output_path="trajectory.gif",
    return_frames=True,
)
render_storyboard(
    image=img,
    primary_maps=finer_maps.maps,
    secondary_maps=jlens_maps.maps,
    output_path="storyboard.png",
    max_cols=None,
    cols_per_row=6,
)
```

## Quickstart (CLI)

```bash
# Validate a standalone bundle (see docs/bundle_contract.md)
seewhodis validate --bundle path/to/bundle
seewhodis layers --bundle path/to/bundle

# Fit and save a lens with progress reporting
seewhodis fit --bundle path/to/bundle --output lenses/model_lens.pt --show-progress

# Render a single layer saliency map (layercam | finercam | gradcam | jlens)
seewhodis map --bundle path/to/bundle --lens lenses/model_lens.pt \
  --image query.jpg --layer stage3 --mode jlens --center calib_mean --output stage3_jlens.png

# Render an animated GIF across all hooked layers (use --jlens-normalize-mode global for Transformer depth trajectories)
seewhodis gif --bundle path/to/bundle --lens lenses/model_lens.pt \
  --image query.jpg --mode both --jlens-activation auto --jlens-normalize-mode global \
  --output trajectory.gif --storyboard storyboard.png

# Compute full workspace metrics (erank, spatial agreement, sign diagnostics, zero-continuation mAP, deletion AUC)
seewhodis analyze --bundle path/to/bundle --lens lenses/model_lens.pt --jlens-activation auto --output metrics.parquet
```

### Transformer Middle-Layer Sign Inversion & Diagnostics
- `LayerCAMAnalyzer(..., cam_mode="auto")` (default) automatically selects `signed_layercam` (`F.relu((grad * act).sum(dim=1))`) on `BN_CLS_HW`/`BN_HW` Transformer blocks to avoid blank/sparse maps on zero-centered residual streams; `ViTAdapter` also auto-reads `model.num_prefix_tokens` (e.g. `5` for DINOv2 with 4 register tokens).
- Use `normalize_mode="global"` (or `--jlens-normalize-mode global`) to scale trajectories by peak magnitude across depth so weak nonlinear middle layers are not stretched to `1.0` noise.
- Use `activation_mode="auto"` (with `reference_maps=cam_res.maps`) or `"abs"` to mitigate background/sink sign inversion where `-proj` correlates positively with the target direction.
- Pass `foreground_mask=...` with `mask_background=True` (or `--mask-background` in `analyze`) to suppress corner sink saturation prior to normalization, and inspect `layer_stats` (`neg_energy_frac`, `sign_inverted_frac`, `bg_leakage`) or `WorkspaceReport` columns (`jlens_signed_cam_cos`, `jlens_neg_energy_frac`, `jlens_sign_inverted_frac`).

*(Pass `--trust-remote-code` / `trust_remote_code=True` when loading a bundle that uses a colocated `model.py` builder.)*

## Standalone Model & Bundle Contract

`seewhodis` works directly on any `torch.nn.Module` in Python, or via portable bundle directories documented in [docs/bundle_contract.md](docs/bundle_contract.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
