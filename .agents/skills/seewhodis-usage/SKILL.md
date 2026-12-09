---
name: seewhodis-usage
description: Guide for agents and practitioners using seewhodis to validate PyTorch models, fit Vision Jacobian Lenses, generate LayerCAM/Finer-CAM/J-Lens saliency maps and GIFs, and evaluate Global Identity Workspace metrics.
---

# Using `seewhodis` Effectively

Follow this workflow when analyzing PyTorch image classification or metric-learning / re-identification models with `seewhodis`.

## 1. Choose Direct Python API vs. Standalone Bundle

- **Already in Python with an `nn.Module`?** Wrap it directly with `CNNAdapter(model)`, `SwinAdapter(model)`, or `ViTAdapter(model)`. No export step is required.
- **Using the CLI or handing off across repos?** Export a compliant directory with `seewhodis.export_bundle(...)` conforming to `docs/bundle_contract.md`, then validate it first:
  ```bash
  seewhodis validate --bundle path/to/bundle
  seewhodis layers --bundle path/to/bundle
  ```
  *(If the bundle uses a colocated `model.py`, pass `--trust-remote-code` / `trust_remote_code=True` explicitly.)*

## 2. Always Validate Before Fitting

Call `adapter.validate((3, H, W))` (or `seewhodis validate`) before running calibration. It catches `inplace=True` activations, broken gradient paths, and incorrect `HookSpec` layouts immediately on a single dummy forward+backward pass.

## 3. Fit and Reuse the Jacobian Lens (`LENS`)

Fitting $\bar{J}_l$ requires a held-out calibration loader (128–256 images recommended; never overlap with evaluation probes). Save the fitted lens locally so subsequent map, GIF, and metric runs require zero re-fitting:
```python
lens = VisionJLensAnalyzer(adapter).fit(calib_loader, chunk_size=32)
lens.save("my_lens.pt")
```

## 4. Pick the Right Saliency Mode

| Mode | Question Answered | Inputs Needed |
| :--- | :--- | :--- |
| `layercam` / `signed_layercam` / `layercam_abs` | Where does *this image* activate pixel-wise gradients toward the target? | `target_vec` / `target_class` (`cam_mode="auto"` selects `signed_layercam` on ViTs, `layercam` on CNNs) |
| `finercam` | Which fine-grained regions separate target from a look-alike confuser? | `target_vec` + `confuser_vec`, `alpha` (e.g. `0.5`) |
| `gradcam` | Which regions drive global channel-pooled gradient importance? | `target_vec` / `target_class` (`LayerCAMAnalyzer(..., cam_mode="gradcam")`) |
| `jlens` | Where does the *input-invariant linear workspace* $\bar{J}_l$ read centered identity? | Fitted `LENS` + target/confuser direction (`center="calib_mean"` by default) |

- Use `normalize_mode="per_layer"` to see *where* attention shifts at each layer, and `"global"` (e.g. `normalize_mode="global"` / `--jlens-normalize-mode global`) to inspect *magnitude buildup* across depth without stretching weak middle Transformer layers to `1.0`.
- For middle Transformer blocks with background/sink sign inversion, set `activation_mode="auto"` (passing `reference_maps=cam_res.maps`, or standalone negative-energy/peak fallback) or `"abs"`, optionally with `foreground_mask` + `mask_background=True` to zero corner sinks prior to min-max normalization.
- Use `layers=["layer_name"]` (or CLI `seewhodis map --layer ...`) for single-layer inspection, `render_storyboard(..., max_cols=None, cols_per_row=6)` to inspect every layer without subsampling, and `seewhodis gif --mode both --jlens-activation auto --jlens-normalize-mode global` to compare `LayerCAM`/`Finer-CAM` against `J-Lens` side-by-side.

## 5. Interpreting Quantitative Workspace Metrics

- **High `jlens_map` + rising `spatial_cosine_sim` + dropping `erank`**: Evidence of a compact, linear Global Identity Workspace (`J-space`).
- **Jumps in `jlens_map` at stage boundaries**: Stage-gated routing (common in Swin `PatchMerging` or CNN attention stages).
- **High `LayerCAM` faithfulness (`deletion_auc`) paired with flat `J-Lens` (`jlens_map` near chance)**: Dynamic, input-conditioned nonlinear routing rather than a shared linear basis.
- **High `jlens_neg_energy_frac` / `jlens_sign_inverted_frac` or negative `jlens_signed_cam_cos`**: Sign inversion in that layer's linear projection (`-proj` aligns with foreground target direction); enable `jlens_activation_mode="auto"` or inspect `signed_maps` and `layer_stats` (`neg_energy_frac`, `sign_inverted_frac`, `bg_leakage`).
