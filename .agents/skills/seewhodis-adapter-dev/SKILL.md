---
name: seewhodis-adapter-dev
description: Guide for contributors adding or extending PyTorch ModelAdapter subclasses or standalone bundle builders in seewhodis.
---

# Developing `seewhodis` Model Adapters

Use this skill when adding support for a new vision backbone family or custom tensor layout inside `src/seewhodis/adapters/`.

## Core Contract

Every adapter subclasses `ModelAdapter` (`src/seewhodis/adapters/base.py`) and maps hooked module outputs into canonical 4D spatial tensors `HookedTensor(name, stage_idx, spatial, cls_token)` where `spatial` has shape `[B, C_l, H_l, W_l]`.

1. **Supported Layouts**:
   - `BCHW`: Standard convolutional feature maps `[B, C, H, W]`.
   - `BHWC`: Channel-last hierarchical Transformers (e.g., Swin) `[B, H, W, C]`.
   - `BN_CLS_HW`: Isotropic ViT tokens `[B, prefix_tokens + H*W, D]` with `[CLS]` at index `0` and optional register tokens (`1..prefix_tokens-1`, auto-read from `model.num_prefix_tokens`).
   - `BN_HW`: Spatial-only sequence `[B, H*W, D]` without `[CLS]`.

2. **Autograd Preservation**:
   - In `LayerCAM`, attach `retain_grad()` / tensor hooks to the module's **actual output tensor**, then apply the layout transform to both the activation and its gradient. Never `retain_grad()` on a detached or unreturned permutation.
   - In `VisionJLensAnalyzer`, inject channel perturbations `delta_l` (`[B, C_l]`) onto spatial locations only (`inject_channel_delta`), leaving `[CLS]` and register tokens (`:prefix_tokens`) untouched for `BN_CLS_HW`.

3. **Validation Gate**:
   - Implement `discover_hook_specs(model)` cleanly: prefer `model.get_hook_specs()` if defined, otherwise introspect standard module naming conventions.
   - Always test new adapters with `adapter.validate(input_size)` and add unit tests in `tests/test_adapters.py` covering shape normalization, hook cleanup, and `inplace=True` rejection.
