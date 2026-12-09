# `seewhodis` Model & Bundle Contract

`seewhodis` is standalone and independent of any training framework. It supports two integration levels so you never have to rewrite your models or adopt a proprietary training stack.

---

## Level 1: Direct Python API (Zero Export Required)

Pass any PyTorch `nn.Module` directly into `CNNAdapter`, `SwinAdapter`, or `ViTAdapter` (or pass explicit `HookSpec`s to any adapter).

### Model Requirements (Checked by `adapter.validate(input_size)`)

1. **No `inplace=True` operations**: Layers such as `nn.ReLU(inplace=True)`, `nn.Hardswish(inplace=True)`, or `nn.Dropout(inplace=True)` mutate tensors in-place and break PyTorch backward hooks / `torch.autograd.grad` version counters. Set `inplace=False` everywhere.
2. **Spatial-convertible hooked outputs**: Each hooked module output must match one of four layouts:
   - `"BCHW"`: `[B, C, H, W]` (standard CNNs)
   - `"BHWC"`: `[B, H, W, C]` (channel-last Swin / ConvNeXt)
   - `"BN_CLS_HW"`: `[B, prefix_tokens + H*W, C]` (`[CLS]` token at index `0`, optional register tokens `1..prefix_tokens-1`, followed by `H*W` spatial tokens; `prefix_tokens` defaults to `1` or `model.num_prefix_tokens`)
   - `"BN_HW"`: `[B, H*W, C]` (spatial tokens without `[CLS]`)
3. **Differentiable path**: In `eval()` mode, running a dummy forward + backward pass must produce non-`None` gradients on every hooked module output.

---

## Level 2: Portable Bundle Directory (`BundleContract`)

For CLI usage (`seewhodis validate`, `fit`, `map`, `gif`, `analyze`) or cross-repo handoff, package a directory conforming to `BundleContract`:

```text
my_bundle/
├── model_manifest.json          # Required
├── weights.safetensors          # Required (or weights.pt state_dict)
├── model.py                     # Optional: defines build_model(model_config) -> nn.Module
├── calib_manifest.csv           # Optional (required for `fit` / `analyze`)
└── probe_triplets.json          # Optional (required for `analyze`)
```

### `model_manifest.json` Schema

| Field | Required | Type | Description |
| :--- | :--- | :--- | :--- |
| `arch_family` | Yes | `"cnn" \| "swin" \| "vit" \| "custom"` | Selects default adapter & layout conventions |
| `input_size` | Yes | `[int, int, int]` | `[C, H, W]`, e.g. `[3, 224, 224]` |
| `normalize_mean` | Yes | `[float, float, float]` | RGB normalization mean |
| `normalize_std` | Yes | `[float, float, float]` | RGB normalization std |
| `weights_path` | No | `string` | Relative checkpoint path (defaults to `weights.safetensors`, then `weights.pt`) |
| `model_factory` | Conditional | `string` | How to construct the model: `"timm:<name>"`, `"torchvision:<name>"`, `"pkg.mod:fn"`, or omitted if `model.py` exists (`trust_remote_code=True` required), a builder is registered via `register_model_builder()`, or `model=` is passed to `ModelBundle.load()` |
| `model_config` | No | `object` | Keyword arguments passed to `model_factory` / `build_model` |
| `hook_specs` | No | `list[object]` | Ordered `[{"name": "...", "stage_idx": 1, "layout": "BCHW", "prefix_tokens": 1}]`. If omitted, `seewhodis` auto-discovers hooks (or calls `model.get_hook_specs()`). |
| `preprocess` | No | `"letterbox" \| "resize_center_crop"` | Defaults to `"letterbox"` |

### `calib_manifest.csv` Schema (for `fit` / `analyze`)

CSV with header containing at least `image_path` (absolute or relative to the bundle directory). Optional `identity` and `split` columns are preserved if present.

### `probe_triplets.json` Schema (for `analyze` / `--probe-idx`)

```json
{
  "gallery_ids": ["id_a", "id_b"],
  "gallery_vectors": [[0.1, ...], [0.2, ...]],
  "probes": [
    {
      "image_path": "path/to/query.jpg",
      "true_id": "id_a",
      "confuser_id": "id_b",
      "split_type": "known_match"
    }
  ]
}
```

`mask_path` is optional on each probe entry for `background_leakage` evaluation.

---

## Exporting a Compliant Bundle

```python
from seewhodis import export_bundle

export_bundle(
    output_dir="bundles/my_model",
    model=my_model,
    arch_family="cnn",
    input_size=(3, 224, 224),
    model_factory="timm:resnet50",
    calib_paths=["calib/001.jpg", "calib/002.jpg"],
)
```

Validate any bundle at any time with:

```bash
seewhodis validate --bundle bundles/my_model
```
