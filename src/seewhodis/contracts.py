"""Standalone BundleContract schema validation and export utilities."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch.nn as nn
from safetensors.torch import save_file

SUPPORTED_ARCH_FAMILIES = ("cnn", "swin", "vit", "custom")
SUPPORTED_LAYOUTS = ("BCHW", "BHWC", "BN_CLS_HW", "BN_HW")
SUPPORTED_PREPROCESS = ("letterbox", "resize_center_crop")

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class BundleValidationError(ValueError):
    """Raised when a model bundle directory or manifest violates BundleContract."""


@dataclass(frozen=True)
class HookSpecDict:
    """Validated serializable hook specification entry."""

    name: str
    stage_idx: int
    layout: str = "BCHW"
    spatial_hw: tuple[int, int] | None = None
    prefix_tokens: int = 1


@dataclass(frozen=True)
class BundleManifest:
    """Validated representation of a bundle's model_manifest.json."""

    arch_family: str
    input_size: tuple[int, int, int]
    normalize_mean: tuple[float, float, float]
    normalize_std: tuple[float, float, float]
    weights_path: str
    model_factory: str | None = None
    model_config: dict[str, Any] = field(default_factory=dict)
    hook_specs: tuple[HookSpecDict, ...] | None = None
    preprocess: str = "letterbox"
    dataset_name: str | None = None
    id_to_idx: dict[str, int] | None = None


def _require_float_triplet(raw: Any, field_name: str) -> tuple[float, float, float]:
    if not isinstance(raw, list | tuple) or len(raw) != 3:
        raise BundleValidationError(f"'{field_name}' must be a 3-element list of floats.")
    try:
        vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    except (TypeError, ValueError) as exc:
        raise BundleValidationError(f"'{field_name}' elements must be numeric.") from exc
    return vals


def validate_manifest(
    manifest: dict[str, Any],
    bundle_dir: Path | None = None,
) -> BundleManifest:
    """Validate raw manifest JSON dictionary against BundleContract."""
    if not isinstance(manifest, dict):
        raise BundleValidationError("model_manifest.json must be a JSON object.")

    arch_family = str(manifest.get("arch_family", "")).lower()
    if arch_family not in SUPPORTED_ARCH_FAMILIES:
        raise BundleValidationError(
            f"'arch_family' must be one of {SUPPORTED_ARCH_FAMILIES}, got {arch_family!r}."
        )

    raw_size = manifest.get("input_size")
    if not isinstance(raw_size, list | tuple) or len(raw_size) != 3:
        raise BundleValidationError("'input_size' must be a 3-element list [C, H, W].")
    try:
        input_size = (int(raw_size[0]), int(raw_size[1]), int(raw_size[2]))
    except (TypeError, ValueError) as exc:
        raise BundleValidationError("'input_size' elements must be integers.") from exc
    if any(dim <= 0 for dim in input_size):
        raise BundleValidationError(f"'input_size' dimensions must be positive, got {input_size}.")

    mean = _require_float_triplet(manifest.get("normalize_mean"), "normalize_mean")
    std = _require_float_triplet(manifest.get("normalize_std"), "normalize_std")
    if any(s <= 0 for s in std):
        raise BundleValidationError(f"'normalize_std' values must be > 0, got {std}.")

    weights_path = manifest.get("weights_path")
    if weights_path is None and bundle_dir is not None:
        if (bundle_dir / "weights.safetensors").exists():
            weights_path = "weights.safetensors"
        elif (bundle_dir / "weights.pt").exists():
            weights_path = "weights.pt"
    if not weights_path or not isinstance(weights_path, str):
        raise BundleValidationError(
            "'weights_path' is missing and neither 'weights.safetensors' "
            "nor 'weights.pt' was found."
        )

    preprocess = str(manifest.get("preprocess", "letterbox")).lower()
    if preprocess not in SUPPORTED_PREPROCESS:
        raise BundleValidationError(
            f"'preprocess' must be one of {SUPPORTED_PREPROCESS}, got {preprocess!r}."
        )

    raw_hooks = manifest.get("hook_specs")
    hook_specs: tuple[HookSpecDict, ...] | None = None
    if raw_hooks is not None:
        if not isinstance(raw_hooks, list) or len(raw_hooks) == 0:
            raise BundleValidationError("'hook_specs' must be a non-empty list when provided.")
        parsed_hooks: list[HookSpecDict] = []
        for idx, entry in enumerate(raw_hooks):
            if not isinstance(entry, dict) or "name" not in entry:
                raise BundleValidationError(f"'hook_specs[{idx}]' must be an object with 'name'.")
            layout = str(entry.get("layout", "BCHW"))
            if layout not in SUPPORTED_LAYOUTS:
                raise BundleValidationError(
                    f"'hook_specs[{idx}].layout' must be one of "
                    f"{SUPPORTED_LAYOUTS}, got {layout!r}."
                )
            raw_hw = entry.get("spatial_hw")
            spatial_hw = (int(raw_hw[0]), int(raw_hw[1])) if raw_hw is not None else None
            prefix_tokens = int(entry.get("prefix_tokens", 1))
            if prefix_tokens < 0:
                raise BundleValidationError(
                    f"'hook_specs[{idx}].prefix_tokens' must be >= 0, got {prefix_tokens}."
                )
            if layout == "BN_CLS_HW" and prefix_tokens < 1:
                raise BundleValidationError(
                    f"'hook_specs[{idx}].prefix_tokens' must be >= 1 for layout='BN_CLS_HW'."
                )
            parsed_hooks.append(
                HookSpecDict(
                    name=str(entry["name"]),
                    stage_idx=int(entry.get("stage_idx", idx + 1)),
                    layout=layout,
                    spatial_hw=spatial_hw,
                    prefix_tokens=prefix_tokens,
                )
            )
        hook_specs = tuple(parsed_hooks)

    model_config = manifest.get("model_config") or {}
    if not isinstance(model_config, dict):
        raise BundleValidationError("'model_config' must be a JSON object when provided.")

    model_factory = manifest.get("model_factory")
    if model_factory is not None and not isinstance(model_factory, str):
        raise BundleValidationError("'model_factory' must be a string when provided.")

    return BundleManifest(
        arch_family=arch_family,
        input_size=input_size,
        normalize_mean=mean,
        normalize_std=std,
        weights_path=weights_path,
        model_factory=model_factory,
        model_config=model_config,
        hook_specs=hook_specs,
        preprocess=preprocess,
        dataset_name=manifest.get("dataset_name"),
        id_to_idx=manifest.get("id_to_idx"),
    )


def validate_calib_csv(calib_path: Path) -> None:
    """Validate that calib_manifest.csv exists and contains an 'image_path' column with rows."""
    if not calib_path.exists():
        raise BundleValidationError(f"Calibration manifest not found: {calib_path}")
    with open(calib_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "image_path" not in reader.fieldnames:
            raise BundleValidationError(
                f"'{calib_path.name}' must have a header containing 'image_path'."
            )
        first_row = next(reader, None)
        if first_row is None:
            raise BundleValidationError(f"'{calib_path.name}' contains zero image rows.")


def validate_probes_json(probes_path: Path) -> None:
    """Validate probe_triplets.json structure."""
    if not probes_path.exists():
        raise BundleValidationError(f"Probe file not found: {probes_path}")
    with open(probes_path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise BundleValidationError("probe_triplets.json must be a JSON object.")
    for key in ("gallery_ids", "gallery_vectors", "probes"):
        if key not in data:
            raise BundleValidationError(f"probe_triplets.json is missing required key '{key}'.")
    if len(data["gallery_ids"]) != len(data["gallery_vectors"]):
        raise BundleValidationError(
            "probe_triplets.json 'gallery_ids' and 'gallery_vectors' lengths must match."
        )
    for idx, probe in enumerate(data["probes"]):
        if not isinstance(probe, dict) or "image_path" not in probe:
            raise BundleValidationError(
                f"probe_triplets.json probes[{idx}] must contain 'image_path'."
            )


def validate_bundle(
    bundle_dir: str | Path,
    require_calib: bool = False,
    require_probes: bool = False,
) -> BundleManifest:
    """Validate a bundle directory against BundleContract and return parsed BundleManifest."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise BundleValidationError(f"Bundle directory does not exist: {root}")

    manifest_path = root / "model_manifest.json"
    if not manifest_path.exists():
        raise BundleValidationError(f"Missing required manifest: {manifest_path}")
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            raw_manifest = json.load(handle)
    except json.JSONDecodeError as exc:
        raise BundleValidationError(f"Invalid JSON in {manifest_path}: {exc}") from exc

    manifest = validate_manifest(raw_manifest, bundle_dir=root)
    weights_file = root / manifest.weights_path
    if not weights_file.exists():
        raise BundleValidationError(f"Weights file declared in manifest not found: {weights_file}")

    if require_calib:
        validate_calib_csv(root / "calib_manifest.csv")
    if require_probes:
        validate_probes_json(root / "probe_triplets.json")

    return manifest


def export_bundle(
    output_dir: str | Path,
    model: nn.Module,
    arch_family: str,
    input_size: tuple[int, int, int] = (3, 224, 224),
    model_factory: str | None = None,
    model_config: dict[str, Any] | None = None,
    hook_specs: Sequence[dict[str, Any]] | None = None,
    normalize_mean: tuple[float, float, float] = IMAGENET_MEAN,
    normalize_std: tuple[float, float, float] = IMAGENET_STD,
    preprocess: str = "letterbox",
    calib_paths: Iterable[str | Path] | None = None,
    probe_payload: dict[str, Any] | None = None,
) -> Path:
    """Export a standalone BundleContract-compliant directory for a PyTorch model."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors = {k: v.detach().contiguous().cpu().clone() for k, v in model.state_dict().items()}
    save_file(tensors, str(out_dir / "weights.safetensors"))

    resolved_hooks = list(hook_specs) if hook_specs is not None else None
    if resolved_hooks is None and hasattr(model, "get_hook_specs"):
        raw = model.get_hook_specs()
        resolved_hooks = []
        for entry in raw:
            if isinstance(entry, dict):
                resolved_hooks.append(dict(entry))
            elif (
                hasattr(entry, "name")
                and hasattr(entry, "stage_idx")
                and hasattr(entry, "layout")
            ):
                resolved_hooks.append(
                    {
                        "name": str(entry.name),
                        "stage_idx": int(entry.stage_idx),
                        "layout": str(entry.layout),
                        "prefix_tokens": int(getattr(entry, "prefix_tokens", 1)),
                    }
                )
            elif len(entry) == 4:
                name, stage_idx, layout, prefix_tokens = entry
                resolved_hooks.append(
                    {
                        "name": str(name),
                        "stage_idx": int(stage_idx),
                        "layout": str(layout),
                        "prefix_tokens": int(prefix_tokens),
                    }
                )
            else:
                name, stage_idx, layout = entry
                resolved_hooks.append(
                    {"name": name, "stage_idx": int(stage_idx), "layout": str(layout)}
                )

    manifest: dict[str, Any] = {
        "arch_family": arch_family,
        "input_size": list(input_size),
        "normalize_mean": list(normalize_mean),
        "normalize_std": list(normalize_std),
        "weights_path": "weights.safetensors",
        "model_config": model_config or {},
        "preprocess": preprocess,
    }
    if model_factory is not None:
        manifest["model_factory"] = model_factory
    if resolved_hooks is not None:
        manifest["hook_specs"] = resolved_hooks

    validate_manifest(manifest, bundle_dir=out_dir)
    with open(out_dir / "model_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    if calib_paths is not None:
        with open(out_dir / "calib_manifest.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "identity", "split"])
            writer.writeheader()
            for path in calib_paths:
                writer.writerow({"image_path": str(path), "identity": "", "split": "calib"})

    if probe_payload is not None:
        with open(out_dir / "probe_triplets.json", "w", encoding="utf-8") as handle:
            json.dump(probe_payload, handle, indent=2)

    return out_dir
