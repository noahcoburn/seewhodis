"""Standalone bundle loader, model factory registry, and dataset utilities."""

from __future__ import annotations

import csv
import importlib
import importlib.util
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from safetensors.torch import load_file as load_safetensors_file
from torch.utils.data import DataLoader, Dataset

from seewhodis.adapters.base import HookSpec, ModelAdapter
from seewhodis.adapters.cnn import CNNAdapter
from seewhodis.adapters.swin import SwinAdapter
from seewhodis.adapters.vit import ViTAdapter
from seewhodis.contracts import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    BundleManifest,
    BundleValidationError,
    validate_bundle,
)

LETTERBOX_FILL: tuple[int, int, int] = (124, 116, 104)

ModelBuilder = Callable[[dict[str, Any]], nn.Module]
_MODEL_BUILDERS: dict[str, ModelBuilder] = {}


def register_model_builder(name: str, builder: ModelBuilder) -> None:
    """Register a named model factory callable `(model_config) -> nn.Module`."""
    _MODEL_BUILDERS[name] = builder


def build_adapter(
    arch_family: str,
    model: nn.Module,
    hook_specs: Sequence[HookSpec] | None = None,
) -> ModelAdapter:
    """Instantiate the matching ModelAdapter for an architecture family."""
    key = arch_family.lower()
    if key == "cnn":
        return CNNAdapter(model, hook_specs=hook_specs)
    if key == "swin":
        return SwinAdapter(model, hook_specs=hook_specs)
    if key == "vit":
        return ViTAdapter(model, hook_specs=hook_specs)
    if key == "custom":
        return CNNAdapter(model, hook_specs=hook_specs)
    raise ValueError(f"Unsupported arch_family {arch_family!r}.")


class LetterboxResize:
    """Resize PIL image preserving aspect ratio and pad symmetrically to square size."""

    def __init__(self, img_size: int, fill: tuple[int, int, int] = LETTERBOX_FILL) -> None:
        self.img_size = int(img_size)
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        return ImageOps.pad(
            rgb,
            (self.img_size, self.img_size),
            method=Image.Resampling.BILINEAR,
            color=self.fill,
        )


class PreprocessTransform:
    """Deterministic PIL-to-normalized-tensor preprocessing transform."""

    def __init__(
        self,
        input_size: tuple[int, int, int],
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        mode: str = "letterbox",
    ) -> None:
        _, self.height, self.width = input_size
        self.mode = mode
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.letterbox = (
            LetterboxResize(self.height)
            if mode == "letterbox" and self.height == self.width
            else None
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        rgb = img.convert("RGB")
        if self.letterbox is not None:
            resized = self.letterbox(rgb)
        else:
            resized = rgb.resize((self.width, self.height), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return (tensor - self.mean) / self.std


def build_preprocess(
    input_size: tuple[int, int, int],
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    mode: str = "letterbox",
) -> PreprocessTransform:
    """Build deterministic RGB preprocessing transform from manifest parameters."""
    return PreprocessTransform(input_size=input_size, mean=mean, std=std, mode=mode)


def resolve_model_from_factory(
    factory_spec: str,
    model_config: dict[str, Any],
) -> nn.Module:
    """Instantiate a model from registry, `timm:*`, `torchvision:*`, or `module:callable`."""
    if factory_spec in _MODEL_BUILDERS:
        return _MODEL_BUILDERS[factory_spec](model_config)

    if factory_spec.startswith("timm:"):
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "Loading 'timm:*' factories requires `timm`. "
                "Install with `pip install seewhodis[timm]`."
            ) from exc
        model_name = factory_spec.split(":", 1)[1]
        return timm.create_model(model_name, **model_config)

    if factory_spec.startswith("torchvision:"):
        from torchvision import models as tv_models

        model_name = factory_spec.split(":", 1)[1]
        if not hasattr(tv_models, model_name):
            raise BundleValidationError(f"Unknown torchvision model '{model_name}'.")
        fn = getattr(tv_models, model_name)
        return fn(**model_config)

    if ":" in factory_spec:
        mod_path, attr_name = factory_spec.split(":", 1)
        module = importlib.import_module(mod_path)
        fn = getattr(module, attr_name)
        return fn(model_config) if model_config else fn()

    raise BundleValidationError(
        f"Unrecognized model_factory {factory_spec!r}. Use 'timm:<name>', 'torchvision:<name>', "
        "'module.path:fn', or register via seewhodis.register_model_builder()."
    )


def _load_colocated_model(
    bundle_dir: Path,
    model_config: dict[str, Any],
    trust_remote_code: bool = False,
) -> nn.Module | None:
    model_py = bundle_dir / "model.py"
    if not model_py.exists():
        return None
    if not trust_remote_code:
        raise BundleValidationError(
            f"Bundle contains colocated '{model_py.name}', which executes Python code. "
            "Pass trust_remote_code=True (or --trust-remote-code) to allow loading it, "
            "or specify 'model_factory' / pass model= directly."
        )
    spec = importlib.util.spec_from_file_location("_seewhodis_bundle_model", model_py)
    if spec is None or spec.loader is None:
        raise BundleValidationError(f"Could not load {model_py}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_model"):
        raise BundleValidationError(
            f"{model_py} must define build_model(model_config) -> nn.Module."
        )
    return module.build_model(model_config)


def load_weights(
    model: nn.Module,
    weights_path: str | Path,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Load `.safetensors` or `.pt`/`.pth` weights into a PyTorch model."""
    path = Path(weights_path)
    if path.suffix == ".safetensors":
        state_dict = load_safetensors_file(str(path), device="cpu")
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(raw, dict):
            if "state_dict" in raw:
                state_dict = raw["state_dict"]
            elif "model" in raw:
                state_dict = raw["model"]
            else:
                state_dict = raw
        else:
            raise BundleValidationError(
                f"Expected a state_dict in {path}, got {type(raw).__name__}."
            )
    model.load_state_dict(state_dict, strict=strict)
    model.to(device)
    model.eval()
    return model


@dataclass(frozen=True)
class ProbeSample:
    """Single probe metadata entry from probe_triplets.json."""

    image_path: str
    true_id: str | None = None
    confuser_id: str | None = None
    split_type: str = "unknown"
    mask_path: str | None = None


class ImageManifestDataset(Dataset[tuple[torch.Tensor, dict[str, Any]]]):
    """Dataset reading image paths from a manifest and returning `(tensor, metadata)`."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        transform: Callable[[Image.Image], torch.Tensor],
        bundle_dir: Path | None = None,
    ) -> None:
        self.records = records
        self.transform = transform
        self.bundle_dir = bundle_dir

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute() and self.bundle_dir is not None:
            candidate = self.bundle_dir / p
            if candidate.exists():
                return candidate
        return p

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        rec = dict(self.records[index])
        img_path = self._resolve_path(str(rec["image_path"]))
        with Image.open(img_path) as img:
            tensor = self.transform(img.convert("RGB"))
        rec["resolved_path"] = str(img_path)
        return tensor, rec


def load_calib_records(calib_csv: Path) -> list[dict[str, Any]]:
    with open(calib_csv, newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def build_image_folder_loader(
    image_dir: str | Path,
    transform: Callable[[Image.Image], torch.Tensor],
    batch_size: int = 32,
) -> DataLoader[tuple[torch.Tensor, dict[str, Any]]]:
    """Create a deterministic DataLoader from a directory of images."""
    root = Path(image_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images found in {root}.")
    records = [{"image_path": str(p), "identity": p.parent.name} for p in paths]
    ds = ImageManifestDataset(records, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


class ModelBundle:
    """Loaded, validated bundle packaging model, adapter, preprocessing, and optional loaders."""

    def __init__(
        self,
        bundle_dir: Path,
        manifest: BundleManifest,
        model: nn.Module,
        adapter: ModelAdapter,
        preprocess: PreprocessTransform,
        calib_records: list[dict[str, Any]] | None = None,
        gallery_ids: list[str] | None = None,
        gallery_vectors: torch.Tensor | None = None,
        probes: list[ProbeSample] | None = None,
    ) -> None:
        self.bundle_dir = bundle_dir
        self.manifest = manifest
        self.model = model
        self.adapter = adapter
        self.preprocess = preprocess
        self.calib_records = calib_records or []
        self.gallery_ids = gallery_ids or []
        self.gallery_vectors = gallery_vectors
        self.probes = probes or []

    @classmethod
    def load(
        cls,
        bundle_dir: str | Path,
        model: nn.Module | None = None,
        weights_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        validate: bool = True,
        strict: bool = True,
        trust_remote_code: bool = False,
    ) -> ModelBundle:
        """Load and validate a BundleContract directory."""
        root = Path(bundle_dir)
        manifest = validate_bundle(root)

        resolved_model = model
        if resolved_model is None and manifest.model_factory is not None:
            resolved_model = resolve_model_from_factory(
                manifest.model_factory, manifest.model_config
            )
        if resolved_model is None:
            resolved_model = _load_colocated_model(
                root,
                manifest.model_config,
                trust_remote_code=trust_remote_code,
            )
        if resolved_model is None and manifest.arch_family in _MODEL_BUILDERS:
            resolved_model = _MODEL_BUILDERS[manifest.arch_family](manifest.model_config)
        if resolved_model is None:
            raise BundleValidationError(
                "Cannot instantiate model from bundle: set 'model_factory' in model_manifest.json, "
                "add colocated 'model.py:build_model', register a builder via "
                "seewhodis.register_model_builder(), or pass model= to ModelBundle.load()."
            )

        ckpt_file = (
            Path(weights_path)
            if weights_path is not None
            else (root / manifest.weights_path)
        )
        load_weights(resolved_model, ckpt_file, device=device, strict=strict)

        hook_specs: list[HookSpec] | None = None
        if manifest.hook_specs is not None:
            hook_specs = [
                HookSpec(
                    name=h.name,
                    stage_idx=h.stage_idx,
                    layout=h.layout,  # type: ignore[arg-type]
                    spatial_hw=h.spatial_hw,
                    prefix_tokens=h.prefix_tokens,
                )
                for h in manifest.hook_specs
            ]
        adapter = build_adapter(manifest.arch_family, resolved_model, hook_specs=hook_specs)
        if validate:
            adapter.validate(manifest.input_size)

        preprocess = build_preprocess(
            manifest.input_size,
            mean=manifest.normalize_mean,
            std=manifest.normalize_std,
            mode=manifest.preprocess,
        )

        calib_records: list[dict[str, Any]] | None = None
        calib_csv = root / "calib_manifest.csv"
        if calib_csv.exists():
            calib_records = load_calib_records(calib_csv)

        gallery_ids: list[str] | None = None
        gallery_vectors: torch.Tensor | None = None
        probes: list[ProbeSample] | None = None
        probes_json = root / "probe_triplets.json"
        if probes_json.exists():
            with open(probes_json, encoding="utf-8") as handle:
                payload = json.load(handle)
            gallery_ids = [str(g) for g in payload.get("gallery_ids", [])]
            raw_vecs = payload.get("gallery_vectors", [])
            if raw_vecs:
                gallery_vectors = torch.tensor(raw_vecs, dtype=torch.float32)
            probes = [
                ProbeSample(
                    image_path=str(p["image_path"]),
                    true_id=p.get("true_id"),
                    confuser_id=p.get("confuser_id"),
                    split_type=str(p.get("split_type", "unknown")),
                    mask_path=p.get("mask_path"),
                )
                for p in payload.get("probes", [])
            ]

        return cls(
            bundle_dir=root,
            manifest=manifest,
            model=resolved_model,
            adapter=adapter,
            preprocess=preprocess,
            calib_records=calib_records,
            gallery_ids=gallery_ids,
            gallery_vectors=gallery_vectors,
            probes=probes,
        )

    def make_calib_loader(
        self,
        batch_size: int = 32,
        max_samples: int | None = None,
    ) -> DataLoader[tuple[torch.Tensor, dict[str, Any]]]:
        """Build deterministic DataLoader over calib_manifest.csv."""
        if not self.calib_records:
            raise BundleValidationError(
                f"No calibration records available in {self.bundle_dir / 'calib_manifest.csv'}."
            )
        recs = self.calib_records[:max_samples] if max_samples is not None else self.calib_records
        ds = ImageManifestDataset(recs, transform=self.preprocess, bundle_dir=self.bundle_dir)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    def make_probe_loader(
        self,
        batch_size: int = 16,
        max_samples: int | None = None,
    ) -> DataLoader[tuple[torch.Tensor, dict[str, Any]]]:
        """Build deterministic DataLoader over probe_triplets.json entries."""
        if not self.probes:
            raise BundleValidationError(
                f"No probe entries available in {self.bundle_dir / 'probe_triplets.json'}."
            )
        items = self.probes[:max_samples] if max_samples is not None else self.probes
        recs = [
            {
                "image_path": p.image_path,
                "true_id": p.true_id or "",
                "confuser_id": p.confuser_id or "",
                "split_type": p.split_type,
                "mask_path": p.mask_path or "",
            }
            for p in items
        ]
        ds = ImageManifestDataset(recs, transform=self.preprocess, bundle_dir=self.bundle_dir)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    def gallery_vector_for_id(self, identity: str) -> torch.Tensor | None:
        """Return mean L2-normalized gallery prototype vector for an identity."""
        if self.gallery_vectors is None or not self.gallery_ids:
            return None
        indices = [i for i, gid in enumerate(self.gallery_ids) if gid == identity]
        if not indices:
            return None
        proto = self.gallery_vectors[indices].mean(dim=0)
        return torch.nn.functional.normalize(proto, p=2, dim=0)
