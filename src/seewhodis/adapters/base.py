"""Base ModelAdapter interface, spatial layout normalization, and hook safety checks."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

LayoutType = Literal["BCHW", "BHWC", "BN_CLS_HW", "BN_HW"]


@dataclass(frozen=True)
class HookSpec:
    """Declarative specification for a hooked module inside a PyTorch model."""

    name: str
    stage_idx: int
    layout: LayoutType = "BCHW"
    spatial_hw: tuple[int, int] | None = None
    prefix_tokens: int = 1

    def __post_init__(self) -> None:
        if self.prefix_tokens < 0:
            raise ValueError(f"HookSpec.prefix_tokens must be >= 0, got {self.prefix_tokens}.")
        if self.layout == "BN_CLS_HW" and self.prefix_tokens < 1:
            raise ValueError(
                "HookSpec with layout='BN_CLS_HW' requires prefix_tokens >= 1; "
                "use layout='BN_HW' when no [CLS]/prefix tokens exist."
            )


@dataclass
class HookedTensor:
    """Normalized 4D spatial activation `[B, C, H, W]` with optional `[CLS]` token."""

    name: str
    stage_idx: int
    spatial: torch.Tensor
    cls_token: torch.Tensor | None = None


def _infer_grid_hw(num_patches: int, spatial_hw: tuple[int, int] | None) -> tuple[int, int]:
    if spatial_hw is not None:
        h, w = spatial_hw
        if h * w != num_patches:
            raise ValueError(
                f"Expected {h} * {w} = {h * w} spatial patches, got {num_patches}."
            )
        return h, w
    side = math.isqrt(num_patches)
    if side * side != num_patches:
        raise ValueError(
            f"Cannot infer square spatial grid from {num_patches} tokens; "
            "provide HookSpec.spatial_hw."
        )
    return side, side


def normalize_activation(
    tensor: torch.Tensor,
    spec: HookSpec,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Normalize a hooked tensor into `(spatial_bchw, cls_token)`."""
    if spec.layout == "BCHW":
        if tensor.ndim != 4:
            raise ValueError(
                f"Hook '{spec.name}' expected 4D BCHW tensor, got {tuple(tensor.shape)}."
            )
        return tensor, None

    if spec.layout == "BHWC":
        if tensor.ndim != 4:
            raise ValueError(
                f"Hook '{spec.name}' expected 4D BHWC tensor, got {tuple(tensor.shape)}."
            )
        return tensor.permute(0, 3, 1, 2), None

    if spec.layout == "BN_CLS_HW":
        prefix = spec.prefix_tokens
        if tensor.ndim != 3 or tensor.shape[1] <= prefix:
            raise ValueError(
                f"Hook '{spec.name}' expected 3D [B, {prefix}+HW, C] tensor, "
                f"got {tuple(tensor.shape)}."
            )
        cls_token = tensor[:, 0, :]
        patches = tensor[:, prefix:, :]
        h, w = _infer_grid_hw(patches.shape[1], spec.spatial_hw)
        b, _, c = patches.shape
        spatial = patches.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return spatial, cls_token

    if spec.layout == "BN_HW":
        if tensor.ndim != 3:
            raise ValueError(
                f"Hook '{spec.name}' expected 3D [B, HW, C] tensor, got {tuple(tensor.shape)}."
            )
        h, w = _infer_grid_hw(tensor.shape[1], spec.spatial_hw)
        b, _, c = tensor.shape
        spatial = tensor.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return spatial, None

    raise ValueError(f"Unsupported hook layout {spec.layout!r} on '{spec.name}'.")


def inject_channel_delta(
    tensor: torch.Tensor,
    delta: torch.Tensor,
    spec: HookSpec,
) -> torch.Tensor:
    """Add per-channel perturbation `[B, C]` across spatial positions only."""
    if spec.layout == "BCHW":
        return tensor + delta[:, :, None, None]
    if spec.layout == "BHWC":
        return tensor + delta[:, None, None, :]
    if spec.layout == "BN_CLS_HW":
        prefix = spec.prefix_tokens
        prefix_part = tensor[:, :prefix, :]
        patch_part = tensor[:, prefix:, :] + delta[:, None, :]
        return torch.cat([prefix_part, patch_part], dim=1)
    if spec.layout == "BN_HW":
        return tensor + delta[:, None, :]
    raise ValueError(f"Unsupported hook layout {spec.layout!r} on '{spec.name}'.")


_CHECKPOINT_ATTRS: tuple[str, ...] = (
    "grad_checkpointing",
    "use_checkpoint",
    "gradient_checkpointing",
)


@contextmanager
def without_grad_checkpointing(model: nn.Module) -> Iterator[None]:
    """Temporarily disable gradient checkpointing on a model and its submodules."""
    saved: list[tuple[nn.Module, str, bool]] = []
    with ExitStack() as stack:
        hook_fn = getattr(model, "without_grad_checkpointing", None)
        if callable(hook_fn):
            stack.enter_context(hook_fn())
        for mod in model.modules():
            for attr in _CHECKPOINT_ATTRS:
                val = getattr(mod, attr, None)
                if isinstance(val, bool) and val:
                    saved.append((mod, attr, val))
                    setattr(mod, attr, False)
        try:
            yield
        finally:
            for mod, attr, orig in saved:
                setattr(mod, attr, orig)


def check_no_inplace_modules(model: nn.Module) -> None:
    """Raise RuntimeError if any submodule uses inplace=True operations."""
    offenders: list[str] = []
    for name, module in model.named_modules():
        if getattr(module, "inplace", False):
            offenders.append(name or type(module).__name__)
    if offenders:
        joined = ", ".join(offenders)
        raise RuntimeError(
            "Model contains inplace=True modules that break backward hooks and VJPs: "
            f"{joined}. Set inplace=False on all activations/dropouts."
        )


def _unwrap_tensor(output: object, hook_name: str) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple | list) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        f"Hook '{hook_name}' expected Tensor (or sequence starting with Tensor), "
        f"got {type(output).__name__}."
    )


def _coerce_hook_spec(entry: object) -> HookSpec:
    if isinstance(entry, HookSpec):
        return entry
    if isinstance(entry, Mapping):
        raw_hw = entry.get("spatial_hw")
        spatial_hw = (int(raw_hw[0]), int(raw_hw[1])) if raw_hw is not None else None
        return HookSpec(
            name=str(entry["name"]),
            stage_idx=int(entry.get("stage_idx", 1)),
            layout=entry.get("layout", "BCHW"),  # type: ignore[arg-type]
            spatial_hw=spatial_hw,
            prefix_tokens=int(entry.get("prefix_tokens", 1)),
        )
    if isinstance(entry, tuple | list):
        if len(entry) == 3:
            name, stage_idx, layout = entry
            return HookSpec(name=str(name), stage_idx=int(stage_idx), layout=layout)  # type: ignore[arg-type]
        if len(entry) == 4:
            name, stage_idx, layout, prefix_tokens = entry
            return HookSpec(
                name=str(name),
                stage_idx=int(stage_idx),
                layout=layout,  # type: ignore[arg-type]
                prefix_tokens=int(prefix_tokens),
            )
    raise ValueError(
        "model.get_hook_specs() entries must be HookSpec, mapping, or 3/4-tuple "
        "(name, stage_idx, layout[, prefix_tokens])."
    )


class ModelAdapter(ABC):
    """Architecture-agnostic adapter normalizing hooked model layers to `[B, C, H, W]`."""

    def __init__(
        self,
        model: nn.Module,
        hook_specs: Sequence[HookSpec] | None = None,
    ) -> None:
        self.model = model
        if hook_specs is not None:
            specs = list(hook_specs)
        elif hasattr(model, "get_hook_specs"):
            specs = [_coerce_hook_spec(entry) for entry in model.get_hook_specs()]
        else:
            specs = self._discover_hook_specs(model)

        if not specs:
            raise ValueError(
                f"No hookable layers discovered for {type(model).__name__}. "
                "Pass explicit hook_specs."
            )

        self._specs: list[HookSpec] = specs
        self._spec_map: dict[str, HookSpec] = {}
        for spec in self._specs:
            # Fail fast if a requested submodule path does not exist
            model.get_submodule(spec.name)
            self._spec_map[spec.name] = spec

    @abstractmethod
    def _discover_hook_specs(self, model: nn.Module) -> list[HookSpec]:
        """Discover ordered HookSpecs for a model that does not implement get_hook_specs()."""

    @property
    def hook_specs(self) -> list[HookSpec]:
        return list(self._specs)

    @property
    def layer_names(self) -> list[str]:
        return [spec.name for spec in self._specs]

    def select_specs(self, layers: Sequence[str] | None = None) -> list[HookSpec]:
        """Return ordered HookSpecs, optionally filtered to requested layer names."""
        if layers is None:
            return list(self._specs)
        missing = [name for name in layers if name not in self._spec_map]
        if missing:
            raise KeyError(f"Unknown layer(s) {missing}. Available: {self.layer_names}")
        requested = set(layers)
        return [spec for spec in self._specs if spec.name in requested]

    @contextmanager
    def _eval_mode(self) -> Iterator[None]:
        was_training = self.model.training
        self.model.eval()
        try:
            with without_grad_checkpointing(self.model):
                yield
        finally:
            self.model.train(was_training)

    def capture_activations(
        self,
        x: torch.Tensor,
        layers: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, HookedTensor]]:
        """Run a forward pass without gradients and return normalized hooked activations."""
        specs = self.select_specs(layers)
        captured: dict[str, HookedTensor] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def _make_hook(spec: HookSpec) -> Callable[[nn.Module, object, object], None]:
            def _hook(_mod: nn.Module, _inp: object, out: object) -> None:
                raw = _unwrap_tensor(out, spec.name)
                spatial, cls_tok = normalize_activation(raw, spec)
                captured[spec.name] = HookedTensor(
                    name=spec.name,
                    stage_idx=spec.stage_idx,
                    spatial=spatial,
                    cls_token=cls_tok,
                )

            return _hook

        with self._eval_mode(), torch.no_grad():
            try:
                for spec in specs:
                    mod = self.model.get_submodule(spec.name)
                    handles.append(mod.register_forward_hook(_make_hook(spec)))
                output = self.model(x)
            finally:
                for handle in handles:
                    handle.remove()

        ordered = {spec.name: captured[spec.name] for spec in specs if spec.name in captured}
        return output, ordered

    def capture_activations_and_grads(
        self,
        x: torch.Tensor,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
        layers: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, HookedTensor], dict[str, torch.Tensor]]:
        """Run a single forward+backward pass and capture normalized activations and gradients."""
        specs = self.select_specs(layers)
        raw_outputs: dict[str, torch.Tensor] = {}
        raw_grads: dict[str, torch.Tensor] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def _make_hook(spec: HookSpec) -> Callable[[nn.Module, object, object], None]:
            def _hook(_mod: nn.Module, _inp: object, out: object) -> None:
                raw = _unwrap_tensor(out, spec.name)
                raw_outputs[spec.name] = raw
                if raw.requires_grad:
                    # Capture gradient directly on the graph tensor before layout permutation
                    handles.append(
                        raw.register_hook(lambda grad, n=spec.name: raw_grads.__setitem__(n, grad))
                    )

            return _hook

        with self._eval_mode(), torch.enable_grad():
            # Ensure input requires grad so hooks fire even if all model weights are frozen
            x_in = x.detach().requires_grad_(True)
            try:
                for spec in specs:
                    mod = self.model.get_submodule(spec.name)
                    handles.append(mod.register_forward_hook(_make_hook(spec)))
                output = self.model(x_in)
                score = score_fn(output)
                if score.ndim != 0:
                    score = score.sum()
                self.model.zero_grad(set_to_none=True)
                score.backward()
            finally:
                for handle in handles:
                    handle.remove()

        activations: dict[str, HookedTensor] = {}
        gradients: dict[str, torch.Tensor] = {}
        for spec in specs:
            if spec.name not in raw_outputs:
                raise RuntimeError(f"Hook '{spec.name}' did not fire during forward pass.")
            if spec.name not in raw_grads:
                raise RuntimeError(
                    f"Hook '{spec.name}' received no gradient during backward pass."
                )
            spatial_act, cls_tok = normalize_activation(raw_outputs[spec.name].detach(), spec)
            spatial_grad, _ = normalize_activation(raw_grads[spec.name].detach(), spec)
            activations[spec.name] = HookedTensor(
                name=spec.name,
                stage_idx=spec.stage_idx,
                spatial=spatial_act,
                cls_token=cls_tok,
            )
            gradients[spec.name] = spatial_grad

        return output.detach(), activations, gradients

    def capture_with_deltas(
        self,
        x: torch.Tensor,
        layers: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, HookedTensor]]:
        """Run forward pass injecting differentiable zero-initialized channel deltas per layer."""
        specs = self.select_specs(layers)
        deltas: dict[str, torch.Tensor] = {}
        activations: dict[str, HookedTensor] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def _make_hook(spec: HookSpec) -> Callable[[nn.Module, object, object], object]:
            def _hook(_mod: nn.Module, _inp: object, out: object) -> object:
                raw = _unwrap_tensor(out, spec.name)
                spatial, cls_tok = normalize_activation(raw, spec)
                b, c = spatial.shape[0], spatial.shape[1]
                delta = torch.zeros(
                    (b, c),
                    device=spatial.device,
                    dtype=spatial.dtype,
                    requires_grad=True,
                )
                deltas[spec.name] = delta
                activations[spec.name] = HookedTensor(
                    name=spec.name,
                    stage_idx=spec.stage_idx,
                    spatial=spatial.detach(),
                    cls_token=cls_tok.detach() if cls_tok is not None else None,
                )
                perturbed = inject_channel_delta(raw, delta, spec)
                if isinstance(out, tuple):
                    return (perturbed, *out[1:])
                if isinstance(out, list):
                    return [perturbed, *out[1:]]
                return perturbed

            return _hook

        with self._eval_mode(), torch.enable_grad():
            try:
                for spec in specs:
                    mod = self.model.get_submodule(spec.name)
                    handles.append(mod.register_forward_hook(_make_hook(spec)))
                output = self.model(x)
            finally:
                for handle in handles:
                    handle.remove()

        ordered_deltas = {spec.name: deltas[spec.name] for spec in specs}
        ordered_acts = {spec.name: activations[spec.name] for spec in specs}
        return output, ordered_deltas, ordered_acts

    def validate(self, input_size: tuple[int, int, int] = (3, 224, 224)) -> list[HookedTensor]:
        """Verify inplace=False safety, hook firing, layout normalization, and gradient flow."""
        check_no_inplace_modules(self.model)
        params = list(self.model.parameters())
        device = params[0].device if params else torch.device("cpu")
        dtype = params[0].dtype if params else torch.float32
        dummy = torch.randn((1, *input_size), device=device, dtype=dtype)
        _, acts, _ = self.capture_activations_and_grads(dummy, lambda out: out.sum())
        return list(acts.values())
