"""Mode 2: Vision Jacobian Lens (J-bar_l) estimation, zero-continuation readout, and attribution."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

from seewhodis.adapters.base import ModelAdapter
from seewhodis.layercam import AttributionResult
from seewhodis.metrics import background_leakage, effective_rank, singular_spectrum
from seewhodis.objectives import SaliencyObjective, resolve_objective
from seewhodis.projection import NormalizeMode, normalize_heatmaps, upsample_map

CenterMode = Literal["calib_mean", "spatial_mean", "none"]
ActivationMode = Literal["relu", "abs", "signed", "auto"]
ProgressCallback = Callable[[int, int | None, str], None]


@dataclass
class JLensState:
    """Serializable state storing corpus-averaged Jacobians and corpus means."""

    jacobians: dict[str, torch.Tensor]
    mean_activations: dict[str, torch.Tensor]
    mean_output: torch.Tensor
    num_samples: int
    layer_order: list[str]


def _prepare_mask_batch(
    mask: torch.Tensor | None,
    batch_size: int,
    target_hw: tuple[int, int],
    device: torch.device,
) -> torch.Tensor | None:
    if mask is None:
        return None
    m = mask.detach().float().to(device)
    if m.ndim == 2:
        m = m.unsqueeze(0).expand(batch_size, -1, -1)
    elif m.ndim == 4 and m.shape[1] == 1:
        m = m.squeeze(1)
    if m.ndim != 3 or m.shape[0] != batch_size:
        raise ValueError(
            f"foreground_mask must have shape [H, W], [B, H, W], or [B, 1, H, W], "
            f"got {tuple(mask.shape)}."
        )
    if m.shape[-2:] != target_hw:
        m = F.interpolate(m.unsqueeze(1), size=target_hw, mode="nearest").squeeze(1)
    return (m > 0.5).float()


def _prepare_ref_batch(
    ref: torch.Tensor,
    batch_size: int,
    target_hw: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    r = ref.detach().float().to(device)
    if r.ndim == 2:
        r = r.unsqueeze(0).expand(batch_size, -1, -1)
    if r.shape[-2:] != target_hw:
        r = upsample_map(r, target_hw=target_hw, mode="bilinear")
    return r


def _normalize_signed_maps(
    maps: dict[str, torch.Tensor],
    mode: NormalizeMode,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    if not maps:
        return {}
    if mode == "per_layer":
        out: dict[str, torch.Tensor] = {}
        for name, m in maps.items():
            max_abs = m.abs().flatten(1).max(dim=1).values.view(-1, 1, 1).clamp(min=eps)
            out[name] = (m / max_abs).clamp(-1.0, 1.0)
        return out
    stacked = torch.stack([m.abs().flatten(1).max(dim=1).values for m in maps.values()], dim=0)
    global_max = stacked.max(dim=0).values.view(-1, 1, 1).clamp(min=eps)
    return {name: (m / global_max).clamp(-1.0, 1.0) for name, m in maps.items()}


def _extract_batch_tensor(batch: object) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, tuple | list) and len(batch) > 0 and isinstance(batch[0], torch.Tensor):
        return batch[0]
    raise TypeError(
        f"Calibration batch must be Tensor or (Tensor, ...), got {type(batch).__name__}."
    )


class VisionJLensAnalyzer:
    """Fits corpus-averaged linear Jacobians J_bar_l and projects spatial/embedding J-space."""

    def __init__(
        self,
        adapter: ModelAdapter,
        normalize_mode: NormalizeMode = "per_layer",
        smooth_sigma: float = 0.0,
    ) -> None:
        self.adapter = adapter
        self.normalize_mode = normalize_mode
        self.smooth_sigma = float(smooth_sigma)
        self.state: JLensState | None = None

    def _require_state(self) -> JLensState:
        if self.state is None:
            raise RuntimeError("VisionJLensAnalyzer is not fitted. Call fit() or load() first.")
        return self.state

    def _model_device(self) -> torch.device:
        params = list(self.adapter.model.parameters())
        return params[0].device if params else torch.device("cpu")

    def fit(
        self,
        calib_loader: Iterable[object],
        chunk_size: int = 32,
        sketch_probes: int | None = None,
        cache_path: str | Path | None = None,
        overwrite_cache: bool = False,
        max_samples: int | None = None,
        layers: Sequence[str] | None = None,
        show_progress: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> VisionJLensAnalyzer:
        """Fit corpus-averaged Jacobians J_bar_l over calibration batches."""
        if cache_path is not None and Path(cache_path).exists() and not overwrite_cache:
            return self.load(cache_path)

        specs = self.adapter.select_specs(layers)
        layer_order = [spec.name for spec in specs]
        device = self._model_device()
        total_batches = len(calib_loader) if isinstance(calib_loader, Sized) else None

        pbar = None
        if show_progress and progress_callback is None:
            try:
                from tqdm.auto import tqdm  # type: ignore[import-untyped]

                pbar = tqdm(total=total_batches, desc="Fitting J-Lens", unit="batch")
            except ImportError:
                pbar = None

        j_sums: dict[str, torch.Tensor] = {}
        act_sums: dict[str, torch.Tensor] = {}
        out_sum: torch.Tensor | None = None
        total_samples = 0

        try:
            for batch_idx, batch in enumerate(calib_loader, start=1):
                x = _extract_batch_tensor(batch).to(device)
                if max_samples is not None:
                    remaining = max_samples - total_samples
                    if remaining <= 0:
                        break
                    x = x[:remaining]

                batch_size = x.shape[0]
                if batch_size == 0:
                    continue

                output, deltas, acts = self.adapter.capture_with_deltas(x, layers=layer_order)
                d_out = output.shape[-1]
                delta_list = [deltas[name] for name in layer_order]

                with torch.no_grad():
                    batch_out_sum = output.detach().float().sum(dim=0).cpu()
                    out_sum = batch_out_sum if out_sum is None else (out_sum + batch_out_sum)
                    for name in layer_order:
                        pooled = acts[name].spatial.mean(dim=(2, 3)).float().sum(dim=0).cpu()
                        act_sums[name] = (
                            pooled if name not in act_sums else (act_sums[name] + pooled)
                        )
                        if name not in j_sums:
                            c_l = deltas[name].shape[1]
                            j_sums[name] = torch.zeros((d_out, c_l), dtype=torch.float32)

                if sketch_probes is not None:
                    self._accumulate_sketched_jacobians(
                        output=output,
                        delta_list=delta_list,
                        layer_order=layer_order,
                        j_sums=j_sums,
                        num_probes=sketch_probes,
                    )
                else:
                    self._accumulate_exact_jacobians(
                        output=output,
                        delta_list=delta_list,
                        layer_order=layer_order,
                        j_sums=j_sums,
                        chunk_size=chunk_size,
                    )

                total_samples += batch_size
                if progress_callback is not None:
                    progress_callback(batch_idx, total_batches, f"samples={total_samples}")
                elif pbar is not None:
                    pbar.update(1)
                elif show_progress:
                    denom = f"/{total_batches}" if total_batches is not None else ""
                    print(
                        f"Fitting J-Lens: batch {batch_idx}{denom} (samples={total_samples})",
                        file=sys.stderr,
                    )
        finally:
            if pbar is not None:
                pbar.close()

        if total_samples == 0 or out_sum is None:
            raise ValueError("Calibration loader yielded zero samples.")

        self.state = JLensState(
            jacobians={name: j_sums[name] / total_samples for name in layer_order},
            mean_activations={name: act_sums[name] / total_samples for name in layer_order},
            mean_output=out_sum / total_samples,
            num_samples=total_samples,
            layer_order=layer_order,
        )
        if cache_path is not None:
            self.save(cache_path)
        return self

    def _accumulate_exact_jacobians(
        self,
        output: torch.Tensor,
        delta_list: list[torch.Tensor],
        layer_order: list[str],
        j_sums: dict[str, torch.Tensor],
        chunk_size: int,
    ) -> None:
        batch_size, d_out = output.shape
        use_batched = True
        for start in range(0, d_out, chunk_size):
            end = min(d_out, start + chunk_size)
            width = end - start
            retain = end < d_out

            if use_batched and width > 1:
                grad_out = torch.zeros(
                    (width, batch_size, d_out),
                    device=output.device,
                    dtype=output.dtype,
                )
                idx = torch.arange(width, device=output.device)
                grad_out[idx, :, start + idx] = 1.0
                try:
                    grads = torch.autograd.grad(
                        output,
                        delta_list,
                        grad_outputs=grad_out,
                        is_grads_batched=True,
                        retain_graph=retain,
                        allow_unused=True,
                    )
                    for name, grad in zip(layer_order, grads, strict=True):
                        if grad is not None:
                            j_sums[name][start:end] += grad.detach().float().sum(dim=1).cpu()
                    continue
                except RuntimeError:
                    # Fallback cleanly if a backend op inside the model rejects vmap batching
                    use_batched = False

            for row_idx in range(start, end):
                retain_row = row_idx < d_out - 1
                grads = torch.autograd.grad(
                    output[:, row_idx].sum(),
                    delta_list,
                    retain_graph=retain_row,
                    allow_unused=True,
                )
                for name, grad in zip(layer_order, grads, strict=True):
                    if grad is not None:
                        j_sums[name][row_idx] += grad.detach().float().sum(dim=0).cpu()

    def _accumulate_sketched_jacobians(
        self,
        output: torch.Tensor,
        delta_list: list[torch.Tensor],
        layer_order: list[str],
        j_sums: dict[str, torch.Tensor],
        num_probes: int,
    ) -> None:
        batch_size, d_out = output.shape
        for probe_idx in range(num_probes):
            retain = probe_idx < num_probes - 1
            r = (
                torch.randint(
                    0, 2, (batch_size, d_out), device=output.device, dtype=torch.int64
                ).to(output.dtype)
                * 2.0
                - 1.0
            )
            scalar = (output * r).sum()
            grads = torch.autograd.grad(
                scalar,
                delta_list,
                retain_graph=retain,
                allow_unused=True,
            )
            r_cpu = r.detach().float().cpu()
            for name, grad in zip(layer_order, grads, strict=True):
                if grad is not None:
                    g_cpu = grad.detach().float().cpu()
                    j_sums[name] += (r_cpu.T @ g_cpu) / float(num_probes)

    def save(self, path: str | Path) -> Path:
        """Persist fitted J-Lens state to disk."""
        state = self._require_state()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "jacobians": state.jacobians,
            "mean_activations": state.mean_activations,
            "mean_output": state.mean_output,
            "num_samples": state.num_samples,
            "layer_order": state.layer_order,
        }
        torch.save(payload, out_path)
        return out_path

    def load(self, path: str | Path) -> VisionJLensAnalyzer:
        """Load fitted J-Lens state from disk."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        self.state = JLensState(
            jacobians=dict(payload["jacobians"]),
            mean_activations=dict(payload["mean_activations"]),
            mean_output=payload["mean_output"],
            num_samples=int(payload["num_samples"]),
            layer_order=list(payload["layer_order"]),
        )
        return self

    @classmethod
    def from_file(
        cls,
        adapter: ModelAdapter,
        path: str | Path,
        normalize_mode: NormalizeMode = "per_layer",
        smooth_sigma: float = 0.0,
    ) -> VisionJLensAnalyzer:
        """Construct a VisionJLensAnalyzer directly from a saved lens file."""
        analyzer = cls(adapter, normalize_mode=normalize_mode, smooth_sigma=smooth_sigma)
        return analyzer.load(path)

    def _resolve_target_layers(
        self,
        state: JLensState,
        layers: Sequence[str] | None,
    ) -> list[str]:
        if layers is None:
            return list(state.layer_order)
        target_layers = list(layers)
        missing = [name for name in target_layers if name not in state.jacobians]
        if missing:
            raise KeyError(
                f"Layer(s) {missing} were not fitted in this JLensState. "
                f"Fitted layers: {state.layer_order}"
            )
        return target_layers

    def project_embeddings(
        self,
        x: torch.Tensor,
        center: bool = True,
        l2_normalize: bool = True,
        layers: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Zero-continuation early readout from every layer straight to final space."""
        state = self._require_state()
        target_layers = self._resolve_target_layers(state, layers)
        _, acts = self.adapter.capture_activations(x, layers=target_layers)

        projections: dict[str, torch.Tensor] = {}
        for name in target_layers:
            a_bar = acts[name].spatial.mean(dim=(2, 3)).float()
            j_bar = state.jacobians[name].to(device=a_bar.device, dtype=a_bar.dtype)
            if center:
                mu_l = state.mean_activations[name].to(device=a_bar.device, dtype=a_bar.dtype)
                mu_out = state.mean_output.to(device=a_bar.device, dtype=a_bar.dtype)
                projected = mu_out.unsqueeze(0) + (a_bar - mu_l.unsqueeze(0)) @ j_bar.T
            else:
                projected = a_bar @ j_bar.T
            if l2_normalize:
                projected = F.normalize(projected, p=2, dim=-1)
            projections[name] = projected
        return projections

    def attribute(
        self,
        x: torch.Tensor,
        objective: SaliencyObjective | None = None,
        target_vec: torch.Tensor | None = None,
        confuser_vec: torch.Tensor | None = None,
        alpha: float = 0.5,
        target_class: int | None = None,
        confuser_class: int | None = None,
        layers: Sequence[str] | None = None,
        center: CenterMode = "calib_mean",
        activation_mode: ActivationMode = "relu",
        normalize_mode: NormalizeMode | None = None,
        reference_maps: Mapping[str, torch.Tensor] | None = None,
        foreground_mask: torch.Tensor | None = None,
        mask_background: bool = False,
        return_signed: bool = False,
    ) -> AttributionResult:
        """Compute spatial J-Lens heatmaps via input-invariant linear weights w_l = J_bar_l^T v."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor [B, C, H, W], got {tuple(x.shape)}.")
        if center not in ("calib_mean", "spatial_mean", "none"):
            raise ValueError(f"Unsupported center mode {center!r}.")
        if activation_mode not in ("relu", "abs", "signed", "auto"):
            raise ValueError(f"Unsupported activation_mode {activation_mode!r}.")
        active_norm = normalize_mode if normalize_mode is not None else self.normalize_mode

        state = self._require_state()
        target_layers = self._resolve_target_layers(state, layers)
        target_hw = (x.shape[2], x.shape[3])

        output, acts = self.adapter.capture_activations(x, layers=target_layers)
        obj = resolve_objective(
            objective=objective,
            target_vec=target_vec,
            confuser_vec=confuser_vec,
            alpha=alpha,
            target_class=target_class,
            confuser_class=confuser_class,
        )
        direction = obj.direction_vector(output)
        if direction is None:
            direction = F.normalize(output.detach(), p=2, dim=-1)

        fg_mask_batch = _prepare_mask_batch(foreground_mask, x.shape[0], target_hw, x.device)
        raw_maps: dict[str, torch.Tensor] = {}
        raw_signed_maps: dict[str, torch.Tensor] = {}
        raw_shapes: dict[str, tuple[int, int]] = {}
        layer_stats: dict[str, dict[str, float]] = {}

        for name in target_layers:
            act = acts[name].spatial.float()
            raw_shapes[name] = (act.shape[2], act.shape[3])
            if center == "calib_mean":
                mu_l = state.mean_activations[name].to(device=act.device, dtype=act.dtype)
                act = act - mu_l.view(1, -1, 1, 1)
            elif center == "spatial_mean":
                act = act - act.mean(dim=(2, 3), keepdim=True)

            j_bar = state.jacobians[name].to(device=act.device, dtype=act.dtype)
            v = direction.to(device=act.device, dtype=act.dtype)
            if v.ndim == 1:
                w_l = (j_bar.T @ v).view(1, -1, 1, 1)
            else:
                w_l = (v @ j_bar).unsqueeze(-1).unsqueeze(-1)

            proj = (act * w_l).sum(dim=1)
            pos = F.relu(proj)
            neg = F.relu(-proj)
            pos_energy = pos.sum(dim=(1, 2))
            neg_energy = neg.sum(dim=(1, 2))
            neg_frac = neg_energy / (pos_energy + neg_energy + 1e-8)
            pos_peak = pos.flatten(1).max(dim=1).values
            neg_peak = neg.flatten(1).max(dim=1).values

            signed_up: torch.Tensor | None = None
            ref_tensor = reference_maps.get(name) if reference_maps is not None else None
            if return_signed or ref_tensor is not None:
                signed_up = upsample_map(
                    proj,
                    target_hw=target_hw,
                    mode="bilinear",
                    smooth_sigma=self.smooth_sigma,
                )
            if return_signed and signed_up is not None:
                raw_signed_maps[name] = signed_up

            inverted_flags = (neg_frac > 0.5) & (neg_peak > pos_peak)
            if ref_tensor is not None and signed_up is not None:
                ref_b = _prepare_ref_batch(ref_tensor, x.shape[0], target_hw, proj.device)
                dot = (ref_b.flatten(1) * signed_up.flatten(1)).sum(dim=1)
                inverted_flags = dot < 0.0

            if activation_mode == "relu":
                heatmap = pos
            elif activation_mode == "abs":
                heatmap = proj.abs()
            elif activation_mode == "signed":
                heatmap = proj
            elif ref_tensor is not None:
                flip_view = inverted_flags.view(-1, 1, 1)
                heatmap = F.relu(torch.where(flip_view, -proj, proj))
            else:
                use_abs = inverted_flags.view(-1, 1, 1)
                heatmap = torch.where(use_abs, proj.abs(), pos)

            up_map = upsample_map(
                heatmap,
                target_hw=target_hw,
                mode="bilinear",
                smooth_sigma=self.smooth_sigma,
            )

            stats: dict[str, float] = {
                "pos_energy": float(pos_energy.mean().item()),
                "neg_energy": float(neg_energy.mean().item()),
                "neg_energy_frac": float(neg_frac.mean().item()),
                "pos_peak": float(pos_peak.mean().item()),
                "neg_peak": float(neg_peak.mean().item()),
                "sign_inverted_frac": float(inverted_flags.float().mean().item()),
            }
            if fg_mask_batch is not None:
                leak = sum(
                    background_leakage(up_map[b], fg_mask_batch[b]) for b in range(x.shape[0])
                ) / float(x.shape[0])
                stats["bg_leakage"] = float(leak)
                if mask_background and activation_mode != "signed":
                    up_map = up_map * fg_mask_batch.to(device=up_map.device, dtype=up_map.dtype)

            raw_maps[name] = up_map
            layer_stats[name] = stats

        if activation_mode == "signed":
            normed = _normalize_signed_maps(raw_maps, mode=active_norm)
        else:
            normed = normalize_heatmaps(raw_maps, mode=active_norm)

        signed_out = (
            _normalize_signed_maps(raw_signed_maps, mode=active_norm) if return_signed else {}
        )
        return AttributionResult(
            maps=normed,
            raw_shapes=raw_shapes,
            output=output.detach(),
            layer_stats=layer_stats,
            signed_maps=signed_out,
        )

    def singular_spectra(self) -> dict[str, torch.Tensor]:
        """Return singular values of J_bar_l for each layer."""
        state = self._require_state()
        return {name: singular_spectrum(state.jacobians[name]) for name in state.layer_order}

    def effective_ranks(self) -> dict[str, float]:
        """Return Roy & Vetterli effective rank of J_bar_l for each layer."""
        state = self._require_state()
        return {name: effective_rank(state.jacobians[name]) for name in state.layer_order}
