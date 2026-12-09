"""Vision Transformer adapter with explicit [CLS] token separation."""

from __future__ import annotations

import torch.nn as nn

from seewhodis.adapters.base import HookSpec, LayoutType, ModelAdapter


def _resolve_vit_layout_and_prefix(model: nn.Module) -> tuple[LayoutType, int]:
    raw_prefix = getattr(model, "num_prefix_tokens", 1)
    prefix_tokens = 1 if raw_prefix is None else int(raw_prefix)
    if prefix_tokens < 0:
        raise ValueError(f"Expected non-negative num_prefix_tokens, got {prefix_tokens}.")
    if prefix_tokens == 0:
        return "BN_HW", 0
    return "BN_CLS_HW", prefix_tokens


class ViTAdapter(ModelAdapter):
    """Adapter for isotropic Vision Transformers outputting `[B, prefix + HW, D]` tokens."""

    def _discover_hook_specs(self, model: nn.Module) -> list[HookSpec]:
        layout, prefix_tokens = _resolve_vit_layout_and_prefix(model)

        blocks = getattr(model, "blocks", None)
        if isinstance(blocks, nn.ModuleList | nn.Sequential):
            return [
                HookSpec(
                    name=f"blocks.{i}",
                    stage_idx=i + 1,
                    layout=layout,
                    prefix_tokens=prefix_tokens,
                )
                for i in range(len(blocks))
            ]

        encoder = getattr(model, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if isinstance(layers, nn.ModuleList | nn.Sequential):
            return [
                HookSpec(
                    name=f"encoder.layers.{i}",
                    stage_idx=i + 1,
                    layout=layout,
                    prefix_tokens=prefix_tokens,
                )
                for i in range(len(layers))
            ]

        return []
