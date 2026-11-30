"""Vision Transformer adapter with explicit [CLS] token separation."""

from __future__ import annotations

import torch.nn as nn

from seewhodis.adapters.base import HookSpec, ModelAdapter


class ViTAdapter(ModelAdapter):
    """Adapter for isotropic Vision Transformers outputting `[B, 1 + HW, D]` tokens."""

    def _discover_hook_specs(self, model: nn.Module) -> list[HookSpec]:
        blocks = getattr(model, "blocks", None)
        if isinstance(blocks, nn.ModuleList | nn.Sequential):
            return [
                HookSpec(name=f"blocks.{i}", stage_idx=i + 1, layout="BN_CLS_HW")
                for i in range(len(blocks))
            ]

        encoder = getattr(model, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if isinstance(layers, nn.ModuleList | nn.Sequential):
            return [
                HookSpec(name=f"encoder.layers.{i}", stage_idx=i + 1, layout="BN_CLS_HW")
                for i in range(len(layers))
            ]

        return []
