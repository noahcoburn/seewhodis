"""CNN model adapter supporting explicit HookSpecs or standard stage discovery."""

from __future__ import annotations

import torch.nn as nn

from seewhodis.adapters.base import HookSpec, ModelAdapter


class CNNAdapter(ModelAdapter):
    """Adapter for convolutional vision backbones outputting BCHW feature maps."""

    def _discover_hook_specs(self, model: nn.Module) -> list[HookSpec]:
        named = dict(model.named_modules())

        # Prefer standard 4-stage names (ResNet / custom stage1..4)
        for prefix in ("stage", "layer"):
            found = [
                HookSpec(name=f"{prefix}{idx}", stage_idx=idx, layout="BCHW")
                for idx in range(1, 10)
                if f"{prefix}{idx}" in named
            ]
            if found:
                return found

        if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
            return [
                HookSpec(name=f"features.{idx}", stage_idx=idx + 1, layout="BCHW")
                for idx, child in enumerate(model.features)
                if not isinstance(child, nn.Identity)
            ]

        convs = [
            name
            for name, mod in model.named_modules()
            if name and isinstance(mod, nn.Conv2d)
        ]
        return [
            HookSpec(name=name, stage_idx=idx + 1, layout="BCHW")
            for idx, name in enumerate(convs)
        ]
