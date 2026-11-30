"""Swin Transformer model adapter for per-block and PatchMerging hooks."""

from __future__ import annotations

import torch.nn as nn

from seewhodis.adapters.base import HookSpec, ModelAdapter


class SwinAdapter(ModelAdapter):
    """Adapter for hierarchical Swin Transformers outputting BHWC feature maps."""

    def _discover_hook_specs(self, model: nn.Module) -> list[HookSpec]:
        specs: list[HookSpec] = []

        # Support custom stages[s].blocks[b] and timm layers[s].blocks[b] conventions
        for container_name in ("stages", "layers"):
            container = getattr(model, container_name, None)
            if isinstance(container, nn.ModuleList):
                for s_idx, stage in enumerate(container):
                    blocks = getattr(stage, "blocks", [])
                    for b_idx in range(len(blocks)):
                        specs.append(
                            HookSpec(
                                name=f"{container_name}.{s_idx}.blocks.{b_idx}",
                                stage_idx=s_idx + 1,
                                layout="BHWC",
                            )
                        )
                    downsample = getattr(stage, "downsample", None)
                    if downsample is not None and not isinstance(downsample, nn.Identity):
                        specs.append(
                            HookSpec(
                                name=f"{container_name}.{s_idx}.downsample",
                                stage_idx=s_idx + 1,
                                layout="BHWC",
                            )
                        )
                if specs:
                    return specs

        # Fallback: torchvision Swin features container
        if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
            stage_idx = 1
            for idx, child in enumerate(model.features):
                cls_name = type(child).__name__.lower()
                if "merging" in cls_name:
                    specs.append(
                        HookSpec(name=f"features.{idx}", stage_idx=stage_idx, layout="BHWC")
                    )
                    stage_idx += 1
                elif isinstance(child, nn.Sequential):
                    for b_idx in range(len(child)):
                        specs.append(
                            HookSpec(
                                name=f"features.{idx}.{b_idx}",
                                stage_idx=stage_idx,
                                layout="BHWC",
                            )
                        )
            if specs:
                return specs

        return []
