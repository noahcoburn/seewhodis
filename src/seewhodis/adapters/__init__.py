"""Model adapters and standalone bundle loading utilities."""

from seewhodis.adapters.base import (
    HookedTensor,
    HookSpec,
    ModelAdapter,
    check_no_inplace_modules,
    without_grad_checkpointing,
)
from seewhodis.adapters.bundle import (
    LetterboxResize,
    ModelBundle,
    ProbeSample,
    build_adapter,
    build_image_folder_loader,
    build_preprocess,
    load_weights,
    register_model_builder,
)
from seewhodis.adapters.cnn import CNNAdapter
from seewhodis.adapters.swin import SwinAdapter
from seewhodis.adapters.vit import ViTAdapter

__all__ = [
    "CNNAdapter",
    "HookSpec",
    "HookedTensor",
    "LetterboxResize",
    "ModelAdapter",
    "ModelBundle",
    "ProbeSample",
    "SwinAdapter",
    "ViTAdapter",
    "build_adapter",
    "build_image_folder_loader",
    "build_preprocess",
    "check_no_inplace_modules",
    "load_weights",
    "register_model_builder",
    "without_grad_checkpointing",
]
