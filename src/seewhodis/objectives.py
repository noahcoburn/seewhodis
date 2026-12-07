"""Target scalar and contrastive direction objectives for classification and re-ID."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import torch
import torch.nn.functional as F


class SaliencyObjective(ABC):
    """Differentiable scalar objective over model outputs plus optional linear direction."""

    @abstractmethod
    def __call__(self, output: torch.Tensor) -> torch.Tensor:
        """Return per-sample scalar objective tensor of shape `[B]`."""

    def direction_vector(self, output: torch.Tensor | None = None) -> torch.Tensor | None:
        """Return target direction `[D]` or `[B, D]` for linear J-Lens readout."""
        return None


class LogitObjective(SaliencyObjective):
    """Classifier objective for a target class logit minus optional confuser class logit."""

    def __init__(
        self,
        target_class: int,
        confuser_class: int | None = None,
        alpha: float = 0.0,
    ) -> None:
        self.target_class = int(target_class)
        self.confuser_class = int(confuser_class) if confuser_class is not None else None
        self.alpha = float(alpha)

    def __call__(self, output: torch.Tensor) -> torch.Tensor:
        score = output[:, self.target_class]
        if self.confuser_class is not None and self.alpha != 0.0:
            score = score - self.alpha * output[:, self.confuser_class]
        return score

    def direction_vector(self, output: torch.Tensor | None = None) -> torch.Tensor | None:
        if output is None:
            return None
        num_classes = output.shape[-1]
        vec = torch.zeros(num_classes, device=output.device, dtype=output.dtype)
        vec[self.target_class] = 1.0
        if self.confuser_class is not None and self.alpha != 0.0:
            vec[self.confuser_class] -= self.alpha
        return vec


class CosineTargetObjective(SaliencyObjective):
    """Cosine similarity between model embedding and a target gallery vector."""

    def __init__(self, target_vec: torch.Tensor) -> None:
        self.target_vec = F.normalize(target_vec.detach().float().view(-1), p=2, dim=0)

    def __call__(self, output: torch.Tensor) -> torch.Tensor:
        z = F.normalize(output, p=2, dim=-1)
        t = self.target_vec.to(device=z.device, dtype=z.dtype)
        return (z * t).sum(dim=-1)

    def direction_vector(self, output: torch.Tensor | None = None) -> torch.Tensor:
        return self.target_vec


class FinerDiffObjective(SaliencyObjective):
    """Contrastive Finer-CAM objective separating target from a look-alike confuser."""

    def __init__(
        self,
        target_vec: torch.Tensor,
        confuser_vec: torch.Tensor,
        alpha: float = 0.5,
    ) -> None:
        self.target_vec = F.normalize(target_vec.detach().float().view(-1), p=2, dim=0)
        self.confuser_vec = F.normalize(confuser_vec.detach().float().view(-1), p=2, dim=0)
        self.alpha = float(alpha)

    def __call__(self, output: torch.Tensor) -> torch.Tensor:
        z = F.normalize(output, p=2, dim=-1)
        t = self.target_vec.to(device=z.device, dtype=z.dtype)
        c = self.confuser_vec.to(device=z.device, dtype=z.dtype)
        return (z * t).sum(dim=-1) - self.alpha * (z * c).sum(dim=-1)

    def direction_vector(self, output: torch.Tensor | None = None) -> torch.Tensor:
        return self.target_vec - self.alpha * self.confuser_vec


class SelfNormObjective(SaliencyObjective):
    """Reference-free objective for unlabeled queries or unseen 'New Animal' exploration."""

    def __init__(self, mode: Literal["l2", "stopgrad_cosine"] = "stopgrad_cosine") -> None:
        self.mode = mode

    def __call__(self, output: torch.Tensor) -> torch.Tensor:
        if self.mode == "l2":
            return output.norm(p=2, dim=-1)
        z = F.normalize(output, p=2, dim=-1)
        return (z * z.detach()).sum(dim=-1)

    def direction_vector(self, output: torch.Tensor | None = None) -> torch.Tensor | None:
        if output is None:
            return None
        return F.normalize(output.detach(), p=2, dim=-1)


def build_target_direction(
    target_vec: torch.Tensor,
    confuser_vec: torch.Tensor | None = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Build unit-normalized target minus weighted confuser direction vector."""
    direction = F.normalize(target_vec.detach().float().view(-1), p=2, dim=0)
    if confuser_vec is not None and alpha != 0.0:
        conf = F.normalize(confuser_vec.detach().float().view(-1), p=2, dim=0)
        direction = direction - float(alpha) * conf
    return direction


def resolve_objective(
    objective: SaliencyObjective | None = None,
    target_vec: torch.Tensor | None = None,
    confuser_vec: torch.Tensor | None = None,
    alpha: float = 0.5,
    target_class: int | None = None,
    confuser_class: int | None = None,
) -> SaliencyObjective:
    """Resolve explicit objective or construct one from target/confuser arguments."""
    if objective is not None:
        return objective
    if target_class is not None:
        return LogitObjective(
            target_class=target_class,
            confuser_class=confuser_class,
            alpha=alpha if confuser_class is not None else 0.0,
        )
    if target_vec is not None and confuser_vec is not None and alpha != 0.0:
        return FinerDiffObjective(target_vec=target_vec, confuser_vec=confuser_vec, alpha=alpha)
    if target_vec is not None:
        return CosineTargetObjective(target_vec=target_vec)
    if confuser_vec is not None:
        return CosineTargetObjective(target_vec=confuser_vec)
    return SelfNormObjective()
