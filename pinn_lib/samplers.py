from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingBox:
    lower: torch.Tensor
    upper: torch.Tensor

    def __post_init__(self) -> None:
        if self.lower.shape != self.upper.shape:
            raise ValueError("Размерности верхних \
                и нижних границ должны совпадать")

    @property
    def dim(self) -> int:
        return int(self.lower.numel())


class UniformSampler:
    def __init__(self, box: SamplingBox, device: torch.device | str | None = None) -> None:
        self.box = box
        self.device = torch.device(device) if device is not None else None

    def sample(self, n_points: int, requires_grad: bool = False) -> torch.Tensor:
        if n_points <= 0:
            raise ValueError("n_points должна быть больше 0")
        lower = self.box.lower
        upper = self.box.upper
        if self.device is not None:
            lower = lower.to(self.device)
            upper = upper.to(self.device)
        points = lower + (upper - lower) * torch.rand(n_points, self.box.dim, device=lower.device)
        return points.requires_grad_(requires_grad)
