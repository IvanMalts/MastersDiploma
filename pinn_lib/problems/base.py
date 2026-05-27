from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import torch
import torch.nn as nn


class PINNProblem(ABC):
    @abstractmethod
    def compute_losses(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def prediction_inputs(self, coords: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        return ()

    def parameter_snapshot(self) -> Dict[str, float]:
        return {}


class OperatorProblem(ABC):
    @abstractmethod
    def train_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader:
        raise NotImplementedError

    @abstractmethod
    def validation_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader | None:
        raise NotImplementedError

    @abstractmethod
    def loss_dict(self, model: nn.Module, batch: tuple[torch.Tensor, ...]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError
