from __future__ import annotations

import torch
import torch.nn as nn

from .problems.base import PINNProblem
from .problems.operator_learning import DeepONetRichardsProblem


class PINNPredictor:
    def __init__(
        self,
        model: nn.Module,
        problem: PINNProblem,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.problem = problem
        self.device = torch.device(device or \
                ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, coords: torch.Tensor) -> torch.Tensor:
        inputs = self.problem.prediction_inputs(coords)
        with torch.no_grad():
            return self.model(inputs).detach().cpu()

    def load_checkpoint(self, path: str) -> "PINNPredictor":
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        return self


class DeepONetPredictor:
    def __init__(
        self,
        model: nn.Module,
        problem: DeepONetRichardsProblem,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.problem = problem
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()

    def predict_profile(self, feature_vector: torch.Tensor, coords: float | torch.Tensor | None, time_value: float | torch.Tensor) -> torch.Tensor:
        if coords is not None:
            coords = coords.to(self.device)
        branch_inputs, coords = self.problem.prediction_inputs(feature_vector.to(self.device), time_value, coords)
        branch_inputs = branch_inputs.expand(coords.shape[0], -1)
        with torch.no_grad():
            return self.model(branch_inputs, coords).reshape(-1).detach().cpu()

    def load_checkpoint(self, path: str) -> "DeepONetPredictor":
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model_2d
        return self