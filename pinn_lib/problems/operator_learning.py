from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .base import OperatorProblem
from .richards import (
    SOIL_LIBRARY,
    SoilParameters,
)


@dataclass(frozen=True)
class OperatorDataset:
    features: torch.Tensor
    times: torch.Tensor
    profiles: torch.Tensor
    z_grid: torch.Tensor
    coords: torch.Tensor | None = None


def _scaled(value: float, lower: float, upper: float) -> float:
    return (value - lower) / (upper - lower)


def load_openfoam_operator_dataset(
    path: str | Path,
    total_time: float = 95000.0,
    device: torch.device | str | None = None,
    use_log_conductivity: bool = True,
    include_boundary_heads: bool = True,
) -> OperatorDataset:
    dataset = np.load(Path(path))
    h = np.asarray(dataset["h"], dtype=np.float32)
    x = np.asarray(dataset["x"], dtype=np.float32)
    t = np.asarray(dataset["t"], dtype=np.float32) / total_time

    n_cases = h.shape[0]
    n_grid_points = h.shape[1]
    n_simulations = int(np.asarray(dataset["K"]).shape[0])
    cases_per_simulation = n_cases // n_simulations
    sim_indices = np.arange(n_cases) // cases_per_simulation

    k_values = np.asarray(dataset["K"], dtype=np.float32).reshape(n_simulations, -1)[:, 0]
    if use_log_conductivity:
        k_values = np.log(k_values)
    theta_s = np.asarray(dataset["thetamax"], dtype=np.float32).reshape(n_simulations, -1)[:, 0]
    alpha = np.asarray(dataset["alpha"], dtype=np.float32).reshape(n_simulations, -1)[:, 0]
    theta_r = np.asarray(dataset["thetamin"], dtype=np.float32).reshape(n_simulations, -1)[:, 0]
    m = np.asarray(dataset["m"], dtype=np.float32).reshape(n_simulations, -1)[:, 0]

    base_features = np.stack([k_values, theta_s, alpha, theta_r, m], axis=1)
    case_features = base_features[sim_indices]

    if include_boundary_heads:
        anchor_cases = np.arange(0, n_cases, cases_per_simulation)
        h_top = h[anchor_cases, 0]
        h_bottom = h[anchor_cases, -1]
        h_initial = h[anchor_cases, 1]
        boundary_features = np.stack([h_top, h_bottom, h_initial], axis=1)
        case_features = np.concatenate([case_features, boundary_features[sim_indices]], axis=1)

    coords = np.stack([x, t], axis=2)
    time_column = t[:, :1]
    operator_dataset = OperatorDataset(
        features=torch.tensor(case_features, dtype=torch.float32),
        times=torch.tensor(time_column, dtype=torch.float32),
        profiles=torch.tensor(h, dtype=torch.float32),
        z_grid=torch.tensor(x[0], dtype=torch.float32),
        coords=torch.tensor(coords, dtype=torch.float32),
    )
    if device is None:
        return operator_dataset
    return OperatorDataset(
        features=operator_dataset.features.to(device),
        times=operator_dataset.times.to(device),
        profiles=operator_dataset.profiles.to(device),
        z_grid=operator_dataset.z_grid.to(device),
        coords=operator_dataset.coords.to(device),
    )


def _soil_feature_vector(
    soil: SoilParameters,
    top_pressure: float,
    bottom_pressure: float,
    initial_pressure: float,
) -> torch.Tensor:
    feature_values = [
        _scaled(torch.log10(torch.tensor(soil.saturated_hydraulic_conductivity)).item(), -6.5, -3.5),
        _scaled(soil.theta_s, 0.35, 0.5),
        _scaled(soil.alpha, 1.0, 6.0),
        _scaled(soil.theta_r, 0.02, 0.12),
        _scaled(soil.m, 0.2, 0.6),
        _scaled(top_pressure, -1.2, -0.2),
        _scaled(bottom_pressure, -12.0, -6.0),
        _scaled(initial_pressure, -11.0, -7.5),
    ]
    return torch.tensor(feature_values, dtype=torch.float32)

class RichardsOperatorProblem(OperatorProblem):
    def __init__(
        self,
        train_dataset: OperatorDataset,
        validation_dataset: OperatorDataset | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.train_dataset = self._move_dataset(train_dataset)
        self.validation_dataset = self._move_dataset(validation_dataset) if validation_dataset is not None else None
        self.feature_dim = int(self.train_dataset.features.shape[-1])
        self.n_grid_points = int(self.train_dataset.z_grid.shape[0])

    def _move_dataset(self, dataset: OperatorDataset) -> OperatorDataset:
        return OperatorDataset(
            features=dataset.features.to(self.device),
            times=dataset.times.to(self.device),
            profiles=dataset.profiles.to(self.device),
            z_grid=dataset.z_grid.to(self.device),
            coords=dataset.coords.to(self.device) if dataset.coords is not None else None,
        )

    def train_dataloader(self, batch_size: int) -> DataLoader:
        return self._make_loader(self.train_dataset, batch_size, shuffle=True)

    def validation_dataloader(self, batch_size: int) -> DataLoader | None:
        if self.validation_dataset is None:
            return None
        return self._make_loader(self.validation_dataset, batch_size, shuffle=False)

    def _make_loader(self, dataset: OperatorDataset, batch_size: int, shuffle: bool) -> DataLoader:
        if dataset.coords is None:
            tensor_dataset = TensorDataset(dataset.features, dataset.times, dataset.profiles)
        else:
            tensor_dataset = TensorDataset(dataset.features, dataset.times, dataset.profiles, dataset.coords)
        return DataLoader(tensor_dataset, batch_size=batch_size, shuffle=shuffle)

    def sample_feature_vector(
        self,
        soil_name: str,
        top_pressure_head: float,
        bottom_pressure_head: float,
        initial_pressure_head: float,
    ) -> torch.Tensor:
        soil = SOIL_LIBRARY[soil_name]
        return _soil_feature_vector(soil, top_pressure_head, bottom_pressure_head, initial_pressure_head).to(self.device)


class DeepONetRichardsProblem(RichardsOperatorProblem):
    def loss_dict(self, model: nn.Module, batch: tuple[torch.Tensor, ...]) -> Dict[str, torch.Tensor]:
        features, times, targets, *rest = batch
        coords = rest[0] if rest else None
        predictions = self.predict_profiles(model, features, times, coords)
        mse = torch.mean((predictions - targets) ** 2)
        mae = torch.mean(torch.abs(predictions - targets))
        return {"loss": mse, "mse": mse, "mae": mae}

    def predict_profiles(
        self,
        model: nn.Module,
        features: torch.Tensor,
        times: torch.Tensor,
        coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if coords is None:
            batch_size = features.shape[0]
            coords = self.train_dataset.z_grid.view(1, -1, 1).expand(batch_size, -1, -1)
            branch_inputs = torch.cat([features, times], dim=1)
        else:
            branch_inputs = features
            batch_size = branch_inputs.shape[0]
        branch_expanded = branch_inputs.unsqueeze(1).expand(-1, coords.shape[1], -1)
        predictions = model(
            branch_expanded.reshape(-1, branch_inputs.shape[-1]),
            coords.reshape(-1, coords.shape[-1]),
        )
        return predictions.reshape(batch_size, coords.shape[1])

    def prediction_inputs(
        self,
        feature_vector: torch.Tensor,
        time_value: float | torch.Tensor,
        z_grid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.train_dataset.coords is not None:
            if z_grid is None:
                z_grid = self.train_dataset.z_grid
            time_tensor = torch.full((z_grid.shape[0], 1), float(torch.as_tensor(time_value).item()), dtype=torch.float32, device=self.device)
            coords = torch.cat([z_grid.reshape(-1, 1).to(self.device), time_tensor], dim=1)
            branch = feature_vector.reshape(1, -1)
            return branch, coords
        time_tensor = torch.as_tensor(time_value, dtype=torch.float32, device=self.device).reshape(1, 1)
        branch = torch.cat([feature_vector.reshape(1, -1), time_tensor], dim=1)
        coords = self.train_dataset.z_grid.view(-1, 1)
        return branch, coords