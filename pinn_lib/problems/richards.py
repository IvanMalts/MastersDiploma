from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

from .base import PINNProblem
from ..samplers import SamplingBox, UniformSampler


@dataclass(frozen=True)
class SoilParameters:
    hydraulic_conductivity: float
    saturated_hydraulic_conductivity: float
    theta_r: float
    theta_s: float
    alpha: float
    n: float

    @property
    def m(self) -> float:
        return 1.0 - 1.0 / self.n

SOIL_LIBRARY: dict[str, SoilParameters] = {
    "dern_podz": SoilParameters(3.54e-13, 3.47e-6, 0.034, 0.45, 1.6, 1.37),
    "chernozyom": SoilParameters(9.08e-13, 8.9e-6, 0.0283, 0.4427, 1.3, 1.4),
    "suglinok": SoilParameters(3.7e-13, 3.64e-6, 0.1, 0.39, 5.9, 1.48),
}

def get_soil_parameters(name: str) -> SoilParameters:
    try:
        return SOIL_LIBRARY[name]
    except KeyError as exc:
        available = ", ".join(sorted(SOIL_LIBRARY))
        raise ValueError(f"Неизвестный тип почвы '{name}'. Доступны: {available}") from exc


@dataclass(frozen=True)
class InitialCondition:
    pressure_head: float


@dataclass(frozen=True)
class BoundaryCondition:
    top_pressure_head: float
    bottom_pressure_head: float


@dataclass(frozen=True)
class RectangularDomain2D:
    depth: float
    width: float
    top_x_min: float
    top_x_max: float


@dataclass(frozen=True)
class BoundaryCondition2D:
    top_center_pressure_head: float
    bottom_pressure_head: float
    initial_pressure_head: float
    top_side_flux: float = 0.0
    side_flux: float = 0.0


class Richards1DProblem(PINNProblem):
    def __init__(
        self,
        soil: SoilParameters,
        depth: float,
        total_time: float,
        top_depth: float,
        bottom_depth: float,
        initial_condition: InitialCondition,
        boundary_condition: BoundaryCondition,
        measurement_coords: torch.Tensor | None = None,
        measurement_values: torch.Tensor | None = None,
        n_collocation: int = 2048,
        n_boundary: int = 256,
        n_initial: int = 256,
        device: torch.device | str | None = None,
        time_epsilon: float = 1e-2,
    ) -> None:
        self.soil = soil
        self.depth = depth
        self.total_time = total_time
        self.top_depth = top_depth
        self.bottom_depth = bottom_depth
        self.initial_condition = initial_condition
        self.boundary_condition = boundary_condition
        self.measurement_coords = measurement_coords
        self.measurement_values = measurement_values
        self.n_collocation = n_collocation
        self.n_boundary = n_boundary
        self.n_initial = n_initial
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.time_epsilon = time_epsilon
        self.collocation_points = []

        self.domain_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([top_depth, 0.0], dtype=torch.float32),
                upper=torch.tensor([bottom_depth, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.top_boundary_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([top_depth, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([top_depth, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.bottom_boundary_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([bottom_depth, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([bottom_depth, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.initial_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([top_depth, 0.0], dtype=torch.float32),
                upper=torch.tensor([bottom_depth, 0.0], dtype=torch.float32),
            ),
            self.device,
        )

    def theta(self, h: torch.Tensor) -> torch.Tensor:
        soil = self.soil
        theta = torch.full_like(h, soil.theta_s)
        negative_mask = h < 0
        n = 1.0 / (1.0 - soil.m)
        theta[negative_mask] = (
            (soil.theta_s - soil.theta_r)
            / (1.0 + (soil.alpha * (-h[negative_mask] + 1e-10)) ** n) ** soil.m
            + soil.theta_r
        )
        return theta

    def effective_saturation(self, h: torch.Tensor) -> torch.Tensor:
        return (self.theta(h) - self.soil.theta_r) / (self.soil.theta_s - self.soil.theta_r)

    def specific_moisture_capacity(self, h: torch.Tensor) -> torch.Tensor:
        soil = self.soil
        se = self.effective_saturation(h)
        term1 = se ** (1.0 / soil.m)
        term2 = 1.0 - term1
        return (soil.alpha * soil.m * (soil.theta_s - soil.theta_r) / (1.0 - soil.m)) * term1 * term2 ** soil.m

    def hydraulic_conductivity(self, h: torch.Tensor) -> torch.Tensor:
        soil = self.soil
        se = self.effective_saturation(h)
        term1 = torch.pow(se + 1e-10, 0.5)
        inner_term = 1.0 - torch.pow(se + 1e-10, 1.0 / soil.m)
        return term1 * torch.pow(1.0 - torch.pow(inner_term + 1e-10, soil.m), 2)

    def _split_coords(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = coords[:, 0:1].requires_grad_(True)
        t = coords[:, 1:2].requires_grad_(True)
        return z, t

    def _model_inputs(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.cat([z, t], dim=1)

    def compute_losses(self, model: nn.Module, need_sample: bool) -> Dict[str, torch.Tensor]:
        if need_sample:
            collocation = self.domain_sampler.sample(self.n_collocation, requires_grad=True)
            top_boundary = self.top_boundary_sampler.sample(self.n_boundary, requires_grad=True)
            bottom_boundary = self.bottom_boundary_sampler.sample(self.n_boundary, requires_grad=True)
            initial_points = self.initial_sampler.sample(self.n_initial, requires_grad=True)
            self.collocation_points = (collocation, top_boundary, bottom_boundary, initial_points)
        else:
            collocation, top_boundary, bottom_boundary, initial_points = self.collocation_points

        z_coll, t_coll = self._split_coords(collocation)
        h = model(self._model_inputs(z_coll, t_coll))
        h_t = torch.autograd.grad(h, t_coll, grad_outputs=torch.ones_like(h), create_graph=True)[0]
        h_z = torch.autograd.grad(h, z_coll, grad_outputs=torch.ones_like(h), create_graph=True)[0]

        shifted_head = h / self.soil.alpha + z_coll * self.depth
        conductivity = self.hydraulic_conductivity(shifted_head)
        capacity = self.specific_moisture_capacity(shifted_head)

        pi_1 = (self.soil.saturated_hydraulic_conductivity * self.total_time * self.soil.alpha) / self.depth
        pi_2 = 1.0 / (self.depth * self.soil.alpha)

        flux = conductivity * (pi_2 * h_z)
        flux_z = torch.autograd.grad(flux, z_coll, grad_outputs=torch.ones_like(flux), create_graph=True)[0]
        residual = capacity * h_t - flux_z * pi_1
        loss_pde = torch.mean(residual.square())

        z_ic, t_ic = self._split_coords(initial_points)
        h_ic_pred = model(self._model_inputs(z_ic, t_ic))
        h_ic_true = torch.full_like(h_ic_pred, self.initial_condition.pressure_head * self.soil.alpha)
        loss_ic = torch.mean((h_ic_pred - h_ic_true).square())

        z_top, t_top = self._split_coords(top_boundary)
        top_pred = model(self._model_inputs(z_top, t_top))
        top_true = torch.full_like(top_pred, self.boundary_condition.top_pressure_head * self.soil.alpha)

        z_bottom, t_bottom = self._split_coords(bottom_boundary)
        bottom_pred = model(self._model_inputs(z_bottom, t_bottom))
        bottom_true = torch.full_like(bottom_pred, self.boundary_condition.bottom_pressure_head * self.soil.alpha)

        loss_bc = torch.mean((top_pred - top_true).square()) + torch.mean((bottom_pred - bottom_true).square())
        # gPINN part
        res_z = torch.autograd.grad(residual, z_coll, grad_outputs=torch.ones_like(residual), create_graph=True)[0]

        res_t = torch.autograd.grad(residual, t_coll, grad_outputs=torch.ones_like(residual), create_graph=True)[0]
        res_grad = torch.mean(res_z**2 + res_t**2)
        if self.measurement_coords is not None:
            measurement_pred = model(self.prediction_inputs(self.measurement_coords))
            loss_data = torch.mean((measurement_pred - self.prediction_inputs(self.measurement_values) * self.soil.alpha).square())
            return {"pde": loss_pde, "ic": loss_ic, "bc": loss_bc, "data": loss_data, "res_grad": res_grad}
        return {"pde": loss_pde, "ic": loss_ic, "bc": loss_bc, "res_grad": res_grad}

    def prediction_inputs(self, coords: torch.Tensor) -> torch.Tensor:
        return coords.to(self.device)

def _theta_from_params(
    h: torch.Tensor,
    theta_s: torch.Tensor,
    alpha: torch.Tensor,
    theta_r: torch.Tensor,
    m: torch.Tensor,
    n: torch.Tensor,
) -> torch.Tensor:
    theta = torch.full_like(h, float(theta_s.reshape(-1)[0].detach().cpu()))
    negative_mask = h < 0
    if torch.sum(negative_mask):
        theta[negative_mask] = (
            (theta_s - theta_r)
            / (1.0 + (alpha * (-h[negative_mask] + 1e-10)) ** n) ** m
            + theta_r
        )
    return theta

def _effective_saturation_from_params(
    h: torch.Tensor,
    theta_s: torch.Tensor,
    alpha: torch.Tensor,
    theta_r: torch.Tensor,
    m: torch.Tensor,
    n: torch.Tensor,
) -> torch.Tensor:
    theta = _theta_from_params(h, theta_s, alpha, theta_r, m, n)
    return (theta - theta_r) / (theta_s - theta_r)


def _specific_moisture_capacity_from_params(
    h: torch.Tensor,
    theta_s: torch.Tensor,
    alpha: torch.Tensor,
    theta_r: torch.Tensor,
    m: torch.Tensor,
    n: torch.Tensor,
) -> torch.Tensor:
    se = _effective_saturation_from_params(h, theta_s, alpha, theta_r, m, n)
    term1 = se ** (1.0 / m)
    term2 = 1.0 - term1
    return (alpha * m * (theta_s - theta_r) / (1.0 - m)) * term1 * term2 ** m

def _hydraulic_conductivity_from_params(
    h: torch.Tensor,
    theta_s: torch.Tensor,
    alpha: torch.Tensor,
    theta_r: torch.Tensor,
    m: torch.Tensor,
    n: torch.Tensor,
) -> torch.Tensor:
    se = _effective_saturation_from_params(h, theta_s, alpha, theta_r, m, n)
    term1 = torch.pow(se + 1e-10, 0.5)
    inner_term = 1.0 - torch.pow(se + 1e-10, 1.0 / m)
    return term1 * torch.pow(1.0 - torch.pow(inner_term + 1e-10, m), 2)


def load_richards_measurements(
    path: str | Path,
    depth: float,
    total_time: float,
    stride: int = 10,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows: list[tuple[float, float, float]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append((float(row["Points:1"]), float(row["Time"]), float(row["h"])))

    sampled = rows[:: max(1, stride)]
    coords = torch.tensor(
        [[depth_point / depth, time_point / total_time] for depth_point, time_point, _ in sampled],
        dtype=torch.float32,
    )
    values = torch.tensor([[head] for _, _, head in sampled], dtype=torch.float32)
    if device is None:
        return coords, values
    return coords.to(device), values.to(device)


class Richards2DProblem(PINNProblem):
    def __init__(
        self,
        soil: SoilParameters,
        domain: RectangularDomain2D,
        total_time: float,
        boundary_condition: BoundaryCondition2D,
        n_collocation: int = 4096,
        n_boundary: int = 256,
        n_initial: int = 256,
        device: torch.device | str | None = None,
        time_epsilon: float = 1e-2,
    ) -> None:
        self.soil = soil
        self.domain = domain
        self.total_time = total_time
        self.boundary_condition = boundary_condition
        self.n_collocation = n_collocation
        self.n_boundary = n_boundary
        self.n_initial = n_initial
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.time_epsilon = time_epsilon
        self.collocation_points = []

        self.domain_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, 0.0, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.top_center_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, domain.top_x_min, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([0.0, domain.top_x_max, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.top_left_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, 0.0, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([0.0, domain.top_x_min, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.top_right_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, domain.top_x_max, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.bottom_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([1.0, 0.0, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.left_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, 0.0, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.right_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, 1.0, time_epsilon], dtype=torch.float32),
                upper=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.initial_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
                upper=torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.initial_center_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, domain.top_x_min, 0.0], dtype=torch.float32),
                upper=torch.tensor([0.0, domain.top_x_max, 0.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.initial_tl_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
                upper=torch.tensor([0.0, domain.top_x_min, 0.0], dtype=torch.float32),
            ),
            self.device,
        )
        self.initial_tr_sampler = UniformSampler(
            SamplingBox(
                lower=torch.tensor([0.0, domain.top_x_max, 0.0], dtype=torch.float32),
                upper=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),
            ),
            self.device,
        )

    def _split_coords(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = coords[:, 0:1].requires_grad_(True)
        x = coords[:, 1:2].requires_grad_(True)
        t = coords[:, 2:3].requires_grad_(True)
        return z, x, t

    def _model_inputs(self, z: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.cat([z, x, t], dim=1)

    def compute_losses(self, model: nn.Module, need_sample: bool) -> Dict[str, torch.Tensor]:
        if need_sample:
            collocation = self.domain_sampler.sample(self.n_collocation, requires_grad=True)
            top_center = self.top_center_sampler.sample(self.n_boundary, requires_grad=True)
            top_left = self.top_left_sampler.sample(self.n_boundary, requires_grad=True)
            top_right = self.top_right_sampler.sample(self.n_boundary, requires_grad=True)
            bottom = self.bottom_sampler.sample(self.n_boundary, requires_grad=True)
            left = self.left_sampler.sample(self.n_boundary, requires_grad=True)
            right = self.right_sampler.sample(self.n_boundary, requires_grad=True)
            initial = self.initial_sampler.sample(self.n_initial, requires_grad=True)
            initial_center = self.initial_center_sampler.sample(self.n_initial, requires_grad=True)
            initial_tl = self.initial_tl_sampler.sample(self.n_initial, requires_grad=True)        
            initial_tr = self.initial_tr_sampler.sample(self.n_initial, requires_grad=True)
    
            self.collocation_points = (collocation, top_center, top_left, top_right, bottom, left, right, initial, initial_center, initial_tl, initial_tr)

        else:
            collocation, top_center, top_left, top_right, bottom, left, right, initial, initial_center, initial_tl, initial_tr = self.collocation_points

        z_coll, x_coll, t_coll = self._split_coords(collocation)
        h = model(self._model_inputs(z_coll, x_coll, t_coll))
        h_t = torch.autograd.grad(h, t_coll, grad_outputs=torch.ones_like(h), create_graph=True)[0]
        h_z = torch.autograd.grad(h, z_coll, grad_outputs=torch.ones_like(h), create_graph=True)[0]
        h_x = torch.autograd.grad(h, x_coll, grad_outputs=torch.ones_like(h), create_graph=True)[0]

        shifted_head = h / self.soil.alpha + z_coll * self.domain.depth
        conductivity = self.hydraulic_conductivity(shifted_head)
        capacity = self.specific_moisture_capacity(shifted_head)

        pi_z = (self.soil.saturated_hydraulic_conductivity * self.total_time * self.soil.alpha) / self.domain.depth
        grad_scale_z = 1.0 / (self.domain.depth * self.soil.alpha)
        pi_x = (self.soil.saturated_hydraulic_conductivity * self.total_time * self.soil.alpha) / self.domain.width
        grad_scale_x = 1.0 / (self.domain.width * self.soil.alpha)

        flux_z = conductivity * (grad_scale_z * h_z)
        flux_x = conductivity * (grad_scale_x * h_x)
        flux_z_grad = torch.autograd.grad(flux_z, z_coll, grad_outputs=torch.ones_like(flux_z), create_graph=True)[0]
        flux_x_grad = torch.autograd.grad(flux_x, x_coll, grad_outputs=torch.ones_like(flux_x), create_graph=True)[0]
        residual = capacity * h_t - (pi_z * flux_z_grad + pi_x * flux_x_grad)
        weights = 1.0 + 10.0 * (residual / residual.max()).detach()
        residual *= weights
        
        loss_pde = torch.mean(residual.square())

        z_ic, x_ic, t_ic = self._split_coords(initial)
        initial_pred = model(self._model_inputs(z_ic, x_ic, t_ic))
        initial_true = torch.full_like(initial_pred, self.boundary_condition.initial_pressure_head * self.soil.alpha)

        z_icc, x_icc, t_icc = self._split_coords(initial_center)
        initial_center_pred = model(self._model_inputs(z_icc, x_icc, t_icc))
        initial_center_true = torch.full_like(initial_center_pred, self.boundary_condition.top_center_pressure_head * self.soil.alpha)

        z_ictl, x_ictl, t_ictl = self._split_coords(initial_tl)
        initial_tl_pred = model(self._model_inputs(z_ictl, x_ictl, t_ictl))
        initial_tl_true = torch.full_like(initial_tl_pred, self.boundary_condition.initial_pressure_head * self.soil.alpha)

        z_ictr, x_ictr, t_ictr = self._split_coords(initial_tr)
        initial_tr_pred = model(self._model_inputs(z_ictr, x_ictr, t_ictr))
        initial_tr_true = torch.full_like(initial_tr_pred, self.boundary_condition.initial_pressure_head * self.soil.alpha)
        loss_ic = torch.mean((initial_pred - initial_true).square()) + torch.mean((initial_center_pred - initial_center_true).square()) \
            + torch.mean((initial_tl_pred - initial_tl_true).square()) + torch.mean((initial_tr_pred - initial_tr_true).square()) 

        z_tc, x_tc, t_tc = self._split_coords(top_center)
        top_center_pred = model(self._model_inputs(z_tc, x_tc, t_tc))
        top_center_true = torch.full_like(top_center_pred, self.boundary_condition.top_center_pressure_head * self.soil.alpha)

        z_bottom, x_bottom, t_bottom = self._split_coords(bottom)
        bottom_pred = model(self._model_inputs(z_bottom, x_bottom, t_bottom))
        bottom_true = torch.full_like(bottom_pred, self.boundary_condition.bottom_pressure_head * self.soil.alpha)

        z_left, x_left, t_left = self._split_coords(left)
        left_pred = model(self._model_inputs(z_left, x_left, t_left))
        left_grad_x = torch.autograd.grad(left_pred, x_left, grad_outputs=torch.ones_like(left_pred), create_graph=True)[0]

        z_right, x_right, t_right = self._split_coords(right)
        right_pred = model(self._model_inputs(z_right, x_right, t_right))
        right_grad_x = torch.autograd.grad(right_pred, x_right, grad_outputs=torch.ones_like(right_pred), create_graph=True)[0]

        z_tl, x_tl, t_tl = self._split_coords(top_left)
        top_left_pred = model(self._model_inputs(z_tl, x_tl, t_tl))
        top_left_grad_z = torch.autograd.grad(top_left_pred, z_tl, grad_outputs=torch.ones_like(top_left_pred), create_graph=True)[0]
        
        z_tr, x_tr, t_tr = self._split_coords(top_right)
        top_right_pred = model(self._model_inputs(z_tr, x_tr, t_tr))
        top_right_grad_z = torch.autograd.grad(top_right_pred, z_tr, grad_outputs=torch.ones_like(top_right_pred), create_graph=True)[0]

        loss_bc = (
            torch.mean((top_center_pred - top_center_true).square())
            + torch.mean((bottom_pred - bottom_true).square())
            + torch.mean((left_grad_x - self.boundary_condition.side_flux).square())
            + torch.mean((right_grad_x - self.boundary_condition.side_flux).square())
            + torch.mean((top_left_grad_z - self.boundary_condition.top_side_flux).square())
            + torch.mean((top_right_grad_z - self.boundary_condition.top_side_flux).square())
        )
        res_x =  torch.autograd.grad(residual, x_coll, grad_outputs=torch.ones_like(residual), create_graph=True)[0]
        res_z =  torch.autograd.grad(residual, z_coll, grad_outputs=torch.ones_like(residual), create_graph=True)[0]
        res_t =  torch.autograd.grad(residual, t_coll, grad_outputs=torch.ones_like(residual), create_graph=True)[0]
        grad_loss = torch.mean(res_x**2 + res_z ** 2 + res_t**2)
        return {"pde": loss_pde, "ic": loss_ic, "bc": loss_bc, "res_grad": grad_loss}

    def theta(self, h: torch.Tensor) -> torch.Tensor:
        soil = self.soil
        return _theta_from_params(
            h,
            torch.tensor([soil.theta_s], dtype=torch.float32, device=h.device),
            torch.tensor([soil.alpha], dtype=torch.float32, device=h.device),
            torch.tensor([soil.theta_r], dtype=torch.float32, device=h.device),
            torch.tensor([soil.m], dtype=torch.float32, device=h.device),
            torch.tensor([soil.n], dtype=torch.float32, device=h.device),
        )

    def effective_saturation(self, h: torch.Tensor) -> torch.Tensor:
        return (self.theta(h) - self.soil.theta_r) / (self.soil.theta_s - self.soil.theta_r)

    def specific_moisture_capacity(self, h: torch.Tensor) -> torch.Tensor:
        soil = self.soil
        return _specific_moisture_capacity_from_params(
            h,
            torch.tensor([soil.theta_s], dtype=torch.float32, device=h.device),
            torch.tensor([soil.alpha], dtype=torch.float32, device=h.device),
            torch.tensor([soil.theta_r], dtype=torch.float32, device=h.device),
            torch.tensor([soil.m], dtype=torch.float32, device=h.device),
            torch.tensor([soil.n], dtype=torch.float32, device=h.device),
        )

    def hydraulic_conductivity(self, h: torch.Tensor) -> torch.Tensor:
        soil = self.soil
        return _hydraulic_conductivity_from_params(
            h,
            torch.tensor([soil.theta_s], dtype=torch.float32, device=h.device),
            torch.tensor([soil.alpha], dtype=torch.float32, device=h.device),
            torch.tensor([soil.theta_r], dtype=torch.float32, device=h.device),
            torch.tensor([soil.m], dtype=torch.float32, device=h.device),
            torch.tensor([soil.n], dtype=torch.float32, device=h.device),
        )

    def prediction_inputs(self, coords: torch.Tensor) -> torch.Tensor:
        return coords.to(self.device)