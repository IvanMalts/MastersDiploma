from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn

from .problems.base import OperatorProblem, PINNProblem


@dataclass
class TrainingConfig:
    epochs: int
    learning_rate: float = 1e-3
    weight_pde: float = 1.0
    weight_ic: float = 1.0
    weight_bc: float = 1.0
    weight_data: float = 0.0
    print_every: int = 100
    use_step_scheduler: bool = True
    scheduler_step_size: int = 5000
    scheduler_gamma: float = 0.1


@dataclass
class TrainingHistory:
    total: List[float] = field(default_factory=list)
    pde: List[float] = field(default_factory=list)
    ic: List[float] = field(default_factory=list)
    bc: List[float] = field(default_factory=list)
    data: List[float] = field(default_factory=list)
    parameters: Dict[str, List[float]] = field(default_factory=dict)

@dataclass
class SupervisedTrainingConfig:
    epochs: int
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    print_every: int = 10
    use_step_scheduler: bool = False
    scheduler_step_size: int = 200
    scheduler_gamma: float = 0.5


@dataclass
class SupervisedTrainingHistory:
    train_loss: List[float] = field(default_factory=list)
    train_mae: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_mae: List[float] = field(default_factory=list)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        problem: PINNProblem,
        config: TrainingConfig,
        optimizer: torch.optim.Optimizer | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.problem = problem
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        optim_params = list(self.model.parameters()) + list(self.problem.trainable_parameters())
        self.optimizer = optimizer or torch.optim.Adam([{'params': self.model.parameters(), 'lr': config.learning_rate},
                                                        {'params': self.problem.trainable_parameters(), 'lr': config.learning_rate}])
        self.scheduler = None
        if config.use_step_scheduler:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=config.scheduler_step_size,
                gamma=config.scheduler_gamma,
            )
           
    def update_ntk_weights(self):
        self.model.eval()
                                
        self.model.zero_grad()
        losses = self.problem.compute_losses(self.model, False)
        
        grads_pde = torch.autograd.grad(losses["pde"], self.model.parameters(), retain_graph=True, allow_unused=True)
        grads_ic = torch.autograd.grad(losses["ic"], self.model.parameters(), retain_graph=True, allow_unused=True)
        grads_bc = torch.autograd.grad(losses["bc"], self.model.parameters(), retain_graph=True, allow_unused=True)
        
        def get_trace(grads):
            return sum([g.pow(2).sum() for g in grads if g is not None])
        
        tr_pde = get_trace(grads_pde)
        tr_ic = get_trace(grads_ic)
        tr_bc = get_trace(grads_bc)
        
        tr_total = tr_pde + tr_ic + tr_bc
        
        alpha = 0.9 
        max_val = 1000
        self.config.weight_pde = torch.clamp(tr_total / (tr_pde + 1e-8), max=max_val)
        self.config.weight_ic = torch.clamp(tr_total / (tr_ic + 1e-8), max=max_val)
        self.config.weight_bc = torch.clamp(tr_total / (tr_bc + 1e-8), max=max_val)
        
        self.model.train()

    def fit(self) -> TrainingHistory:
        history = TrainingHistory()
        self.model.train()

        for epoch in range(self.config.epochs):
            if epoch % 100 == 0 and epoch > 0:
                self.update_ntk_weights()
            self.optimizer.zero_grad()
            if epoch % 100 == 0:
                losses = self.problem.compute_losses(self.model, True)
            else:
                losses = self.problem.compute_losses(self.model, False)

            zero = torch.tensor(0.0, device=self.device)
            total_loss = (
                self.config.weight_pde * losses["pde"]
                + self.config.weight_ic * losses["ic"]
                + self.config.weight_bc * losses["bc"]
                + 0.01 * losses["res_grad"]
                + self.config.weight_data * losses.get("data", zero)
            )
            total_loss.backward()
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            history.total.append(float(total_loss.detach().cpu()))
            history.pde.append(float(losses["pde"].detach().cpu()))
            history.ic.append(float(losses["ic"].detach().cpu()))
            history.bc.append(float(losses["bc"].detach().cpu()))
            history.data.append(float(losses.get("data", zero).detach().cpu()))

            snapshot = self.problem.parameter_snapshot()
            for name, value in snapshot.items():
                history.parameters.setdefault(name, []).append(float(value))

            if epoch % self.config.print_every == 0:
                parts = [
                    f"Epoch {epoch:5d}",
                    f"Loss: {history.total[-1]:.2e}",
                    f"PDE: {history.pde[-1]:.2e}",
                    f"IC: {history.ic[-1]:.2e}",
                    f"BC: {history.bc[-1]:.2e}",
                ]
                if "data" in losses:
                    parts.append(f"Data: {history.data[-1]:.2e}")
                parts.extend([f"{name}: {value:.4g}" for name, value in snapshot.items()])
                print(f"w_pde: {self.config.weight_pde}, w_bc: {self.config.weight_bc}, w_ic: {self.config.weight_ic}")
                print(" | ".join(parts))

        return history

    def save_checkpoint(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)


class _OperatorTrainerBase:
    def __init__(
        self,
        model: nn.Module,
        problem: OperatorProblem,
        config: SupervisedTrainingConfig,
        optimizer: torch.optim.Optimizer | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.problem = problem
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.optimizer = optimizer or torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = None
        if config.use_step_scheduler:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=config.scheduler_step_size,
                gamma=config.scheduler_gamma,
            )

    def fit(self) -> SupervisedTrainingHistory:
        history = SupervisedTrainingHistory()
        train_loader = self.problem.train_dataloader(self.config.batch_size)
        val_loader = self.problem.validation_dataloader(self.config.batch_size)

        for epoch in range(self.config.epochs):
            self.model.train()
            train_loss_total = 0.0
            train_mae_total = 0.0
            train_batches = 0

            for batch in train_loader:
                self.optimizer.zero_grad()
                batch = tuple(tensor.to(self.device) for tensor in batch)
                metrics = self.problem.loss_dict(self.model, batch)
                metrics["loss"].backward()
                self.optimizer.step()
                train_loss_total += float(metrics["loss"].detach().cpu())
                train_mae_total += float(metrics["mae"].detach().cpu())
                train_batches += 1

            if self.scheduler is not None:
                self.scheduler.step()

            train_loss = train_loss_total / max(train_batches, 1)
            train_mae = train_mae_total / max(train_batches, 1)
            history.train_loss.append(train_loss)
            history.train_mae.append(train_mae)

            val_loss = float("nan")
            val_mae = float("nan")
            if val_loader is not None:
                self.model.eval()
                val_loss_total = 0.0
                val_mae_total = 0.0
                val_batches = 0
                with torch.no_grad():
                    for batch in val_loader:
                        batch = tuple(tensor.to(self.device) for tensor in batch)
                        metrics = self.problem.loss_dict(self.model, batch)
                        val_loss_total += float(metrics["loss"].detach().cpu())
                        val_mae_total += float(metrics["mae"].detach().cpu())
                        val_batches += 1
                val_loss = val_loss_total / max(val_batches, 1)
                val_mae = val_mae_total / max(val_batches, 1)

            history.val_loss.append(val_loss)
            history.val_mae.append(val_mae)

            if epoch % self.config.print_every == 0 or epoch == self.config.epochs - 1:
                print(
                    f"Epoch {epoch:5d} | "
                    f"Train loss: {train_loss:.2e} | "
                    f"Train MAE: {train_mae:.2e} | "
                    f"Val loss: {val_loss:.2e} | "
                    f"Val MAE: {val_mae:.2e}"
                )

        return history

    def save_checkpoint(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)


class DeepONetTrainer(_OperatorTrainerBase):
    pass
