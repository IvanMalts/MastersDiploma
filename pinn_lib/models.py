from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch.fft
import torch
import torch.nn as nn


def _get_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "silu": nn.SiLU(),
        "gelu": nn.GELU(),
    }
    try:
        return activations[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Функция активации не поддерживается: {name}") from exc


def _get_initializer(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    initializers = {
        "xavier": nn.init.xavier_uniform_,
        "uniform": nn.init.uniform_,
        "kaiming": nn.init.kaiming_uniform_,
    }
    try:
        return initializers[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Метод инициализации не поддерживается: {name}") from exc


class FNN(nn.Module):
    def __init__(
        self,
        layer_sizes: Sequence[int],
        activation: str = "tanh",
        initializer: str = "xavier",
        positive_output_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes должна содержать размерности входа и выхода")

        activation_layer = _get_activation(activation)
        weight_init = _get_initializer(initializer)
        layers: list[nn.Module] = []

        for idx in range(len(layer_sizes) - 1):
            linear = nn.Linear(layer_sizes[idx], layer_sizes[idx + 1], dtype=torch.float32)
            weight_init(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if idx < len(layer_sizes) - 2:
                layers.append(activation_layer)

        self.network = nn.Sequential(*layers)
        self.positive_output_transform = positive_output_transform

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.network(x)
        if self.positive_output_transform is not None:
            output = self.positive_output_transform(output)
        return output


class PFNN(nn.Module):
    def __init__(
        self,
        dims: int,
        layer_sizes: Sequence[int],
        rank: int,
        output_dims: Sequence[int] = None,
        activation: str = "tanh",
        initializer: str = "xavier",
        positive_output_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if dims < 1:
            raise ValueError("dims должно быть положительным")
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes должно быть не меньше 2")

        activation_layer = _get_activation(activation)
        weight_init = _get_initializer(initializer)
        self.output_dims = output_dims
        self.networks = nn.ModuleList()
        for i in range(dims):
            layers: list[nn.Module] = []
            for idx in range(len(layer_sizes) - 1):
                linear = nn.Linear(layer_sizes[idx], layer_sizes[idx + 1], dtype=torch.float32)
                weight_init(linear.weight)
                nn.init.zeros_(linear.bias)
                layers.append(linear)
                if idx < len(layer_sizes) - 2:
                    layers.append(activation_layer)

            if output_dims is None:
                final_layer = nn.Linear(layer_sizes[-1], rank, dtype=torch.float32)
            else:
                final_layer = nn.Linear(layer_sizes[-1], output_dims[i], dtype=torch.float32)
            weight_init(final_layer.weight)
            nn.init.zeros_(final_layer.bias)
            layers.append(final_layer)
            self.networks.append(nn.Sequential(*layers))
        
        if output_dims is None:
            self.final_layer = nn.Linear(rank * dims, 1, dtype=torch.float32)
            weight_init(self.final_layer.weight)
            nn.init.zeros_(self.final_layer.bias)
        self.positive_output_transform = positive_output_transform

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = [network(x) for network in self.networks]
        if self.output_dims is None: 
            result = self.final_layer(torch.cat(outputs, dim=1))
            if self.positive_output_transform is not None:
                result = self.positive_output_transform(result)
        else:
            outputs[0] = self.positive_output_transform(outputs[0])
            result = torch.cat(outputs, dim=1)
        return result


class FourierFeatureNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Sequence[int] = (128, 128, 128, 128),
        n_features: int = 256,
        sigma: float = 10.0,
        output_dim: int = 1,
        positive_output_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes не должны быть пустыми")

        self.register_buffer("B", sigma * torch.randn((n_features, input_dim)))
        layers: list[nn.Module] = []
        first_layer_size = input_dim + 2 * n_features
        layers.append(nn.Linear(first_layer_size, hidden_sizes[0]))

        for idx in range(len(hidden_sizes) - 1):
            layers.append(nn.Tanh())
            layers.append(nn.Linear(hidden_sizes[idx], hidden_sizes[idx + 1]))

        layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_sizes[-1], output_dim))
        self.network = nn.Sequential(*layers)
        self.positive_output_transform = positive_output_transform
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projection = torch.matmul(x, self.B.T)
        features = torch.cat([torch.sin(projection), torch.cos(projection)], dim=1)
        output = self.network(torch.cat([x, features], dim=1))
        if self.positive_output_transform is not None:
            output = self.positive_output_transform(output)
        return output


class DeepONet(nn.Module):
    def __init__(
        self,
        branch_layers: Sequence[int],
        trunk_layers: Sequence[int],
        latent_dim: int,
        activation: str = "tanh",
        initializer: str = "xavier",
        positive_output_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.branch_net = FNN([*branch_layers, latent_dim], activation, initializer)
        self.trunk_net = FNN([*trunk_layers, latent_dim], activation, initializer)
        self.positive_output_transform = positive_output_transform

    def forward(self, branch_inputs: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        branch_latent = self.branch_net(branch_inputs)
        trunk_latent = self.trunk_net(coords)
        output = torch.einsum("nq,nq->n", branch_latent, trunk_latent).unsqueeze(1)
        if self.positive_output_transform is not None:
            output = self.positive_output_transform(output)
        return output

def negative_exponential_head(x: torch.Tensor) -> torch.Tensor:
    return -torch.exp(x)


def create_model(name: str, **kwargs: object) -> nn.Module:
    registry = {
        "fnn": FNN,
        "pfnn": PFNN,
        "fourier": FourierFeatureNetwork,
        "fourier_feature_network": FourierFeatureNetwork,
        "deeponet": DeepONet,
    }
    try:
        model_cls = registry[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Неизвестный тип модели: {name}") from exc
    return model_cls(**kwargs)
