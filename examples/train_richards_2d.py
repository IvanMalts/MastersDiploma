from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pinn_lib import (
    BoundaryCondition2D,
    FNN,
    PINNPredictor,
    RectangularDomain2D,
    Richards2DProblem,
    Trainer,
    TrainingConfig,
    get_soil_parameters,
)


def main() -> None:
    output_dir = Path("examples") / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    soil = get_soil_parameters("chernozyom")
    domain = RectangularDomain2D(depth=1.2, width=1.0, top_x_min=0.46, top_x_max=0.54)
    problem = Richards2DProblem(
        soil=soil,
        domain=domain,
        total_time=7200.0,
        boundary_condition=BoundaryCondition2D(
            top_center_pressure_head=0.0,
            bottom_pressure_head=-10.0,
            initial_pressure_head=-10.0,
        ),
        n_collocation=2048,
        n_boundary=256,
        n_initial=256,
    )

    model = FNN(layer_sizes=[3, 128, 128, 128, 128, 1], activation="tanh")
    trainer = Trainer(
        model=model,
        problem=problem,
        config=TrainingConfig(epochs=10000, learning_rate=1e-3, print_every=100),
    )
    history = trainer.fit()
    trainer.save_checkpoint(str(output_dir / "richards_2d_fnn.pt"))

    predictor = PINNPredictor(model, problem)
    z = np.linspace(0.0, 1.0, 80)
    x_lines = [0.18, 0.52, 1.0]
    t_eval = 0.5

    plt.figure(figsize=(10, 5))
    for x_value in x_lines:
        coords = torch.tensor([[z_i, x_value, t_eval] for z_i in z], dtype=torch.float32)
        profile = predictor.predict(coords).reshape(-1)
        plt.plot(z * domain.depth, profile.numpy() / soil.alpha, label=f"x={x_value:.2f}")
    plt.xlabel("Глубина (м)")
    plt.ylabel("Гидравлический напор")
    plt.title("2D срезы")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "richards_2d_profiles.png", dpi=150)
    plt.close()

    grid_z, grid_x = np.meshgrid(np.linspace(0.0, 1.0, 60), np.linspace(0.0, 1.0, 60), indexing="ij")
    coords = torch.tensor(
        np.stack([grid_z.reshape(-1), grid_x.reshape(-1), np.full(grid_z.size, t_eval)], axis=1),
        dtype=torch.float32,
    )
    field = predictor.predict(coords).reshape(60, 60).numpy() / soil.alpha

    plt.figure(figsize=(6, 5))
    plt.imshow(field, cmap="jet", extent=[0.0, domain.width, domain.depth, 0.0], aspect="auto")
    plt.colorbar(label="Гидравлический напор")
    plt.xlabel("Ширина (м)")
    plt.ylabel("Глубина (м)")
    plt.title("2D решение PINN")
    plt.tight_layout()
    plt.savefig(output_dir / "richards_2d_field.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(history.total, label="loss")
    plt.plot(history.pde, label="pde")
    plt.plot(history.ic, label="ic")
    plt.plot(history.bc, label="bc")
    plt.xlabel("Эпохи")
    plt.ylabel("Функция потерь")
    plt.title("Ход обучения")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "richards_2d_history.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
