from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from pinn_lib import (
    DeepONet,
    DeepONetPredictor,
    DeepONetRichardsProblem,
    DeepONetTrainer,
    SupervisedTrainingConfig,
    load_openfoam_operator_dataset,
)


def require_dataset(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Файл датасета '{path}' не был найден."
        )
    return path


def main() -> None:
    output_dir = Path("examples") / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = require_dataset(Path("openfoam_dataset_3.npz"))
    train_dataset = load_openfoam_operator_dataset(dataset_path)
    problem = DeepONetRichardsProblem(train_dataset, validation_dataset=None)

    model = DeepONet(
        branch_layers=[problem.feature_dim, 128, 128, 128],
        trunk_layers=[2, 128, 128, 128],
        latent_dim=64,
        activation="tanh",
    )
    config = SupervisedTrainingConfig(
        epochs=100,
        batch_size=16,
        learning_rate=1e-3,
        print_every=20,
        use_step_scheduler=True,
        scheduler_step_size=80,
        scheduler_gamma=0.6,
    )
    trainer = DeepONetTrainer(model=model, problem=problem, config=config)
    history = trainer.fit()
    trainer.save_checkpoint(str(output_dir / "deeponet_operator.pt"))

    predictor = DeepONetPredictor(model, problem)
    feature_vector = problem.train_dataset.features[0]
    z_grid = problem.train_dataset.z_grid.cpu()
    times = [17000.0 / 95000.0, 50000.0 / 95000.0, 95000.0 / 95000.0]

    plt.figure(figsize=(10, 5))
    for time_value in times:
        profile = predictor.predict_profile(feature_vector, None, time_value)
        plt.plot(z_grid.numpy(), profile.numpy(), label=f"t={time_value:.2f}")
    plt.xlabel("Нормализованная глубина")
    plt.ylabel("Гидростатический напор")
    plt.title("DeepONet предсказанные профили")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "deeponet_profiles.png", dpi=150)
    plt.close()

    heatmap_times = torch.linspace(0.05, 1.0, 50)
    heatmap = torch.stack([predictor.predict_profile(feature_vector, None, t) for t in heatmap_times])
    plt.figure(figsize=(10, 5))
    plt.imshow(
        heatmap.numpy(),
        aspect="auto",
        origin="lower",
        extent=[0.0, 1.0, float(heatmap_times[0]), float(heatmap_times[-1])],
        cmap="viridis",
    )
    plt.colorbar(label="Гидростатический напор")
    plt.xlabel("Нормализованная глубина")
    plt.ylabel("Нормализованное время")
    plt.title("DeepONet гидростатический напор")
    plt.tight_layout()
    plt.savefig(output_dir / "deeponet_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(history.train_loss, label="train loss")
    plt.xlabel("Эпохи")
    plt.ylabel("MSE")
    plt.title("DeepONet ход обучения")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "deeponet_history.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
