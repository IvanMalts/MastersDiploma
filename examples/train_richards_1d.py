import torch

from pinn_lib import (
    BoundaryCondition,
    FNN,
    InitialCondition,
    PINNPredictor,
    Richards1DProblem,
    Trainer,
    TrainingConfig,
    get_soil_parameters,
)
from pinn_lib.models import negative_exponential_head


def main() -> None:
    soil = get_soil_parameters("chernozyom")
    problem = Richards1DProblem(
        soil=soil,
        depth=0.6,
        total_time=95000.0,
        top_depth=0.0,
        bottom_depth=1.0,
        initial_condition=InitialCondition(pressure_head=-10.0),
        boundary_condition=BoundaryCondition(top_pressure_head=-0.75, bottom_pressure_head=-10.0),
        n_collocation=512,
        n_boundary=128,
        n_initial=128,
    )

    model = FNN(
        layer_sizes=[2, 100, 100, 100, 100, 100, 1],
        activation="tanh",
        positive_output_transform=negative_exponential_head,
    )
    config = TrainingConfig(epochs=1000, learning_rate=1e-3, print_every=100)
    trainer = Trainer(model=model, problem=problem, config=config)
    history = trainer.fit()
    trainer.save_checkpoint("richards_1d_fnn.pt")

    predictor = PINNPredictor(model, problem)
    query = torch.tensor(
        [
            [0.0, 0.1],
            [0.25, 0.5],
            [0.5, 0.9],
        ],
        dtype=torch.float32,
    )
    prediction = predictor.predict(query)

    print("Достигнуто значение функции потерь:", history.total[-1])
    print("Оценка PINN:")
    print(prediction)


if __name__ == "__main__":
    main()
