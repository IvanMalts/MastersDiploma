from .richards import (
    BoundaryCondition,
    BoundaryCondition2D,
    InitialCondition,
    RectangularDomain2D,
    Richards1DProblem,
    Richards2DProblem,
    SoilParameters,
    get_soil_parameters,
    load_richards_measurements,
)
from .operator_learning import (
    DeepONetRichardsProblem,
    OperatorDataset,
    RichardsOperatorProblem,
    build_richards_operator_dataset,
    load_openfoam_operator_dataset,
)

__all__ = [
    "BoundaryCondition",
    "BoundaryCondition2D",
    "DeepONetRichardsProblem",
    "InitialCondition",
    "OperatorDataset",
    "RectangularDomain2D",
    "RichardsOperatorProblem",
    "Richards1DProblem",
    "Richards2DProblem",
    "SoilParameters",
    "build_richards_operator_dataset",
    "get_soil_parameters",
    "load_openfoam_operator_dataset",
    "load_richards_measurements",
]
