"""STERIC-JEPA neural architectures and benchmark baselines."""

from steric_jepa.models.baselines import (
    ConvGRUPrototypeBaseline,
    MultipleLinearRegressionBaseline,
    SpatialUNetBaseline,
)
from steric_jepa.models.steric_jepa import StericJEPA, compute_stage1_loss

__all__ = [
    "ConvGRUPrototypeBaseline",
    "MultipleLinearRegressionBaseline",
    "SpatialUNetBaseline",
    "StericJEPA",
    "compute_stage1_loss",
]
