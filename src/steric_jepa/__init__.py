"""STERIC-JEPA: Steric-Disentangled Joint-Embedding Predictive Architecture."""

import os

# Keep OpenMP/MKL virtual commit arenas bounded on desktop CPUs unless caller overrides
_DEFAULT_THREADS = "2" if os.name == "nt" else "4"
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("MKL_NUM_THREADS", _DEFAULT_THREADS)

from steric_jepa.config import DomainConfig, ModelConfig, ProjectConfig, TrainingConfig, load_config

__all__ = [
    "DomainConfig",
    "ModelConfig",
    "ProjectConfig",
    "TrainingConfig",
    "load_config",
]
