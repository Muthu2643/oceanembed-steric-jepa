"""Configuration and North Indian Ocean domain definitions for STERIC-JEPA (SIH26066)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple
import numpy as np
import yaml


STANDARD_DEPTHS_M: Tuple[float, ...] = (
    0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0,
    125.0, 150.0, 200.0, 300.0, 500.0, 700.0, 1000.0,
)

RAW_SURFACE_VARS: Tuple[str, ...] = (
    "sst", "sss", "ssh", "u_curr", "v_curr", "u_wind", "v_wind",
)

DERIVED_PHYSICS_VARS: Tuple[str, ...] = (
    "vorticity", "divergence", "ekman_w", "grad_sss", "wind_power",
)


@dataclass(frozen=True)
class DomainConfig:
    """Spatial, temporal, and vertical coordinate grid for SIH26066."""

    name: str = "north_indian_ocean"
    lat_min: float = 5.0
    lat_max: float = 30.0
    lon_min: float = 45.0
    lon_max: float = 105.0
    resolution_deg: float = 0.25
    standard_depths_m: Tuple[float, ...] = STANDARD_DEPTHS_M
    temporal_window_days: int = 15

    @property
    def lats(self) -> np.ndarray:
        """Latitude coordinates from 5.0 N to 30.0 N at 0.25 deg spacing (101 pts)."""
        n_lat = int(round((self.lat_max - self.lat_min) / self.resolution_deg)) + 1
        return np.linspace(self.lat_min, self.lat_max, n_lat, dtype=np.float32)

    @property
    def lons(self) -> np.ndarray:
        """Longitude coordinates from 45.0 E to 105.0 E at 0.25 deg spacing (241 pts)."""
        n_lon = int(round((self.lon_max - self.lon_min) / self.resolution_deg)) + 1
        return np.linspace(self.lon_min, self.lon_max, n_lon, dtype=np.float32)

    @property
    def grid_shape(self) -> Tuple[int, int]:
        """Target (H, W) spatial grid dimensions: (101, 241)."""
        return (len(self.lats), len(self.lons))

    @property
    def depths_array(self) -> np.ndarray:
        """Standard 15 depth levels as float32 array in meters."""
        return np.asarray(self.standard_depths_m, dtype=np.float32)


@dataclass(frozen=True)
class SubspaceDims:
    """Latent partitioning dimensions for physically disentangled embeddings."""

    thermo: int = 48
    halo: int = 32
    ekman: int = 24
    topo: int = 24

    @property
    def total(self) -> int:
        return self.thermo + self.halo + self.ekman + self.topo


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for STERIC-JEPA."""

    latent_dim: int = 128
    subspaces: SubspaceDims = field(default_factory=SubspaceDims)
    num_basis_modes: int = 12
    hidden_dim: int = 128
    ema_momentum: float = 0.996


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization, loss weighting, and calibration parameters."""

    seed: int = 42
    epochs_stage1: int = 25
    epochs_stage2: int = 15
    batch_size: int = 4
    lr: float = 1e-3
    lambda_jepa: float = 0.5
    lambda_orth: float = 0.2
    lambda_aux_steric: float = 0.2
    lambda_beta_nll: float = 0.5
    beta_nll: float = 0.5
    conformal_alpha: float = 0.10


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration container."""

    domain: DomainConfig = field(default_factory=DomainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def compute_nio_subbasins(
    lats: np.ndarray,
    lons: np.ndarray,
    ocean_mask: np.ndarray,
) -> np.ndarray:
    """Assign each grid cell to an oceanographic sub-basin ID.

    Codes:
        0: Land / masked
        1: Arabian Sea (lat >= 8 N, lon < 77.5 E)
        2: Bay of Bengal (lat >= 8 N, 77.5 E <= lon <= 100.0 E)
        3: Equatorial Indian Ocean / Eastern Marginal (5 N <= lat < 8 N or lon > 100 E)
    """
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    subbasin = np.zeros_like(ocean_mask, dtype=np.int64)
    valid = ocean_mask.astype(bool)

    eq_or_marg = valid & ((lat2d < 8.0) | (lon2d > 100.0))
    arabian = valid & (lat2d >= 8.0) & (lon2d < 77.5)
    bob = valid & (lat2d >= 8.0) & (lon2d >= 77.5) & (lon2d <= 100.0)

    subbasin[eq_or_marg] = 3
    subbasin[arabian] = 1
    subbasin[bob] = 2
    return subbasin


def load_config(path: str | Path) -> ProjectConfig:
    """Load ProjectConfig from YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dom_raw = raw.get("domain", {})
    domain = DomainConfig(
        name=dom_raw.get("name", "north_indian_ocean"),
        lat_min=float(dom_raw.get("lat_min", 5.0)),
        lat_max=float(dom_raw.get("lat_max", 30.0)),
        lon_min=float(dom_raw.get("lon_min", 45.0)),
        lon_max=float(dom_raw.get("lon_max", 105.0)),
        resolution_deg=float(dom_raw.get("resolution_deg", 0.25)),
        standard_depths_m=tuple(float(z) for z in dom_raw.get("standard_depths_m", STANDARD_DEPTHS_M)),
        temporal_window_days=int(dom_raw.get("temporal_window_days", 15)),
    )
    mod_raw = raw.get("model", {})
    sub_raw = mod_raw.get("subspaces", {})
    subspaces = SubspaceDims(
        thermo=int(sub_raw.get("thermo", 48)),
        halo=int(sub_raw.get("halo", 32)),
        ekman=int(sub_raw.get("ekman", 24)),
        topo=int(sub_raw.get("topo", 24)),
    )
    model = ModelConfig(
        latent_dim=int(mod_raw.get("latent_dim", subspaces.total)),
        subspaces=subspaces,
        num_basis_modes=int(mod_raw.get("num_basis_modes", 12)),
        hidden_dim=int(mod_raw.get("hidden_dim", 128)),
        ema_momentum=float(mod_raw.get("ema_momentum", 0.996)),
    )
    tr_raw = raw.get("training", {})
    training = TrainingConfig(
        seed=int(tr_raw.get("seed", 42)),
        epochs_stage1=int(tr_raw.get("epochs_stage1", 25)),
        epochs_stage2=int(tr_raw.get("epochs_stage2", 15)),
        batch_size=int(tr_raw.get("batch_size", 4)),
        lr=float(tr_raw.get("lr", 1e-3)),
        lambda_jepa=float(tr_raw.get("lambda_jepa", 0.5)),
        lambda_orth=float(tr_raw.get("lambda_orth", 0.2)),
        lambda_aux_steric=float(tr_raw.get("lambda_aux_steric", 0.2)),
        lambda_beta_nll=float(tr_raw.get("lambda_beta_nll", 0.5)),
        beta_nll=float(tr_raw.get("beta_nll", 0.5)),
        conformal_alpha=float(tr_raw.get("conformal_alpha", 0.10)),
    )
    return ProjectConfig(domain=domain, model=model, training=training)
