"""Continuous-depth Argo profile matching & GLORYS-vs-Argo residual pairing.

Unlike discrete 15-layer pipelines that discard profile measurements between
depth bins or introduce linear-interpolation errors, this module keeps raw
Argo cast depths so STERIC-JEPA can evaluate and debias at exact observed z.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from steric_jepa.config import DomainConfig


@dataclass
class ArgoCast:
    """Single quality-controlled Argo profile cast collocated to NIO grid."""

    day_idx: int
    lat_idx: int
    lon_idx: int
    lat: float
    lon: float
    depths_m: np.ndarray        # (P,) continuous depths in [0, 1000]
    temps_c: np.ndarray         # (P,) observed in-situ temperature
    glorys_temps_c: np.ndarray  # (P,) collocated GLORYS prediction/reanalysis at exact depths
    subbasin_id: int            # 1=Arabian Sea, 2=Bay of Bengal, 3=EqIO

    @property
    def residual_argo_minus_glorys(self) -> np.ndarray:
        """True observational correction delta_T = T_Argo - T_GLORYS."""
        return (self.temps_c - self.glorys_temps_c).astype(np.float32)


def sample_profile_at_continuous_depths(
    column_std: np.ndarray,
    std_depths_m: np.ndarray,
    query_depths_m: np.ndarray,
) -> np.ndarray:
    """Interpolate a gridded 15-depth profile cleanly at arbitrary cast depths."""
    valid = np.isfinite(column_std)
    if np.sum(valid) < 2:
        return np.full_like(query_depths_m, np.nan, dtype=np.float32)
    return np.interp(
        query_depths_m,
        std_depths_m[valid],
        column_std[valid],
    ).astype(np.float32)


def pack_casts_for_batch(
    casts: List[ArgoCast],
    max_casts: int,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pad variable-length Argo casts for vectorized PyTorch Stage-2 / evaluation.

    Returns:
        day_idx: (N,)
        yx_idx: (N, 2)
        depths: (N, P)
        temps: (N, P)
        glorys: (N, P)
        valid_mask: (N, P) boolean float
    """
    n = min(len(casts), max_casts)
    day_idx = np.zeros(n, dtype=np.int64)
    yx_idx = np.zeros((n, 2), dtype=np.int64)
    depths = np.zeros((n, max_points), dtype=np.float32)
    temps = np.zeros((n, max_points), dtype=np.float32)
    glorys = np.zeros((n, max_points), dtype=np.float32)
    valid_mask = np.zeros((n, max_points), dtype=np.float32)

    for i, c in enumerate(casts[:n]):
        p = min(len(c.depths_m), max_points)
        day_idx[i] = c.day_idx
        yx_idx[i, 0] = c.lat_idx
        yx_idx[i, 1] = c.lon_idx
        depths[i, :p] = c.depths_m[:p]
        temps[i, :p] = c.temps_c[:p]
        glorys[i, :p] = c.glorys_temps_c[:p]
        valid_mask[i, :p] = 1.0

    return day_idx, yx_idx, depths, temps, glorys, valid_mask


def collocate_lat_lon(
    lat: float,
    lon: float,
    domain: DomainConfig,
) -> Tuple[int, int]:
    """Map continuous geographic coordinates to nearest 0.25 deg grid cell."""
    iy = int(np.argmin(np.abs(domain.lats - lat)))
    ix = int(np.argmin(np.abs(domain.lons - lon)))
    return iy, ix
