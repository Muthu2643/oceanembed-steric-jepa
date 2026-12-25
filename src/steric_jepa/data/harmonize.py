"""Multi-source satellite harmonization and derived physics pipeline for SIH26066.

Harmonizes native satellite products (OSTIA 0.05 deg, SMAP/SMOS 0.125 deg,
DUACS/OSCAR/CCMP 0.25 deg, GLORYS12 1/12 deg) onto a synchronized daily
0.25 deg North Indian Ocean grid (5N-30N, 45E-105E -> 101 x 241) and
derives physical surface fields (vorticity, divergence, Ekman pumping,
salinity gradient magnitude, and wind mixing power).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from steric_jepa.config import DERIVED_PHYSICS_VARS, DomainConfig, RAW_SURFACE_VARS


EARTH_RADIUS_M = 6_371_000.0
OMEGA_RAD_S = 7.292115e-5
RHO_AIR = 1.225
DRAG_COEFF = 1.3e-3
RHO_SEA = 1025.0


@dataclass
class ChannelStats:
    """Channel-wise standardization statistics fitted strictly on train split."""

    mean: np.ndarray  # (C,)
    std: np.ndarray   # (C,)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Normalize tensor with shape (..., C, H, W) or (C, H, W)."""
        shape = [1] * (x.ndim - 3) + [-1, 1, 1]
        return (x - self.mean.reshape(shape)) / np.maximum(self.std.reshape(shape), 1e-6)

    def inverse_transform_channel(self, x: np.ndarray, channel_idx: int) -> np.ndarray:
        """Invert normalization for a single scalar channel."""
        return x * max(float(self.std[channel_idx]), 1e-6) + float(self.mean[channel_idx])


def _ensure_ascending(coord: np.ndarray, field: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    if coord[0] > coord[-1]:
        return coord[::-1].copy(), np.flip(field, axis=axis)
    return coord, field


def regrid_field_to_nio(
    field: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    method: str = "bilinear",
    res_deg: float = 0.25,
) -> np.ndarray:
    """Regrid a 2D (or [Z, H, W]) ocean field onto target NIO lat-lon grid.

    Uses NaN-safe normalized convolution for bilinear interpolation and
    conservative box averaging for finer grids (e.g., OSTIA 0.05 deg -> 0.25 deg),
    preventing coastal land-mask NaN bleed into adjacent ocean pixels.
    """
    arr = np.asarray(field, dtype=np.float32)
    squeeze_z = arr.ndim == 2
    if squeeze_z:
        arr = arr[None, ...]

    src_lats, arr = _ensure_ascending(np.asarray(src_lats, dtype=np.float64), arr, axis=1)
    src_lons, arr = _ensure_ascending(np.asarray(src_lons, dtype=np.float64), arr, axis=2)

    out = np.full((arr.shape[0], len(target_lats), len(target_lons)), np.nan, dtype=np.float32)
    half_cell = 0.5 * res_deg

    if method == "conservative_block":
        # Exact cell-bin area average across higher-resolution pixels
        lat_bins = [np.where((src_lats >= lat - half_cell) & (src_lats <= lat + half_cell))[0] for lat in target_lats]
        lon_bins = [np.where((src_lons >= lon - half_cell) & (src_lons <= lon + half_cell))[0] for lon in target_lons]
        for zi in range(arr.shape[0]):
            slab = arr[zi]
            for iy, y_idx in enumerate(lat_bins):
                if len(y_idx) == 0:
                    continue
                sub_rows = slab[y_idx, :]
                for ix, x_idx in enumerate(lon_bins):
                    if len(x_idx) == 0:
                        continue
                    patch = sub_rows[:, x_idx]
                    valid = np.isfinite(patch)
                    if np.any(valid):
                        out[zi, iy, ix] = float(np.mean(patch[valid]))
        return out[0] if squeeze_z else out

    # Normalized bilinear interpolation (NaN-safe across coastline)
    t_lat2d, t_lon2d = np.meshgrid(target_lats, target_lons, indexing="ij")
    query = np.stack([t_lat2d.ravel(), t_lon2d.ravel()], axis=-1)

    for zi in range(arr.shape[0]):
        slab = arr[zi]
        valid = np.isfinite(slab).astype(np.float32)
        filled = np.where(np.isfinite(slab), slab, 0.0)
        interp_val = RegularGridInterpolator(
            (src_lats, src_lons), filled, method="linear", bounds_error=False, fill_value=0.0
        )
        interp_w = RegularGridInterpolator(
            (src_lats, src_lons), valid, method="linear", bounds_error=False, fill_value=0.0
        )
        num = interp_val(query)
        den = interp_w(query)
        res = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.nan)
        out[zi] = res.reshape(len(target_lats), len(target_lons)).astype(np.float32)

    return out[0] if squeeze_z else out


def interpolate_vertical_to_standard_depths(
    profile_cube: np.ndarray,
    src_depths_m: np.ndarray,
    target_depths_m: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate a [Z_src, H, W] cube (e.g. GLORYS 50 levels) to 15 SIH depths."""
    z_src = np.asarray(src_depths_m, dtype=np.float64)
    z_tgt = np.asarray(target_depths_m, dtype=np.float64)
    z_count, h, w = profile_cube.shape
    flat = profile_cube.reshape(z_count, -1)
    out = np.full((len(z_tgt), flat.shape[1]), np.nan, dtype=np.float32)

    for col in range(flat.shape[1]):
        vals = flat[:, col]
        valid = np.isfinite(vals)
        if np.sum(valid) < 2:
            continue
        zv = z_src[valid]
        vv = vals[valid]
        # Avoid extrapolating below deepest valid ocean model level (bathymetry floor)
        in_range = (z_tgt >= zv[0]) & (z_tgt <= zv[-1])
        out[in_range, col] = np.interp(z_tgt[in_range], zv, vv).astype(np.float32)
        if z_tgt[0] < zv[0]:
            out[z_tgt < zv[0], col] = float(vv[0])

    return out.reshape(len(z_tgt), h, w)


def compute_derived_surface_physics(
    raw_fields: Mapping[str, np.ndarray],
    lats: np.ndarray,
    resolution_deg: float = 0.25,
    ocean_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Derive 5 dynamical surface physics channels from harmonized 2D grids.

    Supports both single day (H, W) and batch/time-series (T, H, W) arrays.
    """
    squeeze_t = raw_fields["sst"].ndim == 2
    def _to_3d(a: np.ndarray) -> np.ndarray:
        return a[None, ...] if squeeze_t else a

    sss = _to_3d(np.asarray(raw_fields["sss"], dtype=np.float32))
    uo = _to_3d(np.asarray(raw_fields["u_curr"], dtype=np.float32))
    vo = _to_3d(np.asarray(raw_fields["v_curr"], dtype=np.float32))
    uw = _to_3d(np.asarray(raw_fields["u_wind"], dtype=np.float32))
    vw = _to_3d(np.asarray(raw_fields["v_wind"], dtype=np.float32))

    dlat_rad = np.deg2rad(resolution_deg)
    dlon_rad = np.deg2rad(resolution_deg)
    dy = EARTH_RADIUS_M * dlat_rad
    cos_lat = np.cos(np.deg2rad(lats)).astype(np.float32)[:, None]  # (H, 1)
    dx = EARTH_RADIUS_M * dlon_rad * np.maximum(cos_lat, 0.1)       # (H, 1)

    # Coriolis f regularized away from equator (domain starts at 5 N so f >= 1.27e-5)
    f_cor = 2.0 * OMEGA_RAD_S * np.sin(np.deg2rad(lats)).astype(np.float32)[:, None]
    f_safe = np.where(np.abs(f_cor) > 1e-5, f_cor, np.sign(f_cor + 1e-9) * 1e-5)

    def _grad_xy(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        filled = np.where(np.isfinite(arr), arr, 0.0)
        d_dy = np.gradient(filled, dy, axis=-2)
        d_dx = np.gradient(filled, axis=-1) / dx[None, :, :]
        return d_dx.astype(np.float32), d_dy.astype(np.float32)

    du_dx, du_dy = _grad_xy(uo)
    dv_dx, dv_dy = _grad_xy(vo)
    vorticity = dv_dx - du_dy
    divergence = du_dx + dv_dy

    w_spd = np.sqrt(np.nan_to_num(uw) ** 2 + np.nan_to_num(vw) ** 2).astype(np.float32)
    tau_x = RHO_AIR * DRAG_COEFF * w_spd * np.nan_to_num(uw)
    tau_y = RHO_AIR * DRAG_COEFF * w_spd * np.nan_to_num(vw)
    dtauy_f_dx, _ = _grad_xy(tau_y / f_safe[None, :, :])
    _, dtaux_f_dy = _grad_xy(tau_x / f_safe[None, :, :])
    ekman_w = ((dtauy_f_dx - dtaux_f_dy) / RHO_SEA).astype(np.float32)

    dsss_dx, dsss_dy = _grad_xy(sss)
    grad_sss = np.sqrt(dsss_dx ** 2 + dsss_dy ** 2).astype(np.float32)
    wind_power = (w_spd ** 3).astype(np.float32)

    out = {
        "vorticity": vorticity,
        "divergence": divergence,
        "ekman_w": ekman_w,
        "grad_sss": grad_sss,
        "wind_power": wind_power,
    }
    if ocean_mask is not None:
        m = ocean_mask.astype(bool)[None, :, :]
        out = {k: np.where(m, v, 0.0).astype(np.float32) for k, v in out.items()}
    if squeeze_t:
        out = {k: v[0] for k, v in out.items()}
    return out


def harmonize_daily_cube(
    raw_daily: Mapping[str, np.ndarray],
    domain: DomainConfig,
    ocean_mask: np.ndarray,
    stats: Optional[ChannelStats] = None,
) -> Tuple[np.ndarray, np.ndarray, ChannelStats]:
    """Assemble synchronized [T, C_phys + C_mask, H, W] input tensor from raw fields.

    Applies causal forward-fill on missing ocean pixels while explicitly retaining
    per-variable binary missingness masks (matching DARWIN missingness-aware encoding).
    """
    t_steps = raw_daily["sst"].shape[0]
    h, w = domain.grid_shape
    mask_3d = np.broadcast_to(ocean_mask.astype(bool)[None, :, :], (t_steps, h, w))

    obs_masks = []
    filled_raw: Dict[str, np.ndarray] = {}
    for name in RAW_SURFACE_VARS:
        arr = np.asarray(raw_daily[name], dtype=np.float32).copy()
        valid = np.isfinite(arr) & mask_3d
        obs_masks.append(valid.astype(np.float32))
        # Causal forward fill across time for cloudy/swath-missing pixels, fallback to spatial day mean
        for ti in range(t_steps):
            day_valid = valid[ti]
            if not np.all(day_valid[mask_3d[ti]]):
                if ti > 0:
                    prev = filled_raw[name][ti - 1]
                    arr[ti] = np.where(day_valid, arr[ti], prev)
                day_mean = float(np.nanmean(arr[ti][mask_3d[ti]])) if np.any(np.isfinite(arr[ti][mask_3d[ti]])) else 0.0
                arr[ti] = np.where(np.isfinite(arr[ti]) & mask_3d[ti], arr[ti], day_mean)
            arr[ti] = np.where(mask_3d[ti], arr[ti], 0.0)
            if ti == 0:
                filled_raw[name] = np.empty_like(arr)
            filled_raw[name][ti] = arr[ti]

    derived = compute_derived_surface_physics(
        filled_raw, domain.lats, resolution_deg=domain.resolution_deg, ocean_mask=ocean_mask
    )

    phys_stack = np.stack(
        [filled_raw[k] for k in RAW_SURFACE_VARS] + [derived[k] for k in DERIVED_PHYSICS_VARS],
        axis=1,
    ).astype(np.float32)  # (T, 12, H, W)
    mask_stack = np.stack(obs_masks, axis=1).astype(np.float32)  # (T, 7, H, W)

    if stats is None:
        m_broad = np.broadcast_to(mask_3d[:, None, :, :], phys_stack.shape)
        means = np.zeros(phys_stack.shape[1], dtype=np.float32)
        stds = np.ones(phys_stack.shape[1], dtype=np.float32)
        for ci in range(phys_stack.shape[1]):
            vals = phys_stack[:, ci][m_broad[:, ci]]
            means[ci] = float(np.mean(vals)) if vals.size else 0.0
            stds[ci] = float(np.std(vals)) if vals.size else 1.0
        stats = ChannelStats(mean=means, std=stds)

    norm_phys = stats.transform(phys_stack)
    norm_phys = np.where(mask_3d[:, None, :, :], norm_phys, 0.0).astype(np.float32)
    combined = np.concatenate([norm_phys, mask_stack], axis=1).astype(np.float32)  # (T, 19, H, W)
    return combined, mask_stack, stats
