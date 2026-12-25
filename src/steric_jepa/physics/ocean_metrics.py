"""Oceanographic evaluation metrics and operational INCOIS hazard indicators."""

from __future__ import annotations

from typing import Dict
import numpy as np
from scipy.stats import norm


RHO_SEAWATER = 1025.0
CP_SEAWATER = 3985.0


def compute_point_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, Bias (pred - target), MAE, and Pearson r over valid entries."""
    valid = np.isfinite(pred) & np.isfinite(target)
    if np.sum(valid) < 2:
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r": float("nan"), "n": 0}
    p = pred[valid].astype(np.float64)
    t = target[valid].astype(np.float64)
    diff = p - t
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    if np.std(p) < 1e-8 or np.std(t) < 1e-8:
        r = 0.0
    else:
        r = float(np.corrcoef(p, t)[0, 1])
    return {"rmse": rmse, "mae": mae, "bias": bias, "r": r, "n": int(np.sum(valid))}


def compute_gaussian_crps(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
) -> float:
    """Closed-form Continuous Ranked Probability Score (CRPS) for Gaussian forecast."""
    valid = np.isfinite(mean) & np.isfinite(std) & np.isfinite(target) & (std > 0)
    if not np.any(valid):
        return float("nan")
    z = (target[valid] - mean[valid]) / std[valid]
    crps = std[valid] * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def compute_picp(
    low: np.ndarray,
    high: np.ndarray,
    target: np.ndarray,
) -> float:
    """Prediction Interval Coverage Probability (fraction of targets inside [low, high])."""
    valid = np.isfinite(low) & np.isfinite(high) & np.isfinite(target)
    if not np.any(valid):
        return float("nan")
    covered = (target[valid] >= low[valid]) & (target[valid] <= high[valid])
    return float(np.mean(covered))


def compute_tchp_kj_cm2(
    temp_3d: np.ndarray,
    depths_m: np.ndarray,
) -> np.ndarray:
    """Compute Tropical Cyclone Heat Potential (kJ/cm^2) relative to 26 C isotherm.

    Args:
        temp_3d: [Z, H, W] temperature in deg C.
        depths_m: [Z] strictly ascending depths in meters.
    Returns:
        [H, W] TCHP map in kJ/cm^2.
    """
    excess = np.maximum(np.nan_to_num(temp_3d, nan=0.0) - 26.0, 0.0)
    # Mask above-26C contribution where ocean level is NaN
    valid = np.isfinite(temp_3d)
    excess = np.where(valid, excess, 0.0)
    integrated_c_m = np.trapezoid(excess, x=depths_m, axis=0)
    # J/m^2 -> kJ/cm^2 divides by 1e7
    return (RHO_SEAWATER * CP_SEAWATER * integrated_c_m / 1.0e7).astype(np.float32)


def compute_isotherm_depth(
    temp_3d: np.ndarray,
    depths_m: np.ndarray,
    isotherm_c: float = 20.0,
) -> np.ndarray:
    """Estimate depth (m) of a target isotherm (e.g. D20 thermocline proxy) across [Z, H, W]."""
    _, h, w = temp_3d.shape
    out = np.full((h, w), np.nan, dtype=np.float32)
    for iy in range(h):
        for ix in range(w):
            col = temp_3d[:, iy, ix]
            if not np.isfinite(col[0]):
                continue
            if col[0] <= isotherm_c:
                out[iy, ix] = float(depths_m[0])
                continue
            # Find first crossing below isotherm_c
            below = np.where(np.isfinite(col) & (col <= isotherm_c))[0]
            if len(below) == 0:
                out[iy, ix] = float(depths_m[-1])
                continue
            k = int(below[0])
            if k == 0:
                out[iy, ix] = float(depths_m[0])
            else:
                t_hi, t_lo = float(col[k - 1]), float(col[k])
                z_hi, z_lo = float(depths_m[k - 1]), float(depths_m[k])
                frac = (t_hi - isotherm_c) / max(t_hi - t_lo, 1e-6)
                out[iy, ix] = float(z_hi + frac * (z_lo - z_hi))
    return out


def compute_inversion_intensity(
    temp_3d: np.ndarray,
    depths_m: np.ndarray,
    min_depth_m: float = 10.0,
    max_depth_m: float = 125.0,
) -> np.ndarray:
    """Detect Bay of Bengal subsurface temperature inversions: max(T(z) - T(0)) in [10, 125] m."""
    band = (depths_m >= min_depth_m) & (depths_m <= max_depth_m)
    if not np.any(band):
        return np.zeros(temp_3d.shape[1:], dtype=np.float32)
    sub = temp_3d[band]
    has_val = np.any(np.isfinite(sub), axis=0) & np.isfinite(temp_3d[0])
    safe_sub = np.where(np.isfinite(sub), sub, -1e9)
    t_sub_max = np.max(safe_sub, axis=0)
    inv = np.where(has_val, np.maximum(t_sub_max - temp_3d[0], 0.0), 0.0)
    return inv.astype(np.float32)
