"""Depth-band and sub-basin stratified split-conformal uncertainty calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple
import numpy as np


DEPTH_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("upper_0_50m", 0.0, 50.0),
    ("thermocline_50_200m", 50.0, 200.0),
    ("deep_200_1000m", 200.0, 1005.0),
)


def depth_band_index(depths_m: np.ndarray) -> np.ndarray:
    """Map continuous depths in meters to {0: upper, 1: thermocline, 2: deep}."""
    idx = np.zeros_like(depths_m, dtype=np.int64)
    idx[(depths_m > 50.0) & (depths_m <= 200.0)] = 1
    idx[depths_m > 200.0] = 2
    return idx


@dataclass
class StratifiedConformalCalibrator:
    """Split-conformal scale calibration stratified by (subbasin_id, depth_band).

    Directly addresses lead/regime miscalibration identified in Vangapandu et al.
    (INCOIS, 2026) by fitting finite-sample conformal quantile multipliers
    q_{b,d} on normalized absolute residuals |T_obs - T_hat| / sigma_hat.
    """

    alpha: float = 0.10
    scales: Dict[Tuple[int, int], float] = field(default_factory=dict)
    global_scale: float = 1.645

    def fit(
        self,
        pred_mean: np.ndarray,
        pred_std: np.ndarray,
        obs_temp: np.ndarray,
        depths_m: np.ndarray,
        subbasin_ids: np.ndarray,
    ) -> "StratifiedConformalCalibrator":
        """Fit conformal multipliers on chronological validation Argo observations."""
        scores = np.abs(obs_temp - pred_mean) / np.maximum(pred_std, 1e-4)
        bands = depth_band_index(depths_m)

        valid_global = np.isfinite(scores)
        if np.any(valid_global):
            g = scores[valid_global]
            n_g = len(g)
            q_level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / max(n_g, 1)))
            self.global_scale = float(np.quantile(g, q_level))

        self.scales.clear()
        for sb in (1, 2, 3):
            for bd in (0, 1, 2):
                mask = valid_global & (subbasin_ids == sb) & (bands == bd)
                n = int(np.sum(mask))
                if n >= 15:
                    vals = scores[mask]
                    q_lvl = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n))
                    self.scales[(sb, bd)] = float(np.quantile(vals, q_lvl))
                else:
                    # Fallback to depth-band pooled quantile if sub-basin count is low
                    band_mask = valid_global & (bands == bd)
                    n_b = int(np.sum(band_mask))
                    if n_b >= 10:
                        q_lvl = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n_b))
                        self.scales[(sb, bd)] = float(np.quantile(scores[band_mask], q_lvl))
                    else:
                        self.scales[(sb, bd)] = self.global_scale
        return self

    def predict_intervals(
        self,
        pred_mean: np.ndarray,
        pred_std: np.ndarray,
        depths_m: np.ndarray,
        subbasin_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return calibrated (lower, upper, calibrated_std) matching nominal 1 - alpha coverage."""
        bands = depth_band_index(depths_m)
        mult = np.full_like(pred_mean, self.global_scale, dtype=np.float32)
        for (sb, bd), q in self.scales.items():
            sel = (subbasin_ids == sb) & (bands == bd)
            mult[sel] = q
        half_width = mult * np.maximum(pred_std, 1e-4)
        # Convert calibrated 90% half-width back to effective Gaussian std for CRPS comparability
        eff_std = half_width / 1.6448536
        return (pred_mean - half_width).astype(np.float32), (pred_mean + half_width).astype(np.float32), eff_std.astype(np.float32)
