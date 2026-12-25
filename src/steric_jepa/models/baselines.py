"""Benchmark baseline models for SIH26066 ablation and scientific comparison.

Includes:
1. MultipleLinearRegressionBaseline (ARMOR3D Step-1 statistical projection equivalent)
2. SpatialUNetBaseline (2D U-Net benchmark from OceanDepths 2026)
3. ConvGRUPrototypeBaseline (Conv2D + GRU architecture representing standard SIH prototypes)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge


class MultipleLinearRegressionBaseline:
    """Pixel-wise Ridge MLR per depth level (ARMOR3D Step-1 linear projection baseline)."""

    def __init__(self, num_depths: int = 15, alpha: float = 10.0) -> None:
        self.num_depths = num_depths
        self.models = [Ridge(alpha=alpha) for _ in range(num_depths)]

    def fit(self, x_latest: np.ndarray, y_3d: np.ndarray, ocean_mask: np.ndarray) -> None:
        """Fit per-depth ridge regression on [N, C, H, W] -> [N, Z, H, W] over ocean pixels."""
        m = np.broadcast_to(ocean_mask[None, :, :], (x_latest.shape[0], *ocean_mask.shape))
        x_flat = np.transpose(x_latest, (0, 2, 3, 1))[m]  # [N_oc, C]
        for zi in range(self.num_depths):
            y_flat = y_3d[:, zi][m]
            valid = np.isfinite(y_flat) & np.all(np.isfinite(x_flat), axis=1)
            self.models[zi].fit(x_flat[valid], y_flat[valid])

    def predict(self, x_latest: np.ndarray, ocean_mask: np.ndarray) -> np.ndarray:
        n, _, h, w = x_latest.shape
        out = np.full((n, self.num_depths, h, w), np.nan, dtype=np.float32)
        m = np.broadcast_to(ocean_mask[None, :, :], (n, h, w))
        x_flat = np.transpose(x_latest, (0, 2, 3, 1))[m]
        for zi in range(self.num_depths):
            pred_flat = self.models[zi].predict(x_flat).astype(np.float32)
            slab = np.full((n, h, w), np.nan, dtype=np.float32)
            slab[m] = pred_flat
            out[:, zi] = slab
        return out


class SpatialUNetBaseline(nn.Module):
    """Deterministic 2D U-Net predicting 15 depth levels from latest surface frame."""

    def __init__(self, in_channels: int = 19, num_depths: int = 15, base_ch: int = 32) -> None:
        super().__init__()
        self.enc1 = self._block(in_channels, base_ch)
        self.enc2 = self._block(base_ch, base_ch * 2)
        self.bottleneck = self._block(base_ch * 2, base_ch * 4)
        self.dec2 = self._block(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = self._block(base_ch * 2 + base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, num_depths, kernel_size=1)

    @staticmethod
    def _block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.GELU(),
        )

    def forward(self, x_seq: torch.Tensor, clim_grid: torch.Tensor) -> torch.Tensor:
        x = x_seq[:, -1]
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return clim_grid + self.head(d1)


class ConvGRUPrototypeBaseline(nn.Module):
    """Spatiotemporal Conv2D + GRU baseline matching common SIH26066 prototypes."""

    def __init__(self, in_channels: int = 19, hidden_ch: int = 24, num_depths: int = 15) -> None:
        super().__init__()
        self.hidden_ch = hidden_ch
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_ch, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Pixel-wise spatial ConvGRU gates
        self.gates = nn.Conv2d(hidden_ch * 2, hidden_ch * 2, kernel_size=3, padding=1)
        self.cand = nn.Conv2d(hidden_ch * 2, hidden_ch, kernel_size=3, padding=1)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_ch, num_depths, kernel_size=1),
        )

    def forward(self, x_seq: torch.Tensor, clim_grid: torch.Tensor) -> torch.Tensor:
        b, t_len, _, height, width = x_seq.shape
        h = torch.zeros(b, self.hidden_ch, height, width, device=x_seq.device, dtype=x_seq.dtype)
        # Subsample early history or run up to last 7 daily steps to bound BPTT memory
        t_start = max(0, t_len - 7)
        for t in range(t_start, t_len):
            x_feat = self.stem(x_seq[:, t])
            r, z = torch.chunk(torch.sigmoid(self.gates(torch.cat([x_feat, h], dim=1))), 2, dim=1)
            h_tilde = torch.tanh(self.cand(torch.cat([x_feat, r * h], dim=1)))
            h = (1.0 - z) * h + z * h_tilde
        return clim_grid + self.head(h)
