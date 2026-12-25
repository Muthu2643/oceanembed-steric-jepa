"""Physically partitioned steric/dynamical latent space and VICReg decorrelation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from steric_jepa.config import SubspaceDims


@dataclass
class PartitionedLatent:
    """Structured latent embedding z = [z_thermo, z_halo, z_ekman, z_topo]."""

    full: torch.Tensor       # [B, D_total, H, W]
    z_thermo: torch.Tensor   # [B, D_thermo, H, W]
    z_halo: torch.Tensor     # [B, D_halo, H, W]
    z_ekman: torch.Tensor    # [B, D_ekman, H, W]
    z_topo: torch.Tensor     # [B, D_topo, H, W]


class StericLatentPartitioner(nn.Module):
    """Maps spatial encoder features to orthogonal steric subspaces + auxiliary physics heads."""

    def __init__(self, hidden_dim: int, dims: SubspaceDims) -> None:
        super().__init__()
        self.dims = dims
        # Separate projection branches reinforce physical subspace specialization
        self.proj_thermo = nn.Conv2d(hidden_dim, dims.thermo, kernel_size=1)
        self.proj_halo = nn.Conv2d(hidden_dim, dims.halo, kernel_size=1)
        self.proj_ekman = nn.Conv2d(hidden_dim, dims.ekman, kernel_size=1)
        # Topo branch fuses static Fourier coordinates (lat, lon, dist_coast, sin/cos DOY = 10 ch)
        self.proj_topo = nn.Sequential(
            nn.Conv2d(hidden_dim + 10, dims.topo, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dims.topo, dims.topo, kernel_size=1),
        )

        # Auxiliary identifiable physics heads (prevent black-box collapse)
        self.head_thermo_eta = nn.Conv2d(dims.thermo, 1, kernel_size=1)
        self.head_halo_eta = nn.Conv2d(dims.halo, 1, kernel_size=1)
        self.head_barrier_logit = nn.Conv2d(dims.halo, 1, kernel_size=1)
        self.head_mld = nn.Conv2d(dims.ekman, 1, kernel_size=1)

    def forward(
        self,
        hidden: torch.Tensor,
        topo_features: torch.Tensor,
        ocean_mask: torch.Tensor,
    ) -> Tuple[PartitionedLatent, Dict[str, torch.Tensor]]:
        if topo_features.shape[0] == 1 and hidden.shape[0] > 1:
            topo_features = topo_features.expand(hidden.shape[0], -1, -1, -1)
        if ocean_mask.shape[0] == 1 and hidden.shape[0] > 1:
            ocean_mask = ocean_mask.expand(hidden.shape[0], -1, -1, -1)

        zt = self.proj_thermo(hidden) * ocean_mask
        zh = self.proj_halo(hidden) * ocean_mask
        ze = self.proj_ekman(hidden) * ocean_mask
        zg = self.proj_topo(torch.cat([hidden, topo_features], dim=1)) * ocean_mask
        full = torch.cat([zt, zh, ze, zg], dim=1)

        aux = {
            "eta_thermo": self.head_thermo_eta(zt).squeeze(1),
            "eta_halo": self.head_halo_eta(zh).squeeze(1),
            "barrier_logit": self.head_barrier_logit(zh).squeeze(1),
            "mld_m": F.softplus(self.head_mld(ze).squeeze(1)) + 5.0,
        }
        return PartitionedLatent(full=full, z_thermo=zt, z_halo=zh, z_ekman=ze, z_topo=zg), aux


def build_fourier_topo_features(
    lats: torch.Tensor,
    lons: torch.Tensor,
    doy: torch.Tensor,
    ocean_mask: torch.Tensor,
) -> torch.Tensor:
    """Create 10-channel static + seasonal Fourier coordinate tensor [B, 10, H, W]."""
    b = doy.shape[0]
    h, w = lats.shape[0], lons.shape[0]
    lat_n = (lats - 5.0) / 25.0 * 2.0 - 1.0  # [-1, 1]
    lon_n = (lons - 45.0) / 60.0 * 2.0 - 1.0
    lat2d = lat_n[:, None].expand(h, w)
    lon2d = lon_n[None, :].expand(h, w)

    # Approximate coastal proximity proxy using local smoothed land distance
    mask_2d = ocean_mask[0, 0] if ocean_mask.ndim == 4 else ocean_mask
    # Smooth ocean fraction around each pixel as differentiable coastal proximity feature
    coast_proxy = F.avg_pool2d(mask_2d[None, None], kernel_size=9, stride=1, padding=4)[0, 0]

    phase = (2.0 * torch.pi * doy / 365.25).view(b, 1, 1)
    sin_doy = torch.sin(phase).expand(b, h, w)
    cos_doy = torch.cos(phase).expand(b, h, w)
    sin2_doy = torch.sin(2.0 * phase).expand(b, h, w)
    cos2_doy = torch.cos(2.0 * phase).expand(b, h, w)

    lat_b = lat2d[None].expand(b, h, w)
    lon_b = lon2d[None].expand(b, h, w)
    static_fourier = torch.stack(
        [
            lat_b,
            lon_b,
            torch.sin(torch.pi * lat_b),
            torch.cos(torch.pi * lat_b),
            torch.sin(torch.pi * lon_b),
            coast_proxy[None].expand(b, h, w),
            sin_doy,
            cos_doy,
            sin2_doy,
            cos2_doy,
        ],
        dim=1,
    )
    return static_fourier


def vicreg_steric_orthogonality_loss(
    z_thermo: torch.Tensor,
    z_halo: torch.Tensor,
    ocean_mask: torch.Tensor,
    gamma_var: float = 1.0,
) -> torch.Tensor:
    """Enforce decorrelation between thermosteric and halosteric subspaces + prevent collapse.

    Penalizes cross-covariance between z_thermo and z_halo across valid ocean pixels
    so Bay of Bengal salinity stratification does not collapse into thermal expansion.
    """
    m = ocean_mask.squeeze(1) > 0.5  # [B, H, W]
    if m.shape[0] == 1 and z_thermo.shape[0] > 1:
        m = m.expand(z_thermo.shape[0], -1, -1)

    t_flat = z_thermo.permute(0, 2, 3, 1)[m]  # [N_oc, D_t]
    h_flat = z_halo.permute(0, 2, 3, 1)[m]    # [N_oc, D_h]
    if t_flat.shape[0] < 8:
        return z_thermo.new_tensor(0.0)

    t_c = t_flat - t_flat.mean(dim=0, keepdim=True)
    h_c = h_flat - h_flat.mean(dim=0, keepdim=True)

    # Variance hinge prevents dead latent dimensions
    std_t = torch.sqrt(t_c.var(dim=0, unbiased=False) + 1e-4)
    std_h = torch.sqrt(h_c.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma_var - std_t).mean() + F.relu(gamma_var - std_h).mean()

    # Cross-covariance orthogonality between thermosteric and halosteric codes
    t_norm = t_c / (std_t + 1e-4)
    h_norm = h_c / (std_h + 1e-4)
    cross_cov = (t_norm.T @ h_norm) / float(t_flat.shape[0])
    orth_loss = (cross_cov ** 2).mean()
    return orth_loss + 0.25 * var_loss
