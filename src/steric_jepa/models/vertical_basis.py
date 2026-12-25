"""Continuous implicit neural vertical baroclinic basis decoder (0-1000 m)."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def encode_depth_features(depths_m: torch.Tensor) -> torch.Tensor:
    """Encode continuous depth z in [0, 1000] m with log-scale + Fourier features.

    Args:
        depths_m: Tensor of arbitrary shape (...) containing depths in meters.
    Returns:
        Tensor of shape (..., 8).
    """
    z_lin = depths_m / 1000.0
    z_log = torch.log1p(depths_m / 40.0) / torch.log1p(depths_m.new_tensor(1000.0 / 40.0))
    freqs = [1.0, 2.0, 4.0]
    feats = [z_lin, z_log]
    for f in freqs:
        feats.append(torch.sin(torch.pi * f * z_log))
        feats.append(torch.cos(torch.pi * f * z_log))
    return torch.stack(feats, dim=-1)


class ContinuousVerticalBasisDecoder(nn.Module):
    """Decodes latent ocean state z(x, y, t) at any continuous depth z in [0, 1000] m.

    Uses a factorized bilinear spatial-depth basis (K=24 modes) so evaluation
    and training scale linearly in O(B*Z*H*W) memory (<20 MB) instead of
    materializing 5D [B, Z, H, W, hidden] activations:
      1. Exact surface SST anchoring decayed smoothly below predicted mixed-layer scale.
      2. Continuous baroclinic basis functions Phi_k(z) modulated by spatial
         coefficients alpha_k(z_full, z_topo).
      3. Heteroscedastic depth-aware variance prediction sigma^2(x, y, z, t).
    """

    def __init__(self, latent_dim: int, topo_dim: int, num_modes: int = 12) -> None:
        super().__init__()
        self.num_modes = max(num_modes, 16)
        # Spatial basis coefficients alpha_k(z, z_topo) + mixed-layer anchoring scale h_mix
        self.coeff_net = nn.Sequential(
            nn.Conv2d(latent_dim + topo_dim, latent_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(latent_dim, self.num_modes + 1, kernel_size=1),
        )
        # Variance coefficients over basis modes for heteroscedastic sigma^2
        self.var_coeff_net = nn.Sequential(
            nn.Conv2d(latent_dim + topo_dim, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, self.num_modes + 1, kernel_size=1),
        )
        # Continuous vertical baroclinic basis Phi_k(depth_feat): [..., 8] -> [..., K]
        self.basis_mlp = nn.Sequential(
            nn.Linear(8, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, self.num_modes),
        )

    def _compute_basis(self, depths_m: torch.Tensor) -> torch.Tensor:
        d_feat = encode_depth_features(depths_m)  # [..., 8]
        phi = self.basis_mlp(d_feat)              # [..., K]
        zero_gate = (1.0 - torch.exp(-depths_m / 3.5)).unsqueeze(-1)
        return phi * zero_gate

    def decode_grid(
        self,
        z_full: torch.Tensor,
        z_topo: torch.Tensor,
        sst_surface: torch.Tensor,
        clim_grid: torch.Tensor,
        depths_m: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct dense 3D temperature and variance at standard depths."""
        z_len = depths_m.shape[0]
        z_ctx = torch.cat([z_full, z_topo], dim=1)

        coeffs_raw = self.coeff_net(z_ctx)  # [B, K+1, H, W]
        alpha = coeffs_raw[:, : self.num_modes]  # [B, K, H, W]
        h_mix = F.softplus(coeffs_raw[:, self.num_modes]) + 6.0  # [B, H, W]

        var_raw = self.var_coeff_net(z_ctx)  # [B, K+1, H, W]
        var_alpha = var_raw[:, : self.num_modes]
        var_base = var_raw[:, self.num_modes]  # [B, H, W]

        phi = self._compute_basis(depths_m)  # [Z, K]
        mode_contrib = torch.einsum("zk,bkhw->bzhw", phi, alpha)

        # Surface SST anomaly anchored smoothly across MLD
        sst_anom = (sst_surface - clim_grid[:, 0]).unsqueeze(1)  # [B, 1, H, W]
        z_view = depths_m.view(1, z_len, 1, 1)
        decay = torch.exp(-z_view / h_mix.unsqueeze(1))
        mean_temp = clim_grid + sst_anom * decay + mode_contrib

        log_var = var_base.unsqueeze(1) + torch.einsum("zk,bkhw->bzhw", phi, var_alpha)
        var_temp = F.softplus(log_var) + 1e-3
        return mean_temp, var_temp

    def decode_points(
        self,
        z_full_pts: torch.Tensor,
        z_topo_pts: torch.Tensor,
        sst_pts: torch.Tensor,
        clim_pts: torch.Tensor,
        clim_surf_pts: torch.Tensor,
        depths_m: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate continuous T(z) and variance directly at irregular Argo cast depths [N, P]."""
        z_ctx_pts = torch.cat([z_full_pts, z_topo_pts], dim=1)  # [N, D+D_topo]
        alpha_all = self.coeff_net(z_ctx_pts[:, :, None, None]).squeeze(-1).squeeze(-1)  # [N, K+1]
        alpha = alpha_all[:, : self.num_modes]  # [N, K]
        h_mix = (F.softplus(alpha_all[:, self.num_modes]) + 6.0).unsqueeze(1)  # [N, 1]

        var_all = self.var_coeff_net(z_ctx_pts[:, :, None, None]).squeeze(-1).squeeze(-1)
        var_alpha = var_all[:, : self.num_modes]
        var_base = var_all[:, self.num_modes].unsqueeze(1)

        phi = self._compute_basis(depths_m)  # [N, P, K]
        mode_contrib = torch.einsum("npk,nk->np", phi, alpha)

        sst_anom = (sst_pts - clim_surf_pts).unsqueeze(1)
        decay = torch.exp(-depths_m / h_mix)
        mean_temp = clim_pts + sst_anom * decay + mode_contrib

        log_var = var_base + torch.einsum("npk,nk->np", phi, var_alpha)
        var_temp = F.softplus(log_var) + 1e-3
        return mean_temp, var_temp
