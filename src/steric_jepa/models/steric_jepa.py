"""Unified STERIC-JEPA model, Stage-2 Argo residual adapter, and physics losses."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from steric_jepa.config import ModelConfig
from steric_jepa.models.encoder import (
    SpatioTemporalSurfaceEncoder,
    SubsurfaceTargetEMAEncoder,
    create_ema_copy,
    update_ema_weights,
)
from steric_jepa.models.steric_latent import (
    PartitionedLatent,
    StericLatentPartitioner,
    vicreg_steric_orthogonality_loss,
)
from steric_jepa.models.vertical_basis import ContinuousVerticalBasisDecoder, encode_depth_features


class JEPALatentPredictor(nn.Module):
    """Predicts target subsurface baroclinic latent state from surface latent z."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, latent_dim),
            nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=1),
        )

    def forward(self, z_surf: torch.Tensor) -> torch.Tensor:
        return z_surf + self.net(z_surf)


class ArgoSim2RealAdapter(nn.Module):
    """Stage-2 residual corrector removing GLORYS12 bias relative to real Argo floats.

    Factorizes the residual into spatial latent codes x continuous depth modes
    so full-grid inference takes <5 MB RAM while matching exact cast points.
    Includes optional test-time latent Kriging cross-attention when live floats
    are supplied, defaulting cleanly to pure satellite-only mode otherwise.
    """

    def __init__(self, latent_dim: int, rank: int = 16) -> None:
        super().__init__()
        self.rank = rank
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(latent_dim, 48, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(48, rank, kernel_size=1),
        )
        self.depth_proj = nn.Sequential(
            nn.Linear(8, 32),
            nn.SiLU(),
            nn.Linear(32, rank),
        )
        # Initialize near zero so Stage-2 starts cleanly from Stage-1 GLORYS solution
        nn.init.zeros_(self.spatial_proj[-1].weight)
        nn.init.zeros_(self.spatial_proj[-1].bias)
        self.log_lengthscale = nn.Parameter(torch.tensor(0.5))

    def predict_grid_residual(
        self,
        z_full: torch.Tensor,
        depths_m: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate Stage-2 sim-to-real residual correction across full 3D grid [B, Z, H, W]."""
        s_codes = self.spatial_proj(z_full)  # [B, R, H, W]
        d_modes = self.depth_proj(encode_depth_features(depths_m))  # [Z, R]
        delta = torch.einsum("zr,brhw->bzhw", d_modes, s_codes)
        gate = (1.0 - torch.exp(-depths_m / 5.0)).view(1, depths_m.shape[0], 1, 1)
        return delta * gate

    def predict_point_residual(
        self,
        z_pts: torch.Tensor,
        depths_m: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate Stage-2 residual at irregular Argo cast depths [N, P]."""
        s_pts = self.spatial_proj(z_pts[:, :, None, None]).squeeze(-1).squeeze(-1)  # [N, R]
        d_pts = self.depth_proj(encode_depth_features(depths_m))  # [N, P, R]
        delta = torch.einsum("npr,nr->np", d_pts, s_pts)
        gate = 1.0 - torch.exp(-depths_m / 5.0)
        return delta * gate

    def assimilate_live_floats(
        self,
        z_query: torch.Tensor,
        depths_m: torch.Tensor,
        float_z: torch.Tensor,
        float_depths_m: torch.Tensor,
        float_residuals: torch.Tensor,
    ) -> torch.Tensor:
        """Optional test-time latent Kriging cross-attention from live floats.

        Propagates observed (T_float - T_model) innovations across ocean pixels
        that share matching thermosteric/halosteric/topo embedding regimes.
        Args:
            z_query: [B, D, H, W]
            depths_m: [Z]
            float_z: [B, M, D]
            float_depths_m: [B, M]
            float_residuals: [B, M]
        Returns:
            Assimilated correction [B, Z, H, W].
        """
        b, d, h, w = z_query.shape
        q_flat = z_query.flatten(2).transpose(1, 2)  # [B, H*W, D]
        q_norm = F.normalize(q_flat, dim=-1)
        k_norm = F.normalize(float_z, dim=-1)
        scale = torch.exp(self.log_lengthscale) * 8.0
        sim = torch.bmm(q_norm, k_norm.transpose(1, 2)) * scale  # [B, HW, M]
        attn = torch.softmax(sim, dim=-1)
        # Depth decay kernel between target depths and float observation depths
        z_q = depths_m.view(1, -1, 1, 1)  # [1, Z, 1, 1]
        z_f = float_depths_m.view(b, 1, 1, -1)  # [B, 1, 1, M]
        z_weight = torch.exp(-0.5 * ((z_q - z_f) / 60.0) ** 2)  # [B, Z, 1, M]
        weighted_res = attn.unsqueeze(1) * z_weight * float_residuals.view(b, 1, 1, -1)
        corr = weighted_res.sum(dim=-1).reshape(b, depths_m.shape[0], h, w)
        return corr


class StericJEPA(nn.Module):
    """Complete STERIC-JEPA architecture for SIH26066."""

    def __init__(
        self,
        in_channels: int = 19,
        num_depths: int = 15,
        cfg: Optional[ModelConfig] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        d_lat = self.cfg.subspaces.total
        self.surface_encoder = SpatioTemporalSurfaceEncoder(
            in_channels=in_channels, hidden_dim=self.cfg.hidden_dim
        )
        self.partitioner = StericLatentPartitioner(self.cfg.hidden_dim, self.cfg.subspaces)
        self.jepa_predictor = JEPALatentPredictor(d_lat)

        # Online subsurface encoder -> EMA target encoder for Stage-1 JEPA alignment
        self.subsurface_online = SubsurfaceTargetEMAEncoder(
            surface_channels=in_channels,
            num_depths=num_depths,
            latent_dim=d_lat,
            hidden_dim=self.cfg.hidden_dim,
        )
        self.subsurface_target = create_ema_copy(self.subsurface_online)

        self.decoder = ContinuousVerticalBasisDecoder(
            latent_dim=d_lat,
            topo_dim=self.cfg.subspaces.topo,
            num_modes=self.cfg.num_basis_modes,
        )
        self.argo_adapter = ArgoSim2RealAdapter(latent_dim=d_lat)

    @torch.no_grad()
    def step_ema(self) -> None:
        """Update JEPA target encoder via EMA."""
        update_ema_weights(self.subsurface_online, self.subsurface_target, self.cfg.ema_momentum)

    def encode_surface(
        self,
        x_seq: torch.Tensor,
        topo_features: torch.Tensor,
        ocean_mask: torch.Tensor,
    ) -> Tuple[PartitionedLatent, Dict[str, torch.Tensor]]:
        hidden = self.surface_encoder(x_seq, ocean_mask)
        return self.partitioner(hidden, topo_features, ocean_mask)

    def forward(
        self,
        x_seq: torch.Tensor,
        topo_features: torch.Tensor,
        ocean_mask: torch.Tensor,
        sst_surface: torch.Tensor,
        clim_grid: torch.Tensor,
        depths_m: torch.Tensor,
        glorys_3d: Optional[torch.Tensor] = None,
        apply_stage2_argo: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Full forward pass over [B, T, C, H, W] surface window."""
        part, aux = self.encode_surface(x_seq, topo_features, ocean_mask)
        z_pred_jepa = self.jepa_predictor(part.full)

        temp_stage1, var_temp = self.decoder.decode_grid(
            part.full, part.z_topo, sst_surface, clim_grid, depths_m
        )
        if apply_stage2_argo:
            delta = self.argo_adapter.predict_grid_residual(part.full, depths_m)
            temp_final = temp_stage1 + delta
        else:
            delta = torch.zeros_like(temp_stage1)
            temp_final = temp_stage1

        out: Dict[str, torch.Tensor] = {
            "temp_stage1": temp_stage1,
            "temp_final": temp_final,
            "delta_argo": delta,
            "var_temp": var_temp,
            "z_full": part.full,
            "z_thermo": part.z_thermo,
            "z_halo": part.z_halo,
            "z_ekman": part.z_ekman,
            "z_topo": part.z_topo,
            "z_pred_jepa": z_pred_jepa,
            **aux,
        }

        if glorys_3d is not None:
            with torch.no_grad():
                z_tgt = self.subsurface_target(x_seq[:, -1], glorys_3d, ocean_mask)
            out["z_target_jepa"] = z_tgt
        return out

    def forward_argo_points(
        self,
        x_seq: torch.Tensor,
        topo_features: torch.Tensor,
        ocean_mask: torch.Tensor,
        sst_surface: torch.Tensor,
        clim_grid: torch.Tensor,
        std_depths_m: torch.Tensor,
        cast_day_idx: torch.Tensor,
        cast_yx_idx: torch.Tensor,
        cast_depths_m: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Query continuous-depth STERIC-JEPA predictions at exact irregular Argo depths."""
        part, aux = self.encode_surface(x_seq, topo_features, ocean_mask)
        iy = cast_yx_idx[:, 0]
        ix = cast_yx_idx[:, 1]

        z_pts = part.full[cast_day_idx, :, iy, ix]       # [N, D]
        z_topo_pts = part.z_topo[cast_day_idx, :, iy, ix]
        sst_pts = sst_surface[cast_day_idx, iy, ix]      # [N]

        # Interpolate climatology column cleanly to exact Argo cast depths
        clim_cols = clim_grid[cast_day_idx, :, iy, ix]   # [N, 15]
        clim_surf_pts = clim_cols[:, 0]
        clim_pts = _batch_linear_interp_1d(std_depths_m, clim_cols, cast_depths_m)

        t_stage1, var_pts = self.decoder.decode_points(
            z_pts, z_topo_pts, sst_pts, clim_pts, clim_surf_pts, cast_depths_m
        )
        delta_pts = self.argo_adapter.predict_point_residual(z_pts, cast_depths_m)
        return {
            "temp_stage1": t_stage1,
            "temp_final": t_stage1 + delta_pts,
            "delta_argo": delta_pts,
            "var_temp": var_pts,
        }


def _batch_linear_interp_1d(
    xp: torch.Tensor,
    fp: torch.Tensor,
    x_query: torch.Tensor,
) -> torch.Tensor:
    """Differentiable/vectorized 1D linear interpolation for [N, Z] -> [N, P]."""
    # xp: [Z] strictly ascending, fp: [N, Z], x_query: [N, P]
    idx_hi = torch.searchsorted(xp.contiguous(), x_query.contiguous()).clamp(1, len(xp) - 1)
    idx_lo = idx_hi - 1
    x0 = xp[idx_lo]
    x1 = xp[idx_hi]
    y0 = torch.gather(fp, 1, idx_lo)
    y1 = torch.gather(fp, 1, idx_hi)
    w = (x_query - x0) / torch.clamp(x1 - x0, min=1e-6)
    return y0 + w * (y1 - y0)


def beta_nll_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    var: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Beta-NLL heteroscedastic loss (Seitzer et al., 2022) preventing variance collapse."""
    sq_err = (pred - target) ** 2
    nll = 0.5 * (torch.log(var) + sq_err / var)
    if beta > 0.0:
        nll = nll * (var.detach() ** beta)
    valid = mask > 0.5
    if not torch.any(valid):
        return pred.new_tensor(0.0)
    return nll[valid].mean()


def jepa_latent_alignment_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    ocean_mask: torch.Tensor,
) -> torch.Tensor:
    """Cosine + L2 alignment in JEPA latent space over ocean cells."""
    m = ocean_mask.squeeze(1) > 0.5
    if m.shape[0] == 1 and z_pred.shape[0] > 1:
        m = m.expand(z_pred.shape[0], -1, -1)
    p_flat = z_pred.permute(0, 2, 3, 1)[m]
    t_flat = z_target.detach().permute(0, 2, 3, 1)[m]
    if p_flat.numel() == 0:
        return z_pred.new_tensor(0.0)
    cos_loss = 1.0 - F.cosine_similarity(p_flat, t_flat, dim=-1).mean()
    mse_loss = F.mse_loss(p_flat, t_flat)
    return cos_loss + 0.25 * mse_loss


def depth_gradient_consistency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    depths_m: torch.Tensor,
    ocean_mask: torch.Tensor,
) -> torch.Tensor:
    """Vertical gradient loss (CGKDN-inspired) preserving sharp thermocline transitions."""
    dz = torch.clamp(depths_m[1:] - depths_m[:-1], min=1.0).view(1, -1, 1, 1)
    dp = (pred[:, 1:] - pred[:, :-1]) / dz
    dt = (target[:, 1:] - target[:, :-1]) / dz
    m = (ocean_mask > 0.5).expand_as(dp)
    if not torch.any(m):
        return pred.new_tensor(0.0)
    return F.l1_loss(dp[m], dt[m])


def compute_stage1_loss(
    outputs: Dict[str, torch.Tensor],
    target_glorys: torch.Tensor,
    ocean_mask: torch.Tensor,
    depths_m: torch.Tensor,
    aux_targets: Dict[str, torch.Tensor],
    weights: Tuple[float, float, float, float] = (0.5, 0.2, 0.2, 0.5),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute composite Stage-1 loss combining reconstruction, JEPA, VICReg orth, and physics."""
    lam_jepa, lam_orth, lam_aux, lam_bnll = weights
    m3d = ocean_mask.expand_as(target_glorys)

    l_recon = F.mse_loss(outputs["temp_stage1"][m3d > 0.5], target_glorys[m3d > 0.5])
    l_grad = depth_gradient_consistency_loss(outputs["temp_stage1"], target_glorys, depths_m, ocean_mask)
    l_bnll = beta_nll_loss(outputs["temp_stage1"], target_glorys, outputs["var_temp"], m3d, beta=0.5)
    l_jepa = jepa_latent_alignment_loss(outputs["z_pred_jepa"], outputs["z_target_jepa"], ocean_mask)
    l_orth = vicreg_steric_orthogonality_loss(outputs["z_thermo"], outputs["z_halo"], ocean_mask)

    m2d = ocean_mask.squeeze(1) > 0.5
    if m2d.shape[0] == 1 and outputs["eta_thermo"].shape[0] > 1:
        m2d = m2d.expand(outputs["eta_thermo"].shape[0], -1, -1)

    l_aux = (
        F.mse_loss(outputs["eta_thermo"][m2d], aux_targets["thermosteric_eta"][m2d])
        + F.mse_loss(outputs["eta_halo"][m2d], aux_targets["halosteric_eta"][m2d])
        + F.smooth_l1_loss(outputs["mld_m"][m2d] / 50.0, aux_targets["mld_m"][m2d] / 50.0)
        + F.binary_cross_entropy_with_logits(
            outputs["barrier_logit"][m2d], aux_targets["barrier_flag"][m2d]
        )
    )

    total = (
        l_recon
        + 0.2 * l_grad
        + lam_bnll * l_bnll
        + lam_jepa * l_jepa
        + lam_orth * l_orth
        + lam_aux * l_aux
    )
    logs = {
        "total": float(total.detach()),
        "recon_mse": float(l_recon.detach()),
        "grad_l1": float(l_grad.detach()),
        "jepa": float(l_jepa.detach()),
        "orth": float(l_orth.detach()),
        "aux": float(l_aux.detach()),
    }
    return total, logs
