"""Spatio-temporal surface encoder and JEPA target EMA subsurface encoder."""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtBlock2d(nn.Module):
    """Lightweight depthwise-separable ConvNeXt residual block for ocean grids."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        pad = 3 * dilation
        self.dwconv = nn.Conv2d(
            channels, channels, kernel_size=7, padding=pad, dilation=dilation, groups=channels
        )
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        return residual + x


class SpatialAxialAttention2d(nn.Module):
    """Downsampled 2D multi-head self-attention for basin-scale wave/teleconnection context."""

    def __init__(self, channels: int, num_heads: int = 4, pool_stride: int = 4) -> None:
        super().__init__()
        self.pool_stride = pool_stride
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pooled = F.avg_pool2d(x, kernel_size=self.pool_stride, stride=self.pool_stride)
        _, _, hp, wp = pooled.shape
        tokens = pooled.flatten(2).transpose(1, 2)  # (B, hp*wp, C)
        t_norm = self.norm(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        out_grid = (tokens + attn_out).transpose(1, 2).reshape(b, c, hp, wp)
        upsampled = F.interpolate(out_grid, size=(h, w), mode="bilinear", align_corners=False)
        return x + self.proj(upsampled)


class SpatioTemporalSurfaceEncoder(nn.Module):
    """Encodes [B, T, C_in, H, W] surface observations + static ocean mask into hidden feature map."""

    def __init__(self, in_channels: int = 19, hidden_dim: int = 128) -> None:
        super().__init__()
        # Causal (2+1)D temporal aggregation over 15-day surface history:
        # factorizing temporal and spatial kernels cuts CPU im2col memory by ~9x
        self.temporal_stem = nn.Sequential(
            nn.Conv3d(in_channels, hidden_dim // 2, kernel_size=(5, 1, 1), padding=(0, 0, 0)),
            nn.GELU(),
            nn.Conv3d(hidden_dim // 2, hidden_dim, kernel_size=(3, 1, 1), padding=(0, 0, 0)),
            nn.GELU(),
            nn.Conv3d(
                hidden_dim,
                hidden_dim,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
                groups=hidden_dim,
            ),
            nn.GELU(),
        )
        # Attention pooling across remaining time steps to preserve wave propagation cues
        self.time_attn = nn.Conv3d(hidden_dim, 1, kernel_size=1)

        # Multi-scale spatial backbone preserving exact (101, 241) resolution
        self.stem = nn.Sequential(
            nn.Conv2d(hidden_dim + 1, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ConvNeXtBlock2d(hidden_dim, dilation=1),
            ConvNeXtBlock2d(hidden_dim, dilation=2),
        )
        self.global_attn = SpatialAxialAttention2d(hidden_dim, num_heads=4, pool_stride=4)
        self.stage2 = ConvNeXtBlock2d(hidden_dim, dilation=1)

    def forward(self, x_seq: torch.Tensor, ocean_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x_seq: [B, T, C_in, H, W] normalized satellite + missingness tensor.
            ocean_mask: [B, 1, H, W] or [1, 1, H, W] float mask.
        Returns:
            Hidden feature map [B, hidden_dim, H, W].
        """
        # Permute to [B, C_in, T, H, W] for 3D causal temporal mixing
        xt = x_seq.permute(0, 2, 1, 3, 4)
        # Handle short sequences gracefully if T < 7 in unit tests
        if xt.shape[2] < 7:
            pad_t = 7 - xt.shape[2]
            xt = F.pad(xt, (0, 0, 0, 0, pad_t, 0), mode="replicate")
        feat_3d = self.temporal_stem(xt)  # [B, hidden, T', H, W]
        weights = torch.softmax(self.time_attn(feat_3d), dim=2)
        feat_2d = torch.sum(feat_3d * weights, dim=2)  # [B, hidden, H, W]

        if ocean_mask.shape[0] == 1 and feat_2d.shape[0] > 1:
            ocean_mask = ocean_mask.expand(feat_2d.shape[0], -1, -1, -1)
        h = self.stem(torch.cat([feat_2d, ocean_mask], dim=1))
        h = self.stage1(h)
        h = self.global_attn(h)
        h = self.stage2(h)
        return h * ocean_mask


class SubsurfaceTargetEMAEncoder(nn.Module):
    """JEPA target encoder seeing full 3D GLORYS column + surface state (training only)."""

    def __init__(self, surface_channels: int, num_depths: int, latent_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        in_ch = surface_channels + num_depths + 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            ConvNeXtBlock2d(hidden_dim, dilation=1),
            ConvNeXtBlock2d(hidden_dim, dilation=2),
            nn.Conv2d(hidden_dim, latent_dim, kernel_size=1),
        )

    def forward(
        self,
        latest_surface: torch.Tensor,
        glorys_3d: torch.Tensor,
        ocean_mask: torch.Tensor,
    ) -> torch.Tensor:
        if ocean_mask.shape[0] == 1 and latest_surface.shape[0] > 1:
            ocean_mask = ocean_mask.expand(latest_surface.shape[0], -1, -1, -1)
        x = torch.cat([latest_surface, glorys_3d, ocean_mask], dim=1)
        return self.net(x) * ocean_mask


def create_ema_copy(module: nn.Module) -> nn.Module:
    """Create detached EMA target network with frozen gradients."""
    ema = copy.deepcopy(module)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema_weights(online: nn.Module, target: nn.Module, momentum: float) -> None:
    """Exponential moving average update of JEPA target encoder parameters."""
    for p_on, p_tg in zip(online.parameters(), target.parameters()):
        p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)
