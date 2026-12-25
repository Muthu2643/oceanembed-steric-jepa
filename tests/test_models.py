"""Tests for STERIC-JEPA architecture, continuous depths, VICReg orth, conformal & metrics."""

import gc
import numpy as np
import torch

from steric_jepa.calibration.conformal import StratifiedConformalCalibrator
from steric_jepa.config import DomainConfig, ModelConfig
from steric_jepa.models.steric_jepa import StericJEPA, compute_stage1_loss
from steric_jepa.models.steric_latent import (
    build_fourier_topo_features,
    vicreg_steric_orthogonality_loss,
)
from steric_jepa.physics.ocean_metrics import (
    compute_inversion_intensity,
    compute_isotherm_depth,
    compute_picp,
    compute_tchp_kj_cm2,
)


def test_steric_jepa_grid_and_continuous_depth_backward():
    dom = DomainConfig()
    cfg = ModelConfig(hidden_dim=32, num_basis_modes=6)
    model = StericJEPA(in_channels=19, num_depths=15, cfg=cfg)

    b, t_win, h, w = 2, 7, 101, 241
    x_seq = torch.randn(b, t_win, 19, h, w)
    ocean_mask = torch.ones(1, 1, h, w)
    ocean_mask[:, :, :5, :5] = 0.0
    lats_t = torch.from_numpy(dom.lats)
    lons_t = torch.from_numpy(dom.lons)
    doy_t = torch.tensor([10.0, 11.0])
    topo = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_mask)

    sst = torch.full((b, h, w), 29.0)
    clim = torch.linspace(28.0, 6.0, 15).view(1, 15, 1, 1).expand(b, 15, h, w).clone()
    depths = torch.from_numpy(dom.depths_array)
    glorys = clim + 0.5

    out = model(x_seq, topo, ocean_mask, sst, clim, depths, glorys_3d=glorys, apply_stage2_argo=True)
    assert out["temp_stage1"].shape == (b, 15, h, w)
    assert out["temp_final"].shape == (b, 15, h, w)
    assert out["var_temp"].shape == (b, 15, h, w)
    assert torch.all(out["var_temp"] > 0)
    # Exact z=0 surface SST anchor check
    assert torch.allclose(out["temp_stage1"][:, 0], sst, atol=1e-4)

    aux_targets = {
        "thermosteric_eta": torch.zeros(b, h, w),
        "halosteric_eta": torch.zeros(b, h, w),
        "mld_m": torch.full((b, h, w), 30.0),
        "barrier_flag": torch.zeros(b, h, w),
    }
    loss, logs = compute_stage1_loss(out, glorys, ocean_mask, depths, aux_targets)
    assert torch.isfinite(loss)
    loss.backward()
    model.step_ema()

    # Irregular continuous depth query (e.g. raw Argo depths 14.3, 78.6, 412.5 m)
    cast_day = torch.tensor([0, 1], dtype=torch.long)
    cast_yx = torch.tensor([[30, 80], [45, 160]], dtype=torch.long)
    cast_z = torch.tensor([[14.3, 78.6, 412.5], [3.1, 55.2, 890.0]], dtype=torch.float32)
    pts_out = model.forward_argo_points(x_seq, topo, ocean_mask, sst, clim, depths, cast_day, cast_yx, cast_z)
    assert pts_out["temp_final"].shape == (2, 3)
    assert torch.isfinite(pts_out["temp_final"]).all()

    # Test-time live float Kriging cross-attention
    corr = model.argo_adapter.assimilate_live_floats(
        out["z_full"].detach(),
        depths,
        float_z=torch.randn(b, 5, cfg.subspaces.total),
        float_depths_m=torch.tensor([[20.0, 50.0, 100.0, 150.0, 300.0]]).expand(b, -1),
        float_residuals=torch.zeros(b, 5),
    )
    assert corr.shape == (b, 15, h, w)
    assert torch.allclose(corr, torch.zeros_like(corr))
    del out, pts_out, loss, x_seq, model
    gc.collect()


def test_vicreg_orthogonality_and_conformal_calibration_and_metrics():
    zt = torch.randn(2, 48, 16, 16)
    zh = torch.randn(2, 32, 16, 16)
    mask = torch.ones(2, 1, 16, 16)
    loss_orth = vicreg_steric_orthogonality_loss(zt, zh, mask)
    assert torch.isfinite(loss_orth) and loss_orth.item() >= 0.0

    rng = np.random.default_rng(7)
    n = 600
    pred_m = rng.normal(20.0, 2.0, size=n).astype(np.float32)
    pred_s = np.full(n, 0.5, dtype=np.float32)
    # Deliberate heteroscedastic under-coverage (true noise ~ 1.2)
    obs = pred_m + rng.normal(0.0, 1.2, size=n).astype(np.float32)
    depths = rng.choice([10.0, 100.0, 500.0], size=n).astype(np.float32)
    sbs = rng.choice([1, 2, 3], size=n)

    cal = StratifiedConformalCalibrator(alpha=0.10)
    cal.fit(pred_m[:300], pred_s[:300], obs[:300], depths[:300], sbs[:300])
    low, high, _ = cal.predict_intervals(pred_m[300:], pred_s[300:], depths[300:], sbs[300:])
    cov = compute_picp(low, high, obs[300:])
    assert 0.84 <= cov <= 0.96

    # Physical hazard metrics check (TCHP, D20, BoB Inversion)
    z_vec = np.array([0, 20, 50, 100, 200, 500], dtype=np.float32)
    prof = np.array([29.0, 29.8, 27.5, 22.0, 15.0, 9.0], dtype=np.float32)[:, None, None]
    tchp = compute_tchp_kj_cm2(prof, z_vec)
    d20 = compute_isotherm_depth(prof, z_vec, isotherm_c=20.0)
    inv = compute_inversion_intensity(prof, z_vec)
    assert tchp[0, 0] > 40.0
    assert 100.0 < d20[0, 0] < 200.0
    assert np.isclose(inv[0, 0], 0.8, atol=1e-4)
