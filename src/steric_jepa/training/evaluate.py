"""Chronological benchmark and ablation suite comparing baselines vs. STERIC-JEPA."""

from __future__ import annotations

import argparse
import gc
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F

from steric_jepa.config import ModelConfig, ProjectConfig
from steric_jepa.data.argo_matching import sample_profile_at_continuous_depths
from steric_jepa.data.harmonize import harmonize_daily_cube
from steric_jepa.data.synthetic_nio import generate_synthetic_nio
from steric_jepa.models.baselines import (
    ConvGRUPrototypeBaseline,
    MultipleLinearRegressionBaseline,
    SpatialUNetBaseline,
)
from steric_jepa.physics.ocean_metrics import (
    compute_gaussian_crps,
    compute_inversion_intensity,
    compute_picp,
    compute_point_metrics,
    compute_tchp_kj_cm2,
)
from steric_jepa.training.train import (
    PreparedSplits,
    build_window_batch,
    predict_on_casts,
    train_steric_jepa,
)
from steric_jepa.models.steric_latent import build_fourier_topo_features


def prepare_chronological_splits(
    num_days: int = 90,
    cfg: ProjectConfig | None = None,
) -> PreparedSplits:
    """Create non-leaking chronological Train (70%) / Val-Calib (15%) / Test (15%) splits."""
    conf = cfg or ProjectConfig()
    ds = generate_synthetic_nio(num_days=num_days, domain=conf.domain, seed=conf.training.seed)

    t_train_end = int(0.70 * num_days)
    t_val_end = int(0.85 * num_days)
    train_days = np.arange(0, t_train_end)
    val_days = np.arange(t_train_end, t_val_end)
    test_days = np.arange(t_val_end, num_days)

    # Fit standardization strictly on training slice
    train_raw = {k: v[:t_train_end] for k, v in ds.raw_surface.items()}
    _, _, train_stats = harmonize_daily_cube(train_raw, conf.domain, ds.ocean_mask, stats=None)
    x_norm, _, _ = harmonize_daily_cube(ds.raw_surface, conf.domain, ds.ocean_mask, stats=train_stats)

    def _fill_surface(arr_in: np.ndarray) -> np.ndarray:
        arr = arr_in.copy()
        for t in range(num_days):
            m_valid = np.isfinite(arr[t]) & ds.ocean_mask
            if not np.all(m_valid[ds.ocean_mask]):
                fill = arr[t - 1] if t > 0 else float(np.nanmean(arr[t][ds.ocean_mask]))
                arr[t] = np.where(m_valid, arr[t], fill)
            arr[t] = np.where(ds.ocean_mask, arr[t], 0.0)
        return arr

    sst_raw = _fill_surface(ds.raw_surface["sst"])
    sss_raw = _fill_surface(ds.raw_surface["sss"])
    ssh_raw = np.where(ds.ocean_mask[None, :, :], ds.raw_surface["ssh"], 0.0).astype(np.float32)

    clim_grid = np.full(ds.glorys_temp.shape[1:], np.nan, dtype=np.float32)
    clim_grid[:, ds.ocean_mask] = np.nanmean(
        ds.glorys_temp[:t_train_end][:, :, ds.ocean_mask], axis=0
    ).astype(np.float32)
    train_casts = [c for c in ds.argo_casts if c.day_idx < t_train_end]
    val_casts = [c for c in ds.argo_casts if t_train_end <= c.day_idx < t_val_end]
    test_casts = [c for c in ds.argo_casts if c.day_idx >= t_val_end]

    return PreparedSplits(
        x_norm=x_norm,
        sst_raw=sst_raw,
        glorys_temp=ds.glorys_temp,
        clim_grid=clim_grid,
        ocean_mask=ds.ocean_mask,
        subbasin_map=ds.subbasin_map,
        thermosteric_eta=ds.thermosteric_eta,
        halosteric_eta=ds.halosteric_eta,
        mld_m=ds.mld_m,
        barrier_flag=ds.barrier_flag,
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        train_casts=train_casts,
        val_casts=val_casts,
        test_casts=test_casts,
        sss_raw=sss_raw,
        ssh_raw=ssh_raw,
        channel_mean=train_stats.mean.astype(np.float32),
        channel_std=train_stats.std.astype(np.float32),
        dates_iso=[
            str(np.datetime64("2023-01-01") + np.timedelta64(int(d), "D"))
            for d in range(num_days)
        ],
        data_source=f"synthetic_nio:{num_days}d",
    )


def _eval_grid_predictions_at_casts(
    grid_preds: Dict[int, np.ndarray],
    splits: PreparedSplits,
    casts,
    depths_m: np.ndarray,
) -> Dict[str, float]:
    """Compare discrete 15-depth gridded baselines against continuous held-out Argo casts."""
    preds, obs, bob_p, bob_o, as_p, as_o = [], [], [], [], [], []
    for c in casts:
        col = grid_preds[c.day_idx][:, c.lat_idx, c.lon_idx]
        p_z = sample_profile_at_continuous_depths(col, depths_m, c.depths_m)
        preds.append(p_z)
        obs.append(c.temps_c)
        if c.subbasin_id == 2:
            bob_p.append(p_z)
            bob_o.append(c.temps_c)
        elif c.subbasin_id == 1:
            as_p.append(p_z)
            as_o.append(c.temps_c)
    all_m = compute_point_metrics(np.concatenate(preds), np.concatenate(obs))
    bob_m = compute_point_metrics(np.concatenate(bob_p), np.concatenate(bob_o)) if bob_p else {"rmse": float("nan")}
    as_m = compute_point_metrics(np.concatenate(as_p), np.concatenate(as_o)) if as_p else {"rmse": float("nan")}
    all_m["bob_rmse"] = bob_m["rmse"]
    all_m["as_rmse"] = as_m["rmse"]
    return all_m


def evaluate_baselines_on_splits(
    splits: PreparedSplits,
    cfg: ProjectConfig,
    epochs: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate Climatology, GLORYS12, Ridge MLR, 2D U-Net, and Conv2D+GRU on test casts."""
    depths_m = cfg.domain.depths_array
    eval_casts = splits.test_casts if splits.test_casts else splits.val_casts
    eval_days = splits.test_days if len(splits.test_days) > 0 else splits.val_days
    results: Dict[str, Dict[str, float]] = {}
    if not eval_casts or len(eval_days) == 0:
        return results

    # 1. Climatology Baseline
    clim_preds = {int(d): splits.clim_grid for d in eval_days}
    results["Climatology"] = _eval_grid_predictions_at_casts(clim_preds, splits, eval_casts, depths_m)

    # 2. GLORYS12 Reanalysis Target (interpolated cleanly at cast depths)
    glorys_preds = {int(d): splits.glorys_temp[int(d)] for d in eval_days}
    results["GLORYS12 Reanalysis"] = _eval_grid_predictions_at_casts(glorys_preds, splits, eval_casts, depths_m)

    # 3. Ridge MLR (ARMOR3D Step-1 equivalent)
    mlr = MultipleLinearRegressionBaseline(num_depths=len(depths_m))
    mlr.fit(splits.x_norm[splits.train_days], splits.glorys_temp[splits.train_days], splits.ocean_mask)
    mlr_test = mlr.predict(splits.x_norm[eval_days], splits.ocean_mask)
    mlr_preds = {int(d): mlr_test[idx] for idx, d in enumerate(eval_days)}
    results["Ridge MLR (ARMOR3D)"] = _eval_grid_predictions_at_casts(mlr_preds, splits, eval_casts, depths_m)
    del mlr, mlr_test, mlr_preds
    gc.collect()

    clim_t = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(device)
    for name, cls in [
        ("2D U-Net", SpatialUNetBaseline),
        ("Conv2D+GRU (SIH-Proto)", ConvGRUPrototypeBaseline),
    ]:
        net = cls(in_channels=splits.x_norm.shape[1], num_depths=len(depths_m)).to(device)
        _train_torch_grid_baseline(net, splits, cfg, epochs=epochs, device=device)
        net.eval()
        with torch.no_grad():
            preds_map = {}
            for d in eval_days:
                x_seq = build_window_batch(splits.x_norm, np.array([d]), cfg.domain.temporal_window_days).to(device)
                preds_map[int(d)] = net(x_seq, clim_t.unsqueeze(0))[0].cpu().numpy()
        results[name] = _eval_grid_predictions_at_casts(preds_map, splits, eval_casts, depths_m)
        del net, preds_map
        gc.collect()

    return results


def _train_torch_grid_baseline(
    model: torch.nn.Module,
    splits: PreparedSplits,
    cfg: ProjectConfig,
    epochs: int,
    device: torch.device,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ocean_t = torch.from_numpy(splits.ocean_mask).to(device).view(1, 1, *cfg.domain.grid_shape)
    clim_t = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(device)
    model.train()
    for _ in range(epochs):
        for i in range(0, len(splits.train_days), cfg.training.batch_size):
            bd = splits.train_days[i : i + cfg.training.batch_size]
            x_seq = build_window_batch(splits.x_norm, bd, cfg.domain.temporal_window_days).to(device)
            y_gt = torch.from_numpy(np.nan_to_num(splits.glorys_temp[bd], nan=0.0)).to(device)
            clim_b = clim_t.unsqueeze(0).expand(len(bd), -1, -1, -1)
            opt.zero_grad(set_to_none=True)
            pred = model(x_seq, clim_b)
            m = ocean_t.expand_as(y_gt)
            loss = F.mse_loss(pred[m], y_gt[m])
            loss.backward()
            opt.step()
            del x_seq, y_gt, clim_b, pred, loss
    gc.collect()


def run_benchmark(num_days: int = 60, epochs: int = 6, hidden_dim: int = 64) -> Dict[str, Dict[str, float]]:
    """Run full comparison of baselines vs. STERIC-JEPA on held-out NIO Argo profiles."""
    cfg = ProjectConfig()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ProjectConfig(
        domain=cfg.domain,
        model=ModelConfig(hidden_dim=hidden_dim, num_basis_modes=12),
        training=type(cfg.training)(
            seed=cfg.training.seed,
            epochs_stage1=epochs,
            epochs_stage2=max(2, epochs // 2),
            batch_size=1 if dev.type == "cpu" else 2,
            lr=1e-3,
        ),
    )
    splits = prepare_chronological_splits(num_days=num_days, cfg=cfg)
    depths_m = cfg.domain.depths_array

    results: Dict[str, Dict[str, float]] = {}

    # 1. Climatology Baseline
    clim_preds = {int(d): splits.clim_grid for d in splits.test_days}
    results["Climatology"] = _eval_grid_predictions_at_casts(clim_preds, splits, splits.test_casts, depths_m)

    # 2. Ridge MLR (ARMOR3D Step-1 equivalent)
    mlr = MultipleLinearRegressionBaseline(num_depths=len(depths_m))
    mlr.fit(splits.x_norm[splits.train_days], splits.glorys_temp[splits.train_days], splits.ocean_mask)
    mlr_test = mlr.predict(splits.x_norm[splits.test_days], splits.ocean_mask)
    mlr_preds = {int(d): mlr_test[idx] for idx, d in enumerate(splits.test_days)}
    results["MLR (ARMOR3D-Step1)"] = _eval_grid_predictions_at_casts(mlr_preds, splits, splits.test_casts, depths_m)
    del mlr, mlr_test, mlr_preds
    gc.collect()

    # 3. 2D U-Net Baseline
    unet = SpatialUNetBaseline(in_channels=splits.x_norm.shape[1], num_depths=len(depths_m)).to(dev)
    _train_torch_grid_baseline(unet, splits, cfg, epochs=epochs, device=dev)
    unet.eval()
    with torch.no_grad():
        clim_t = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(dev)
        unet_preds = {}
        for d in splits.test_days:
            x_seq = build_window_batch(splits.x_norm, np.array([d]), cfg.domain.temporal_window_days).to(dev)
            unet_preds[int(d)] = unet(x_seq, clim_t.unsqueeze(0))[0].cpu().numpy()
    results["2D U-Net"] = _eval_grid_predictions_at_casts(unet_preds, splits, splits.test_casts, depths_m)
    del unet, unet_preds
    gc.collect()

    # 4. Conv2D + GRU Prototype Baseline
    cgru = ConvGRUPrototypeBaseline(in_channels=splits.x_norm.shape[1], num_depths=len(depths_m)).to(dev)
    _train_torch_grid_baseline(cgru, splits, cfg, epochs=epochs, device=dev)
    cgru.eval()
    with torch.no_grad():
        cgru_preds = {}
        for d in splits.test_days:
            x_seq = build_window_batch(splits.x_norm, np.array([d]), cfg.domain.temporal_window_days).to(dev)
            cgru_preds[int(d)] = cgru(x_seq, clim_t.unsqueeze(0))[0].cpu().numpy()
    results["Conv2D+GRU (SIH-Proto)"] = _eval_grid_predictions_at_casts(cgru_preds, splits, splits.test_casts, depths_m)
    del clim_preds, cgru, cgru_preds, clim_t
    gc.collect()

    # 5. STERIC-JEPA (Stage-1 only vs Stage-1 + Stage-2 Argo + Conformal)
    model, calibrator, _ = train_steric_jepa(splits, cfg, device=dev, use_jepa=True, use_steric_orth=True, use_stage2_argo=True)
    clim_t = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(dev)

    for label, apply_s2 in [("STERIC-JEPA (Stage1)", False), ("STERIC-JEPA (Full+Argo+Conf)", True)]:
        p_mean, p_std, obs_t, z_all, sb_all = predict_on_casts(
            model, splits, splits.test_casts, cfg, dev, apply_stage2=apply_s2
        )
        m = compute_point_metrics(p_mean, obs_t)
        bob = compute_point_metrics(p_mean[sb_all == 2], obs_t[sb_all == 2])
        low, high, eff_std = calibrator.predict_intervals(p_mean, p_std, z_all, sb_all)
        m["bob_rmse"] = bob["rmse"]
        m["crps"] = compute_gaussian_crps(p_mean, eff_std if apply_s2 else p_std, obs_t)
        m["picp_90"] = compute_picp(low, high, obs_t)
        results[label] = m

    # Operational TCHP & Bay of Bengal inversion diagnostics on final test day
    d_last = int(splits.test_days[-1])
    with torch.no_grad():
        x_seq = build_window_batch(splits.x_norm, np.array([d_last]), cfg.domain.temporal_window_days).to(dev)
        lats_t = torch.from_numpy(cfg.domain.lats).to(dev)
        lons_t = torch.from_numpy(cfg.domain.lons).to(dev)
        depths_t = torch.from_numpy(depths_m).to(dev)
        ocean_t = torch.from_numpy(splits.ocean_mask.astype(np.float32)).to(dev).view(1, 1, *cfg.domain.grid_shape)
        doy_t = torch.tensor([float(d_last % 365)], dtype=torch.float32, device=dev)
        topo_t = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_t)
        sst_t = torch.from_numpy(splits.sst_raw[[d_last]]).to(dev)
        pred_cube = model(x_seq, topo_t, ocean_t, sst_t, clim_t.unsqueeze(0), depths_t)["temp_final"][0].cpu().numpy()
        pred_cube = np.where(splits.ocean_mask[None, :, :], pred_cube, np.nan)
    tchp_pred = compute_tchp_kj_cm2(pred_cube, depths_m)
    inv_pred = compute_inversion_intensity(pred_cube, depths_m)
    results["Diagnostics_LastTestDay"] = {
        "max_tchp_kj_cm2": float(np.nanmax(tchp_pred)),
        "bob_max_inversion_c": float(np.nanmax(inv_pred[splits.subbasin_map == 2])),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate STERIC-JEPA vs Baselines on NIO benchmark")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    res = run_benchmark(num_days=args.days, epochs=args.epochs)
    print("\n=== SIH26066 (OceanEmbed) Held-Out Argo Benchmark ===")
    for name, metrics in res.items():
        if name.startswith("Diagnostics"):
            print(f"{name}: {metrics}")
            continue
        crps_s = f" | CRPS={metrics['crps']:.3f}" if "crps" in metrics else ""
        picp_s = f" | PICP90={metrics['picp_90']:.3f}" if "picp_90" in metrics else ""
        print(
            f"{name:28s} | RMSE={metrics['rmse']:.3f} C | BoB_RMSE={metrics['bob_rmse']:.3f} C"
            f" | Bias={metrics['bias']:+.3f} C | r={metrics['r']:.4f}{crps_s}{picp_s}"
        )


if __name__ == "__main__":
    main()
