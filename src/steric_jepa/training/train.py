"""Two-stage training pipeline for STERIC-JEPA (Stage-1 GLORYS + Stage-2 Argo Residual)."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from steric_jepa.calibration.conformal import StratifiedConformalCalibrator
from steric_jepa.config import ProjectConfig
from steric_jepa.data.argo_matching import ArgoCast, pack_casts_for_batch
from steric_jepa.models.steric_jepa import StericJEPA, compute_stage1_loss
from steric_jepa.models.steric_latent import build_fourier_topo_features


@dataclass
class PreparedSplits:
    """Chronologically split surface windows, GLORYS targets, climatology, and Argo casts."""

    x_norm: np.ndarray            # (T, C, H, W)
    sst_raw: np.ndarray           # (T, H, W) gap-filled SST in deg C
    glorys_temp: np.ndarray       # (T, Z, H, W)
    clim_grid: np.ndarray         # (Z, H, W) train-period climatology
    ocean_mask: np.ndarray        # (H, W) bool
    subbasin_map: np.ndarray      # (H, W) int64
    thermosteric_eta: np.ndarray  # (T, H, W)
    halosteric_eta: np.ndarray    # (T, H, W)
    mld_m: np.ndarray             # (T, H, W)
    barrier_flag: np.ndarray      # (T, H, W)
    train_days: np.ndarray
    val_days: np.ndarray
    test_days: np.ndarray
    train_casts: List[ArgoCast]
    val_casts: List[ArgoCast]
    test_casts: List[ArgoCast]
    sss_raw: Optional[np.ndarray] = None
    ssh_raw: Optional[np.ndarray] = None
    channel_mean: Optional[np.ndarray] = None
    channel_std: Optional[np.ndarray] = None
    dates_iso: Optional[List[str]] = None
    data_source: str = "synthetic_nio"


def build_window_batch(
    x_norm: np.ndarray,
    day_indices: np.ndarray,
    window_days: int,
) -> torch.Tensor:
    """Assemble causal [B, T_win, C, H, W] windows ending at each day index."""
    seqs = []
    for d in day_indices:
        start = max(0, int(d) - window_days + 1)
        win = x_norm[start : int(d) + 1]
        if win.shape[0] < window_days:
            pad_n = window_days - win.shape[0]
            pad = np.repeat(win[:1], pad_n, axis=0)
            win = np.concatenate([pad, win], axis=0)
        seqs.append(win)
    return torch.from_numpy(np.stack(seqs, axis=0)).float()


def train_steric_jepa(
    splits: PreparedSplits,
    cfg: ProjectConfig,
    device: Optional[torch.device] = None,
    use_jepa: bool = True,
    use_steric_orth: bool = True,
    use_stage2_argo: bool = True,
    use_amp: bool = False,
    use_cosine_lr: bool = True,
) -> Tuple[StericJEPA, StratifiedConformalCalibrator, Dict[str, List[float]]]:
    """Train Stage-1 STERIC-JEPA + Stage-2 Argo Residual + Stratified Conformal Calibrator."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    dom = cfg.domain
    model = StericJEPA(
        in_channels=splits.x_norm.shape[1],
        num_depths=len(dom.standard_depths_m),
        cfg=cfg.model,
    ).to(dev)

    lats_t = torch.from_numpy(dom.lats).to(dev)
    lons_t = torch.from_numpy(dom.lons).to(dev)
    depths_t = torch.from_numpy(dom.depths_array).to(dev)
    ocean_mask_t = torch.from_numpy(splits.ocean_mask.astype(np.float32)).to(dev).view(1, 1, *dom.grid_shape)
    clim_base = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(dev)

    # --- STAGE 1: JEPA + Continuous Baroclinic Basis on GLORYS12 ---
    opt1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.training.lr,
        weight_decay=1e-4,
    )
    sched1 = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1, T_max=max(1, cfg.training.epochs_stage1), eta_min=cfg.training.lr * 0.1
        )
        if use_cosine_lr and cfg.training.epochs_stage1 > 1
        else None
    )
    amp_enabled = bool(use_amp and dev.type == "cuda")
    scaler1 = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None
    history: Dict[str, List[float]] = {"stage1_loss": [], "stage2_loss": []}
    lam_jepa = cfg.training.lambda_jepa if use_jepa else 0.0
    lam_orth = cfg.training.lambda_orth if use_steric_orth else 0.0

    rng = np.random.default_rng(cfg.training.seed)
    model.train()
    for _epoch in range(cfg.training.epochs_stage1):
        perm = rng.permutation(splits.train_days)
        epoch_losses = []
        for i in range(0, len(perm), cfg.training.batch_size):
            batch_days = perm[i : i + cfg.training.batch_size]
            b_size = len(batch_days)
            x_seq = build_window_batch(splits.x_norm, batch_days, dom.temporal_window_days).to(dev)
            doy_t = torch.tensor(batch_days % 365, dtype=torch.float32, device=dev)
            topo_t = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_mask_t)
            sst_t = torch.from_numpy(splits.sst_raw[batch_days]).to(dev)
            clim_b = clim_base.unsqueeze(0).expand(b_size, -1, -1, -1)
            glorys_b = torch.from_numpy(np.nan_to_num(splits.glorys_temp[batch_days], nan=0.0)).to(dev)

            aux_t = {
                "thermosteric_eta": torch.from_numpy(splits.thermosteric_eta[batch_days]).to(dev),
                "halosteric_eta": torch.from_numpy(splits.halosteric_eta[batch_days]).to(dev),
                "mld_m": torch.from_numpy(splits.mld_m[batch_days]).to(dev),
                "barrier_flag": torch.from_numpy(splits.barrier_flag[batch_days]).to(dev),
            }

            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = model(
                    x_seq, topo_t, ocean_mask_t, sst_t, clim_b, depths_t,
                    glorys_3d=glorys_b, apply_stage2_argo=False,
                )
                loss, _ = compute_stage1_loss(
                    out,
                    glorys_b,
                    ocean_mask_t,
                    depths_t,
                    aux_t,
                    weights=(lam_jepa, lam_orth, cfg.training.lambda_aux_steric, cfg.training.lambda_beta_nll),
                )
            if scaler1 is not None:
                scaler1.scale(loss).backward()
                scaler1.unscale_(opt1)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler1.step(opt1)
                scaler1.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt1.step()
            model.step_ema()
            epoch_losses.append(float(loss.detach()))
            del x_seq, topo_t, sst_t, clim_b, glorys_b, aux_t, out, loss
        if sched1 is not None:
            sched1.step()
        history["stage1_loss"].append(float(np.mean(epoch_losses)))
    gc.collect()

    # --- STAGE 2: Sparse Argo Sim-to-Real Residual Debiasing ---
    if use_stage2_argo and len(splits.train_casts) > 0:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.argo_adapter.parameters():
            p.requires_grad_(True)

        opt2 = torch.optim.AdamW(model.argo_adapter.parameters(), lr=cfg.training.lr * 1.5, weight_decay=1e-4)
        max_pts = max(len(c.depths_m) for c in splits.train_casts)
        day_arr, yx_arr, z_arr, t_obs_arr, _, mask_arr = pack_casts_for_batch(
            splits.train_casts, max_casts=len(splits.train_casts), max_points=max_pts
        )
        unique_days = np.unique(day_arr)

        for _epoch in range(cfg.training.epochs_stage2):
            day_perm = rng.permutation(unique_days)
            ep_loss = []
            for d in day_perm:
                sel = np.where(day_arr == d)[0]
                if len(sel) == 0:
                    continue
                x_seq = build_window_batch(splits.x_norm, np.array([d]), dom.temporal_window_days).to(dev)
                doy_t = torch.tensor([float(d % 365)], dtype=torch.float32, device=dev)
                topo_t = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_mask_t)
                sst_t = torch.from_numpy(splits.sst_raw[[d]]).to(dev)
                clim_b = clim_base.unsqueeze(0)

                cast_day_zero = torch.zeros(len(sel), dtype=torch.long, device=dev)
                cast_yx = torch.from_numpy(yx_arr[sel]).to(dev)
                cast_z = torch.from_numpy(z_arr[sel]).to(dev)
                cast_t = torch.from_numpy(t_obs_arr[sel]).to(dev)
                cast_m = torch.from_numpy(mask_arr[sel]).to(dev) > 0.5

                opt2.zero_grad(set_to_none=True)
                with torch.no_grad():
                    part, _ = model.encode_surface(x_seq, topo_t, ocean_mask_t)
                    iy, ix = cast_yx[:, 0], cast_yx[:, 1]
                    z_pts = part.full[cast_day_zero, :, iy, ix]
                    z_topo_pts = part.z_topo[cast_day_zero, :, iy, ix]
                    sst_pts = sst_t[cast_day_zero, iy, ix]
                    clim_cols = clim_b[cast_day_zero, :, iy, ix]
                    from steric_jepa.models.steric_jepa import _batch_linear_interp_1d
                    clim_pts = _batch_linear_interp_1d(depths_t, clim_cols, cast_z)
                    t_s1, _ = model.decoder.decode_points(
                        z_pts, z_topo_pts, sst_pts, clim_pts, clim_cols[:, 0], cast_z
                    )

                delta = model.argo_adapter.predict_point_residual(z_pts, cast_z)
                t_pred = t_s1 + delta
                loss2 = F.smooth_l1_loss(t_pred[cast_m], cast_t[cast_m])
                loss2.backward()
                opt2.step()
                ep_loss.append(float(loss2.detach()))
                del x_seq, topo_t, sst_t, clim_b, part, delta, t_pred, loss2
            if ep_loss:
                history["stage2_loss"].append(float(np.mean(ep_loss)))

        for p in model.parameters():
            p.requires_grad_(True)

    # --- Fit Depth & Sub-Basin Stratified Conformal Calibrator on Validation Argo ---
    calibrator = StratifiedConformalCalibrator(alpha=cfg.training.conformal_alpha)
    if len(splits.val_casts) > 0:
        p_mean, p_std, obs_t, z_all, sb_all = predict_on_casts(
            model, splits, splits.val_casts, cfg, dev, apply_stage2=use_stage2_argo
        )
        calibrator.fit(p_mean, p_std, obs_t, z_all, sb_all)

    return model, calibrator, history


@torch.no_grad()
def predict_on_casts(
    model: StericJEPA,
    splits: PreparedSplits,
    casts: List[ArgoCast],
    cfg: ProjectConfig,
    device: torch.device,
    apply_stage2: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run continuous-depth STERIC-JEPA inference at exact Argo cast coordinates."""
    model.eval()
    dom = cfg.domain
    lats_t = torch.from_numpy(dom.lats).to(device)
    lons_t = torch.from_numpy(dom.lons).to(device)
    depths_t = torch.from_numpy(dom.depths_array).to(device)
    ocean_mask_t = torch.from_numpy(splits.ocean_mask.astype(np.float32)).to(device).view(1, 1, *dom.grid_shape)
    clim_base = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(device)

    all_mean, all_std, all_obs, all_z, all_sb = [], [], [], [], []
    by_day: Dict[int, List[ArgoCast]] = {}
    for c in casts:
        by_day.setdefault(c.day_idx, []).append(c)

    for d, day_casts in sorted(by_day.items()):
        max_pts = max(len(c.depths_m) for c in day_casts)
        _, yx_arr, z_arr, obs_arr, _, mask_arr = pack_casts_for_batch(day_casts, len(day_casts), max_pts)
        x_seq = build_window_batch(splits.x_norm, np.array([d]), dom.temporal_window_days).to(device)
        doy_t = torch.tensor([float(d % 365)], dtype=torch.float32, device=device)
        topo_t = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_mask_t)
        sst_t = torch.from_numpy(splits.sst_raw[[d]]).to(device)
        clim_b = clim_base.unsqueeze(0)

        cast_day_zero = torch.zeros(len(day_casts), dtype=torch.long, device=device)
        cast_yx = torch.from_numpy(yx_arr).to(device)
        cast_z = torch.from_numpy(z_arr).to(device)

        out = model.forward_argo_points(
            x_seq, topo_t, ocean_mask_t, sst_t, clim_b, depths_t, cast_day_zero, cast_yx, cast_z
        )
        pred_t = out["temp_final"] if apply_stage2 else out["temp_stage1"]
        pred_s = torch.sqrt(out["var_temp"])
        valid = mask_arr > 0.5

        sb_mat = np.repeat(np.array([[c.subbasin_id] for c in day_casts], dtype=np.int64), max_pts, axis=1)
        all_mean.append(pred_t.cpu().numpy()[valid])
        all_std.append(pred_s.cpu().numpy()[valid])
        all_obs.append(obs_arr[valid])
        all_z.append(z_arr[valid])
        all_sb.append(sb_mat[valid])

    return (
        np.concatenate(all_mean),
        np.concatenate(all_std),
        np.concatenate(all_obs),
        np.concatenate(all_z),
        np.concatenate(all_sb),
    )


def save_checkpoint(
    path: str | Path,
    model: StericJEPA,
    calibrator: StratifiedConformalCalibrator,
    cfg: ProjectConfig,
) -> Path:
    """Save STERIC-JEPA weights, conformal calibrator quantiles, and config."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state": model.state_dict(),
        "conformal_alpha": calibrator.alpha,
        "conformal_scales": calibrator.scales,
        "conformal_global_scale": calibrator.global_scale,
        "model_cfg": cfg.model,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    in_channels: int = 19,
    num_depths: int = 15,
    device: Optional[torch.device] = None,
) -> Tuple[StericJEPA, StratifiedConformalCalibrator]:
    """Load saved STERIC-JEPA weights and StratifiedConformalCalibrator."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(path), map_location=dev, weights_only=False)
    model = StericJEPA(
        in_channels=in_channels, num_depths=num_depths, cfg=payload["model_cfg"]
    ).to(dev)
    model.load_state_dict(payload["model_state"])
    model.eval()
    calibrator = StratifiedConformalCalibrator(
        alpha=float(payload["conformal_alpha"]),
        scales=dict(payload["conformal_scales"]),
        global_scale=float(payload["conformal_global_scale"]),
    )
    return model, calibrator
