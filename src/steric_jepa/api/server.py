"""FastAPI server exposing North Indian Ocean STERIC-JEPA fields, transects, and Argo validation."""

from __future__ import annotations

from functools import lru_cache
import gc
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
import urllib.request
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from steric_jepa.config import ModelConfig, ProjectConfig
from steric_jepa.data.real_nio import load_prepared_splits_npz
from steric_jepa.models.steric_latent import build_fourier_topo_features
from steric_jepa.physics.ocean_metrics import (
    compute_gaussian_crps,
    compute_inversion_intensity,
    compute_isotherm_depth,
    compute_picp,
    compute_point_metrics,
    compute_tchp_kj_cm2,
)
from steric_jepa.training.evaluate import prepare_chronological_splits
from steric_jepa.training.train import (
    build_window_batch,
    load_checkpoint,
    predict_on_casts,
    save_checkpoint,
    train_steric_jepa,
)


SUBBASIN_NAMES = {
    0: "Land",
    1: "Arabian Sea",
    2: "Bay of Bengal",
    3: "Equatorial Indian Ocean",
}

app = FastAPI(
    title="OceanEmbed STERIC-JEPA API (SIH26066)",
    description="North Indian Ocean subsurface temperature reconstruction, conformal uncertainty, and INCOIS hazard metrics.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _clean_2d(grid: np.ndarray, decimals: int = 3) -> List[List[float | None]]:
    return [
        [None if not np.isfinite(v) else round(float(v), decimals) for v in row]
        for row in grid
    ]


def _try_download_hf_file(repo_id: str, filename: str, target_path: Path) -> Optional[Path]:
    """Fetch a public Hugging Face Hub file when running outside pytest."""
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("STERIC_JEPA_NO_HF", "0") == "1":
        return None
    if not repo_id or not filename:
        return None
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=8) as resp:
            if resp.status == 200:
                target_path.write_bytes(resp.read())
                return target_path
    except Exception:
        return None
    return None


def _try_download_hf_checkpoint(target_path: Path) -> Optional[Path]:
    """Fetch public Hugging Face checkpoint when running outside pytest."""
    repo_id = os.environ.get("STERIC_JEPA_HF_REPO", "muth45u/oceanembed-steric-jepa").strip()
    filename = os.environ.get("STERIC_JEPA_HF_FILE", "demo_steric_jepa_v2.pt").strip()
    return _try_download_hf_file(repo_id, filename, target_path)


def _try_download_hf_serving_splits(target_path: Path) -> Optional[Path]:
    """Fetch compact serving splits matching the active Hugging Face checkpoint."""
    repo_id = os.environ.get("STERIC_JEPA_HF_REPO", "muth45u/oceanembed-steric-jepa").strip()
    return _try_download_hf_file(repo_id, "serving_splits.npz", target_path)


def _try_load_hf_metrics() -> Optional[Dict[str, Any]]:
    """Fetch benchmark_metrics.json published alongside the Hugging Face checkpoint."""
    repo_id = os.environ.get("STERIC_JEPA_HF_REPO", "muth45u/oceanembed-steric-jepa").strip()
    metrics_cache = Path(tempfile.gettempdir()) / "steric_jepa" / "benchmark_metrics.json"
    fetched = _try_download_hf_file(repo_id, "benchmark_metrics.json", metrics_cache)
    target = fetched if fetched else metrics_cache
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None


@lru_cache(maxsize=1)
def _get_runtime_state() -> Dict[str, Any]:
    """Initialize runtime dataset splits and load saved checkpoint or fast demo weights."""
    cfg = ProjectConfig()
    fast_cfg = ProjectConfig(
        domain=cfg.domain,
        model=ModelConfig(hidden_dim=32, num_basis_modes=8),
        training=type(cfg.training)(epochs_stage1=2, epochs_stage2=1, batch_size=1),
    )
    disable_cache = os.environ.get("STERIC_JEPA_NO_CACHE", "0") == "1"
    splits = None
    if not disable_cache:
        tmp_hf_splits = Path(tempfile.gettempdir()) / "steric_jepa" / "serving_splits.npz"
        hf_splits = _try_download_hf_serving_splits(tmp_hf_splits)
        if hf_splits and hf_splits.exists():
            try:
                splits = load_prepared_splits_npz(hf_splits)
            except Exception:
                splits = None
    if splits is None:
        splits = prepare_chronological_splits(num_days=28, cfg=fast_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    project_root = Path(__file__).resolve().parents[3]
    default_demo_ckpt = project_root / "checkpoints" / "demo_steric_jepa_v2.pt"
    tmp_hf_ckpt = Path(tempfile.gettempdir()) / "steric_jepa" / "demo_steric_jepa_v2.pt"
    ckpt_env = os.environ.get("STERIC_JEPA_CHECKPOINT", "")

    model = None
    calibrator = None
    mode = "live-demo-nio"

    if ckpt_env and Path(ckpt_env).exists():
        model, calibrator = load_checkpoint(
            ckpt_env,
            in_channels=splits.x_norm.shape[1],
            num_depths=len(fast_cfg.domain.standard_depths_m),
            device=device,
        )
        mode = f"checkpoint:{Path(ckpt_env).name}"
    elif not disable_cache and default_demo_ckpt.exists():
        try:
            model, calibrator = load_checkpoint(
                default_demo_ckpt,
                in_channels=splits.x_norm.shape[1],
                num_depths=len(fast_cfg.domain.standard_depths_m),
                device=device,
            )
            mode = f"cached:{default_demo_ckpt.name}"
        except Exception:
            model, calibrator = None, None

    if (model is None or calibrator is None) and not disable_cache:
        hf_ckpt = tmp_hf_ckpt if tmp_hf_ckpt.exists() else _try_download_hf_checkpoint(tmp_hf_ckpt)
        if hf_ckpt and hf_ckpt.exists():
            try:
                model, calibrator = load_checkpoint(
                    hf_ckpt,
                    in_channels=splits.x_norm.shape[1],
                    num_depths=len(fast_cfg.domain.standard_depths_m),
                    device=device,
                )
                mode = f"hf:{os.environ.get('STERIC_JEPA_HF_REPO', 'muth45u/oceanembed-steric-jepa')}"
            except Exception:
                model, calibrator = None, None

    if model is None or calibrator is None:
        model, calibrator, _ = train_steric_jepa(splits, fast_cfg, device=device)
        if not disable_cache:
            try:
                save_checkpoint(default_demo_ckpt, model, calibrator, fast_cfg)
            except OSError:
                pass
        mode = "live-demo-nio"

    gc.collect()
    model.eval()
    kaggle_metrics = _try_load_hf_metrics() if not disable_cache else None
    return {
        "cfg": fast_cfg,
        "splits": splits,
        "model": model,
        "calibrator": calibrator,
        "device": device,
        "mode": mode,
        "kaggle_metrics": kaggle_metrics,
    }


@lru_cache(maxsize=8)
def _reconstruct_day_cube(day_idx: int) -> Dict[str, Any]:
    state = _get_runtime_state()
    cfg: ProjectConfig = state["cfg"]
    splits = state["splits"]
    model = state["model"]
    calibrator = state["calibrator"]
    dev = state["device"]

    if day_idx < 0 or day_idx >= splits.x_norm.shape[0]:
        raise HTTPException(status_code=404, detail=f"day_idx {day_idx} out of range")

    with torch.no_grad():
        x_seq = build_window_batch(splits.x_norm, np.array([day_idx]), cfg.domain.temporal_window_days).to(dev)
        lats_t = torch.from_numpy(cfg.domain.lats).to(dev)
        lons_t = torch.from_numpy(cfg.domain.lons).to(dev)
        depths_t = torch.from_numpy(cfg.domain.depths_array).to(dev)
        ocean_t = torch.from_numpy(splits.ocean_mask.astype(np.float32)).to(dev).view(1, 1, *cfg.domain.grid_shape)
        doy_t = torch.tensor([float(day_idx % 365)], dtype=torch.float32, device=dev)
        topo_t = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_t)
        sst_t = torch.from_numpy(splits.sst_raw[[day_idx]]).to(dev)
        clim_t = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(dev).unsqueeze(0)
        out = model(x_seq, topo_t, ocean_t, sst_t, clim_t, depths_t)

    temp = out["temp_final"][0].cpu().numpy()
    delta_argo = out["delta_argo"][0].cpu().numpy()
    std = np.sqrt(out["var_temp"][0].cpu().numpy())
    depths = cfg.domain.depths_array
    low = np.empty_like(temp)
    high = np.empty_like(temp)
    for zi, z_m in enumerate(depths):
        z_arr = np.full(cfg.domain.grid_shape, float(z_m), dtype=np.float32)
        lo_z, hi_z, _ = calibrator.predict_intervals(temp[zi], std[zi], z_arr, splits.subbasin_map)
        low[zi], high[zi] = lo_z, hi_z

    mask = splits.ocean_mask
    temp = np.where(mask[None, :, :], temp, np.nan)
    delta_argo = np.where(mask[None, :, :], delta_argo, np.nan)
    low = np.where(mask[None, :, :], low, np.nan)
    high = np.where(mask[None, :, :], high, np.nan)
    half_width = (high - low) * 0.5
    glorys = np.where(mask[None, :, :], splits.glorys_temp[day_idx], np.nan)

    thermo_norm = np.linalg.norm(out["z_thermo"][0].cpu().numpy(), axis=0)
    halo_norm = np.linalg.norm(out["z_halo"][0].cpu().numpy(), axis=0)
    ekman_norm = np.linalg.norm(out["z_ekman"][0].cpu().numpy(), axis=0)

    return {
        "temp": temp,
        "low": low,
        "high": high,
        "uncertainty": half_width,
        "argo_delta": delta_argo,
        "glorys": glorys,
        "residual": temp - glorys,
        "tchp": np.where(mask, compute_tchp_kj_cm2(temp, depths), np.nan),
        "d20": np.where(mask, compute_isotherm_depth(temp, depths, 20.0), np.nan),
        "inversion": np.where(mask, compute_inversion_intensity(temp, depths), np.nan),
        "thermo_norm": np.where(mask, thermo_norm, np.nan),
        "halo_norm": np.where(mask, halo_norm, np.nan),
        "ekman_norm": np.where(mask, ekman_norm, np.nan),
        "sst": np.where(mask, splits.sst_raw[day_idx], np.nan),
        "sss": np.where(mask, splits.sss_raw[day_idx], np.nan) if splits.sss_raw is not None else np.full(mask.shape, np.nan),
        "ssh": np.where(mask, splits.ssh_raw[day_idx], np.nan) if splits.ssh_raw is not None else np.full(mask.shape, np.nan),
        "z_full_t": out["z_full"][0].cpu(),
        "z_topo_t": out["z_topo"][0].cpu(),
        "eta_thermo": out["eta_thermo"][0].cpu().numpy(),
        "eta_halo": out["eta_halo"][0].cpu().numpy(),
        "mld_m": out["mld_m"][0].cpu().numpy(),
        "barrier_prob": torch.sigmoid(out["barrier_logit"][0]).cpu().numpy(),
    }


@lru_cache(maxsize=1)
def _compute_benchmark_summary() -> Dict[str, Any]:
    """Compute held-out Argo validation metrics & depth-wise RMSE profile."""
    state = _get_runtime_state()
    cfg: ProjectConfig = state["cfg"]
    splits = state["splits"]
    model = state["model"]
    calibrator = state["calibrator"]
    dev = state["device"]

    all_casts = splits.test_casts if splits.test_casts else splits.val_casts
    p_s1, p_std, obs_t, z_all, sb_all = predict_on_casts(
        model, splits, all_casts, cfg, dev, apply_stage2=False
    )
    p_s2, _, _, _, _ = predict_on_casts(
        model, splits, all_casts, cfg, dev, apply_stage2=True
    )
    low, high, eff_std = calibrator.predict_intervals(p_s2, p_std, z_all, sb_all)

    # Compare against Climatology & GLORYS12 interpolated at exact cast depths
    clim_pts = np.concatenate([
        np.interp(c.depths_m, cfg.domain.depths_array, splits.clim_grid[:, c.lat_idx, c.lon_idx])
        for c in all_casts
    ]).astype(np.float32)
    glorys_pts = np.concatenate([c.glorys_temps_c for c in all_casts]).astype(np.float32)

    m_clim = compute_point_metrics(clim_pts, obs_t)
    m_glorys = compute_point_metrics(glorys_pts, obs_t)
    m_s1 = compute_point_metrics(p_s1, obs_t)
    m_s2 = compute_point_metrics(p_s2, obs_t)
    m_s2["crps"] = compute_gaussian_crps(p_s2, eff_std, obs_t)
    m_s2["picp_90"] = compute_picp(low, high, obs_t)
    m_s2["bob_rmse"] = compute_point_metrics(p_s2[sb_all == 2], obs_t[sb_all == 2])["rmse"]
    m_s2["as_rmse"] = compute_point_metrics(p_s2[sb_all == 1], obs_t[sb_all == 1])["rmse"]

    # Depth-band breakdown (0-50, 50-150, 150-400, 400-1000 m)
    bands = [
        ("0–50 m (Mixed/Barrier)", 0.0, 50.0),
        ("50–150 m (Thermocline)", 50.0, 150.0),
        ("150–400 m (Upper Meso)", 150.0, 400.0),
        ("400–1000 m (Deep)", 400.0, 1005.0),
    ]
    depth_profile = []
    for label, z0, z1 in bands:
        sel = (z_all >= z0) & (z_all < z1)
        if not np.any(sel):
            continue
        depth_profile.append({
            "band": label,
            "climatology_rmse": round(compute_point_metrics(clim_pts[sel], obs_t[sel])["rmse"], 3),
            "glorys_rmse": round(compute_point_metrics(glorys_pts[sel], obs_t[sel])["rmse"], 3),
            "steric_stage1_rmse": round(compute_point_metrics(p_s1[sel], obs_t[sel])["rmse"], 3),
            "steric_full_rmse": round(compute_point_metrics(p_s2[sel], obs_t[sel])["rmse"], 3),
            "count": int(np.sum(sel)),
        })

    state = _get_runtime_state()
    kaggle_metrics = state.get("kaggle_metrics")
    if isinstance(kaggle_metrics, dict) and kaggle_metrics.get("models") and kaggle_metrics.get("depth_bands"):
        return {
            "n_test_casts": int(kaggle_metrics.get("n_test_casts", len(all_casts))),
            "n_obs_points": int(kaggle_metrics.get("n_obs_points", kaggle_metrics.get("n", len(obs_t)))),
            "models": kaggle_metrics["models"],
            "depth_bands": kaggle_metrics["depth_bands"],
            "kaggle_t4_metrics": kaggle_metrics,
        }

    return {
        "n_test_casts": len(all_casts),
        "n_obs_points": int(len(obs_t)),
        "models": [
            {"name": "Climatology", "rmse": round(m_clim["rmse"], 3), "bias": round(m_clim["bias"], 3), "r": round(m_clim["r"], 4)},
            {"name": "GLORYS12 Reanalysis", "rmse": round(m_glorys["rmse"], 3), "bias": round(m_glorys["bias"], 3), "r": round(m_glorys["r"], 4)},
            {"name": "STERIC-JEPA (Stage 1)", "rmse": round(m_s1["rmse"], 3), "bias": round(m_s1["bias"], 3), "r": round(m_s1["r"], 4)},
            {
                "name": "STERIC-JEPA (Full + Argo + Conformal)",
                "rmse": round(m_s2["rmse"], 3),
                "bias": round(m_s2["bias"], 3),
                "r": round(m_s2["r"], 4),
                "crps": round(m_s2["crps"], 3),
                "picp_90": round(m_s2["picp_90"], 3),
                "bob_rmse": round(m_s2["bob_rmse"], 3),
                "as_rmse": round(m_s2["as_rmse"], 3),
            },
        ],
        "depth_bands": depth_profile,
        "kaggle_t4_metrics": kaggle_metrics,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    state = _get_runtime_state()
    splits = state["splits"]
    return {
        "status": "ok",
        "model": "STERIC-JEPA",
        "domain": "5N-30N, 45E-105E",
        "mode": state["mode"],
        "data_source": getattr(splits, "data_source", "synthetic_nio"),
        "kaggle_t4_metrics": state.get("kaggle_metrics"),
    }


@app.get("/meta")
def metadata() -> Dict[str, Any]:
    state = _get_runtime_state()
    cfg: ProjectConfig = state["cfg"]
    splits = state["splits"]
    return {
        "lats": [round(float(v), 2) for v in cfg.domain.lats],
        "lons": [round(float(v), 2) for v in cfg.domain.lons],
        "depths_m": [float(d) for d in cfg.domain.standard_depths_m],
        "num_days": int(splits.x_norm.shape[0]),
        "train_days": splits.train_days.tolist(),
        "val_days": splits.val_days.tolist(),
        "test_days": splits.test_days.tolist(),
        "dates_iso": getattr(splits, "dates_iso", None),
        "data_source": getattr(splits, "data_source", "synthetic_nio"),
        "subbasin_map": splits.subbasin_map.tolist(),
        "ocean_mask": splits.ocean_mask.astype(int).tolist(),
    }


@app.get("/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    return _compute_benchmark_summary()


@app.get("/slice")
def get_depth_slice(
    day_idx: int = Query(..., ge=0),
    depth_idx: int = Query(0, ge=0, le=14),
    layer: str = Query(
        "temp",
        pattern="^(temp|uncertainty|argo_delta|glorys|residual|tchp|d20|inversion|thermo_norm|halo_norm|ekman_norm|sst|sss|ssh)$",
    ),
) -> Dict[str, Any]:
    state = _get_runtime_state()
    splits = state["splits"]
    cube = _reconstruct_day_cube(day_idx)
    if layer in {"temp", "uncertainty", "argo_delta", "glorys", "residual"}:
        grid = cube[layer][depth_idx]
    else:
        grid = cube[layer]

    valid = grid[np.isfinite(grid)]
    vmin = round(float(np.min(valid)), 3) if valid.size else 0.0
    vmax = round(float(np.max(valid)), 3) if valid.size else 1.0

    # Argo float markers observed on or within +/- 1 day
    all_casts = splits.train_casts + splits.val_casts + splits.test_casts
    markers = [
        {
            "lat": round(c.lat, 2),
            "lon": round(c.lon, 2),
            "day_idx": c.day_idx,
            "subbasin": SUBBASIN_NAMES.get(c.subbasin_id, "Ocean"),
            "n_pts": len(c.depths_m),
        }
        for c in all_casts
        if abs(c.day_idx - day_idx) <= 1
    ]

    return {
        "day_idx": day_idx,
        "depth_idx": depth_idx,
        "layer": layer,
        "vmin": vmin,
        "vmax": vmax,
        "grid": _clean_2d(grid, decimals=3),
        "argo_markers": markers,
    }


@app.get("/transect")
def get_transect(
    day_idx: int = Query(..., ge=0),
    axis: str = Query("lat", pattern="^(lat|lon)$"),
    coord: float = Query(15.0),
) -> Dict[str, Any]:
    """Return vertical depth cross-section along fixed latitude (zonal) or longitude (meridional)."""
    state = _get_runtime_state()
    cfg: ProjectConfig = state["cfg"]
    cube = _reconstruct_day_cube(day_idx)

    if axis == "lat":
        idx = int(np.argmin(np.abs(cfg.domain.lats - coord)))
        fixed_val = float(cfg.domain.lats[idx])
        coords = [round(float(v), 2) for v in cfg.domain.lons]
        temp_slice = cube["temp"][:, idx, :]
        unc_slice = cube["uncertainty"][:, idx, :]
        delta_slice = cube["argo_delta"][:, idx, :]
    else:
        idx = int(np.argmin(np.abs(cfg.domain.lons - coord)))
        fixed_val = float(cfg.domain.lons[idx])
        coords = [round(float(v), 2) for v in cfg.domain.lats]
        temp_slice = cube["temp"][:, :, idx]
        unc_slice = cube["uncertainty"][:, :, idx]
        delta_slice = cube["argo_delta"][:, :, idx]

    return {
        "day_idx": day_idx,
        "axis": axis,
        "fixed_coord": round(fixed_val, 2),
        "coords": coords,
        "depths_m": [float(d) for d in cfg.domain.standard_depths_m],
        "temp_matrix": _clean_2d(temp_slice, decimals=3),
        "uncertainty_matrix": _clean_2d(unc_slice, decimals=3),
        "argo_delta_matrix": _clean_2d(delta_slice, decimals=3),
    }


@app.get("/profile")
def get_vertical_profile(
    day_idx: int = Query(..., ge=0),
    lat: float = Query(..., ge=5.0, le=30.0),
    lon: float = Query(..., ge=45.0, le=105.0),
) -> Dict[str, Any]:
    state = _get_runtime_state()
    cfg: ProjectConfig = state["cfg"]
    splits = state["splits"]
    model = state["model"]
    calibrator = state["calibrator"]
    dev = state["device"]

    iy = int(np.argmin(np.abs(cfg.domain.lats - lat)))
    ix = int(np.argmin(np.abs(cfg.domain.lons - lon)))
    if not splits.ocean_mask[iy, ix]:
        raise HTTPException(status_code=400, detail="Selected coordinate is on land mask")

    cube = _reconstruct_day_cube(day_idx)
    sb_id = int(splits.subbasin_map[iy, ix])
    glorys_col = splits.glorys_temp[day_idx, :, iy, ix]
    clim_col = splits.clim_grid[:, iy, ix]

    # High-resolution 50-point continuous vertical profile via neural vertical basis!
    dense_depths = np.linspace(0.0, 1000.0, 50, dtype=np.float32)
    with torch.no_grad():
        z_pt = cube["z_full_t"][:, iy, ix].unsqueeze(0).to(dev)
        z_topo_pt = cube["z_topo_t"][:, iy, ix].unsqueeze(0).to(dev)
        sst_pt = torch.tensor([float(splits.sst_raw[day_idx, iy, ix])], dtype=torch.float32, device=dev)
        clim_dense = np.interp(dense_depths, cfg.domain.depths_array, clim_col).astype(np.float32)
        clim_dense_t = torch.from_numpy(clim_dense).unsqueeze(0).to(dev)
        clim_surf_t = torch.tensor([float(clim_col[0])], dtype=torch.float32, device=dev)
        z_dense_t = torch.from_numpy(dense_depths).unsqueeze(0).to(dev)

        t_s1_d, var_d = model.decoder.decode_points(z_pt, z_topo_pt, sst_pt, clim_dense_t, clim_surf_t, z_dense_t)
        delta_d = model.argo_adapter.predict_point_residual(z_pt, z_dense_t)
        mean_d = (t_s1_d + delta_d)[0].cpu().numpy()
        std_d = torch.sqrt(var_d)[0].cpu().numpy()
        sb_arr = np.full(len(dense_depths), sb_id, dtype=np.int64)
        low_d, high_d, _ = calibrator.predict_intervals(mean_d, std_d, dense_depths, sb_arr)

    # Nearest observed Argo float profile within +/- 3 days
    all_casts = splits.train_casts + splits.val_casts + splits.test_casts
    near_casts = [c for c in all_casts if abs(c.day_idx - day_idx) <= 3]
    nearest_argo: Optional[Dict[str, Any]] = None
    if near_casts:
        best = min(near_casts, key=lambda c: (c.lat - cfg.domain.lats[iy]) ** 2 + (c.lon - cfg.domain.lons[ix]) ** 2)
        dist_deg = float(np.hypot(best.lat - cfg.domain.lats[iy], best.lon - cfg.domain.lons[ix]))
        nearest_argo = {
            "lat": round(best.lat, 2),
            "lon": round(best.lon, 2),
            "day_idx": best.day_idx,
            "distance_deg": round(dist_deg, 2),
            "depths_m": [round(float(v), 1) for v in best.depths_m],
            "temps_c": [round(float(v), 3) for v in best.temps_c],
        }

    return {
        "lat": float(cfg.domain.lats[iy]),
        "lon": float(cfg.domain.lons[ix]),
        "subbasin": SUBBASIN_NAMES.get(sb_id, "Ocean"),
        "depths_m": [float(d) for d in cfg.domain.standard_depths_m],
        "pred_temp_c": [round(float(v), 3) for v in cube["temp"][:, iy, ix]],
        "low_90_c": [round(float(v), 3) for v in cube["low"][:, iy, ix]],
        "high_90_c": [round(float(v), 3) for v in cube["high"][:, iy, ix]],
        "glorys_temp_c": [round(float(v), 3) for v in glorys_col],
        "clim_temp_c": [round(float(v), 3) for v in clim_col],
        "continuous_profile": {
            "depths_m": [round(float(v), 1) for v in dense_depths],
            "pred_temp_c": [round(float(v), 3) for v in mean_d],
            "low_90_c": [round(float(v), 3) for v in low_d],
            "high_90_c": [round(float(v), 3) for v in high_d],
        },
        "nearest_argo": nearest_argo,
        "surface": {
            "sst_c": round(float(cube["sst"][iy, ix]), 2),
            "sss_psu": round(float(cube["sss"][iy, ix]), 2) if np.isfinite(cube["sss"][iy, ix]) else None,
            "ssh_m": round(float(cube["ssh"][iy, ix]), 3) if np.isfinite(cube["ssh"][iy, ix]) else None,
        },
        "diagnostics": {
            "tchp_kj_cm2": round(float(cube["tchp"][iy, ix]), 2),
            "d20_m": round(float(cube["d20"][iy, ix]), 1),
            "bob_inversion_c": round(float(cube["inversion"][iy, ix]), 3),
            "eta_thermo": round(float(cube["eta_thermo"][iy, ix]), 4),
            "eta_halo": round(float(cube["eta_halo"][iy, ix]), 4),
            "mld_m": round(float(cube["mld_m"][iy, ix]), 1),
            "barrier_prob": round(float(cube["barrier_prob"][iy, ix]), 3),
        },
        "latent_energy": {
            "thermo": round(float(cube["thermo_norm"][iy, ix]), 3),
            "halo": round(float(cube["halo_norm"][iy, ix]), 3),
            "ekman": round(float(cube["ekman_norm"][iy, ix]), 3),
        },
    }


@app.get("/simulate")
def simulate_counterfactual(
    day_idx: int = Query(..., ge=0),
    lat: float = Query(..., ge=5.0, le=30.0),
    lon: float = Query(..., ge=45.0, le=105.0),
    delta_sst: float = Query(0.0, ge=-4.0, le=4.0),
    delta_sss: float = Query(0.0, ge=-4.0, le=4.0),
    delta_wind: float = Query(0.0, ge=-15.0, le=25.0),
) -> Dict[str, Any]:
    """Causal counterfactual: perturb SST/SSS/Wind over recent days and inspect 0-1000m steric response."""
    state = _get_runtime_state()
    cfg: ProjectConfig = state["cfg"]
    splits = state["splits"]
    model = state["model"]
    dev = state["device"]

    if day_idx < 0 or day_idx >= splits.x_norm.shape[0]:
        raise HTTPException(status_code=404, detail=f"day_idx {day_idx} out of range")

    iy = int(np.argmin(np.abs(cfg.domain.lats - lat)))
    ix = int(np.argmin(np.abs(cfg.domain.lons - lon)))
    if not splits.ocean_mask[iy, ix]:
        raise HTTPException(status_code=400, detail="Selected coordinate is on land mask")

    cube = _reconstruct_day_cube(day_idx)
    depths = cfg.domain.depths_array
    dense_depths = np.linspace(0.0, 1000.0, 50, dtype=np.float32)

    lat2d, lon2d = np.meshgrid(cfg.domain.lats, cfg.domain.lons, indexing="ij")
    dist2 = (lat2d - cfg.domain.lats[iy]) ** 2 + (lon2d - cfg.domain.lons[ix]) ** 2
    plume = np.exp(-dist2 / (2.0 * (2.0 ** 2))) * splits.ocean_mask.astype(np.float32)
    plume_t = torch.from_numpy(plume).to(dev)

    c_std = getattr(splits, "channel_std", None)
    sst_sd = max(float(c_std[0]), 0.25) if c_std is not None and len(c_std) > 0 else 1.5
    sss_sd = max(float(c_std[1]), 0.20) if c_std is not None and len(c_std) > 1 else 1.0
    wind_sd = max(float(c_std[5]), 0.5) if c_std is not None and len(c_std) > 5 else 3.5

    x_seq = build_window_batch(splits.x_norm, np.array([day_idx]), cfg.domain.temporal_window_days).to(dev)
    t_win = x_seq.shape[1]
    lag_weights = torch.tensor(
        [float(np.exp(-(t_win - 1 - ti) / 3.0)) for ti in range(t_win)],
        dtype=torch.float32,
        device=dev,
    ).view(1, t_win, 1, 1)
    spatial_mask = lag_weights * plume_t.view(1, 1, *cfg.domain.grid_shape)

    # Channel mapping from harmonize.py: 0=sst, 1=sss, 5=u_wind, 6=v_wind, 9=ekman_w, 10=grad_sss, 11=wind_power
    if delta_sst != 0.0:
        x_seq[:, :, 0] = x_seq[:, :, 0] + (delta_sst / sst_sd) * spatial_mask
    if delta_sss != 0.0:
        x_seq[:, :, 1] = x_seq[:, :, 1] + (delta_sss / sss_sd) * spatial_mask
        x_seq[:, :, 10] = x_seq[:, :, 10] + (abs(delta_sss) * 0.45) * spatial_mask
    if delta_wind != 0.0:
        x_seq[:, :, 5] = x_seq[:, :, 5] + (delta_wind / (wind_sd * 1.414)) * spatial_mask
        x_seq[:, :, 6] = x_seq[:, :, 6] + (delta_wind / (wind_sd * 1.414)) * spatial_mask
        x_seq[:, :, 9] = x_seq[:, :, 9] + (delta_wind * 0.08) * spatial_mask
        x_seq[:, :, 11] = x_seq[:, :, 11] + (delta_wind * 0.12) * spatial_mask

    lats_t = torch.from_numpy(cfg.domain.lats).to(dev)
    lons_t = torch.from_numpy(cfg.domain.lons).to(dev)
    depths_t = torch.from_numpy(depths).to(dev)
    ocean_t = torch.from_numpy(splits.ocean_mask.astype(np.float32)).to(dev).view(1, 1, *cfg.domain.grid_shape)
    doy_t = torch.tensor([float(day_idx % 365)], dtype=torch.float32, device=dev)
    topo_t = build_fourier_topo_features(lats_t, lons_t, doy_t, ocean_t)
    sst_t = torch.from_numpy(splits.sst_raw[[day_idx]]).to(dev) + float(delta_sst) * plume_t.unsqueeze(0)
    clim_t = torch.from_numpy(np.nan_to_num(splits.clim_grid, nan=0.0)).to(dev).unsqueeze(0)
    clim_col = splits.clim_grid[:, iy, ix]

    with torch.no_grad():
        out_p = model(x_seq, topo_t, ocean_t, sst_t, clim_t, depths_t)
        z_pt_p = out_p["z_full"][0, :, iy, ix].unsqueeze(0)
        z_topo_p = out_p["z_topo"][0, :, iy, ix].unsqueeze(0)
        sst_pt_p = sst_t[:, iy, ix]
        clim_dense = np.interp(dense_depths, depths, clim_col).astype(np.float32)
        clim_dense_t = torch.from_numpy(clim_dense).unsqueeze(0).to(dev)
        clim_surf_t = torch.tensor([float(clim_col[0])], dtype=torch.float32, device=dev)
        z_dense_t = torch.from_numpy(dense_depths).unsqueeze(0).to(dev)

        t_s1_d, _ = model.decoder.decode_points(z_pt_p, z_topo_p, sst_pt_p, clim_dense_t, clim_surf_t, z_dense_t)
        delta_d = model.argo_adapter.predict_point_residual(z_pt_p, z_dense_t)
        pert_dense = (t_s1_d + delta_d)[0].cpu().numpy()

    pert_15 = out_p["temp_final"][0, :, iy, ix].cpu().numpy()
    base_15 = cube["temp"][:, iy, ix]

    tchp_base = float(cube["tchp"][iy, ix])
    tchp_pert = float(compute_tchp_kj_cm2(pert_15[:, None, None], depths)[0, 0])
    d20_base = float(cube["d20"][iy, ix])
    d20_pert = float(compute_isotherm_depth(pert_15[:, None, None], depths, 20.0)[0, 0])
    inv_base = float(cube["inversion"][iy, ix])
    inv_pert = float(compute_inversion_intensity(pert_15[:, None, None], depths)[0, 0])
    bar_base = float(cube["barrier_prob"][iy, ix])
    bar_pert = float(torch.sigmoid(out_p["barrier_logit"][0, iy, ix]).item())

    thermo_p = float(torch.linalg.norm(out_p["z_thermo"][0, :, iy, ix]).item())
    halo_p = float(torch.linalg.norm(out_p["z_halo"][0, :, iy, ix]).item())
    ekman_p = float(torch.linalg.norm(out_p["z_ekman"][0, :, iy, ix]).item())

    return {
        "lat": float(cfg.domain.lats[iy]),
        "lon": float(cfg.domain.lons[ix]),
        "depths_m": [round(float(v), 1) for v in dense_depths],
        "perturbed_temp_c": [round(float(v), 3) for v in pert_dense],
        "delta_temp_15_c": [round(float(p - b), 3) for p, b in zip(pert_15, base_15)],
        "deltas": {
            "tchp_kj_cm2": round(tchp_pert - tchp_base, 2),
            "d20_m": round(d20_pert - d20_base, 1),
            "bob_inversion_c": round(inv_pert - inv_base, 3),
            "barrier_prob": round(bar_pert - bar_base, 3),
        },
        "latent_delta": {
            "thermo": round(thermo_p - float(cube["thermo_norm"][iy, ix]), 3),
            "halo": round(halo_p - float(cube["halo_norm"][iy, ix]), 3),
            "ekman": round(ekman_p - float(cube["ekman_norm"][iy, ix]), 3),
        },
    }
