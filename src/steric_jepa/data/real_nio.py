"""Real NetCDF ingestion & NPZ cache roundtrip for PreparedSplits (CMEMS + Earthdata + Argo)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import xarray as xr

from steric_jepa.config import ProjectConfig, compute_nio_subbasins
from steric_jepa.data.argo_matching import (
    ArgoCast,
    collocate_lat_lon,
    sample_profile_at_continuous_depths,
)
from steric_jepa.data.harmonize import (
    harmonize_daily_cube,
    interpolate_vertical_to_standard_depths,
    regrid_field_to_nio,
)
from steric_jepa.training.train import PreparedSplits


def _pack_casts(casts: List[ArgoCast]) -> Dict[str, np.ndarray]:
    if not casts:
        return {
            "day": np.zeros(0, dtype=np.int32),
            "lat_idx": np.zeros(0, dtype=np.int32),
            "lon_idx": np.zeros(0, dtype=np.int32),
            "lat": np.zeros(0, dtype=np.float32),
            "lon": np.zeros(0, dtype=np.float32),
            "subbasin": np.zeros(0, dtype=np.int32),
            "ptr": np.zeros(1, dtype=np.int64),
            "depths": np.zeros(0, dtype=np.float32),
            "temps": np.zeros(0, dtype=np.float32),
            "glorys": np.zeros(0, dtype=np.float32),
        }
    ptr = [0]
    depths, temps, glorys = [], [], []
    for c in casts:
        depths.append(np.asarray(c.depths_m, dtype=np.float32))
        temps.append(np.asarray(c.temps_c, dtype=np.float32))
        glorys.append(np.asarray(c.glorys_temps_c, dtype=np.float32))
        ptr.append(ptr[-1] + len(c.depths_m))
    return {
        "day": np.array([c.day_idx for c in casts], dtype=np.int32),
        "lat_idx": np.array([c.lat_idx for c in casts], dtype=np.int32),
        "lon_idx": np.array([c.lon_idx for c in casts], dtype=np.int32),
        "lat": np.array([c.lat for c in casts], dtype=np.float32),
        "lon": np.array([c.lon for c in casts], dtype=np.float32),
        "subbasin": np.array([c.subbasin_id for c in casts], dtype=np.int32),
        "ptr": np.array(ptr, dtype=np.int64),
        "depths": np.concatenate(depths),
        "temps": np.concatenate(temps),
        "glorys": np.concatenate(glorys),
    }


def _unpack_casts(data: np.lib.npyio.NpzFile, prefix: str) -> List[ArgoCast]:
    key = f"{prefix}_day"
    if key not in data:
        return []
    days = data[f"{prefix}_day"]
    lat_idx = data[f"{prefix}_lat_idx"]
    lon_idx = data[f"{prefix}_lon_idx"]
    lats = data[f"{prefix}_lat"]
    lons = data[f"{prefix}_lon"]
    sbs = data[f"{prefix}_subbasin"]
    ptr = data[f"{prefix}_ptr"]
    depths = data[f"{prefix}_depths"]
    temps = data[f"{prefix}_temps"]
    glorys = data[f"{prefix}_glorys"]

    out: List[ArgoCast] = []
    for i in range(len(days)):
        s, e = int(ptr[i]), int(ptr[i + 1])
        out.append(
            ArgoCast(
                day_idx=int(days[i]),
                lat_idx=int(lat_idx[i]),
                lon_idx=int(lon_idx[i]),
                lat=float(lats[i]),
                lon=float(lons[i]),
                depths_m=depths[s:e].astype(np.float32),
                temps_c=temps[s:e].astype(np.float32),
                glorys_temps_c=glorys[s:e].astype(np.float32),
                subbasin_id=int(sbs[i]),
            )
        )
    return out


def save_prepared_splits_npz(splits: PreparedSplits, path: str | Path) -> Path:
    """Persist full PreparedSplits (gridded cubes + packed Argo casts) into compressed NPZ."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "x_norm": splits.x_norm,
        "sst_raw": splits.sst_raw,
        "glorys_temp": splits.glorys_temp,
        "clim_grid": splits.clim_grid,
        "ocean_mask": splits.ocean_mask,
        "subbasin_map": splits.subbasin_map,
        "thermosteric_eta": splits.thermosteric_eta,
        "halosteric_eta": splits.halosteric_eta,
        "mld_m": splits.mld_m,
        "barrier_flag": splits.barrier_flag,
        "train_days": splits.train_days,
        "val_days": splits.val_days,
        "test_days": splits.test_days,
    }
    if splits.sss_raw is not None:
        payload["sss_raw"] = splits.sss_raw
    if splits.ssh_raw is not None:
        payload["ssh_raw"] = splits.ssh_raw
    for prefix, casts in [
        ("train_casts", splits.train_casts),
        ("val_casts", splits.val_casts),
        ("test_casts", splits.test_casts),
    ]:
        for k, v in _pack_casts(casts).items():
            payload[f"{prefix}_{k}"] = v
    np.savez_compressed(out, **payload)
    return out


def load_prepared_splits_npz(path: str | Path) -> PreparedSplits:
    """Load PreparedSplits cleanly from a cached NPZ archive."""
    with np.load(Path(path), allow_pickle=False) as d:
        return PreparedSplits(
            x_norm=d["x_norm"].astype(np.float32),
            sst_raw=d["sst_raw"].astype(np.float32),
            glorys_temp=d["glorys_temp"].astype(np.float32),
            clim_grid=d["clim_grid"].astype(np.float32),
            ocean_mask=d["ocean_mask"].astype(bool),
            subbasin_map=d["subbasin_map"].astype(np.int64),
            thermosteric_eta=d["thermosteric_eta"].astype(np.float32),
            halosteric_eta=d["halosteric_eta"].astype(np.float32),
            mld_m=d["mld_m"].astype(np.float32),
            barrier_flag=d["barrier_flag"].astype(np.float32),
            train_days=d["train_days"].astype(np.int64),
            val_days=d["val_days"].astype(np.int64),
            test_days=d["test_days"].astype(np.int64),
            train_casts=_unpack_casts(d, "train_casts"),
            val_casts=_unpack_casts(d, "val_casts"),
            test_casts=_unpack_casts(d, "test_casts"),
            sss_raw=d["sss_raw"].astype(np.float32) if "sss_raw" in d else None,
            ssh_raw=d["ssh_raw"].astype(np.float32) if "ssh_raw" in d else None,
        )


def _find_coord(ds: xr.Dataset, candidates: Iterable[str]) -> str:
    for c in candidates:
        if c in ds.coords or c in ds.dims:
            return c
    raise KeyError(f"None of {list(candidates)} found in dataset coords {list(ds.coords)}")


def _find_var(ds: xr.Dataset, candidates: Iterable[str]) -> str:
    for v in candidates:
        if v in ds.data_vars:
            return v
    raise KeyError(f"None of {list(candidates)} found in dataset vars {list(ds.data_vars)}")


def _find_matching_file(raw_dir: Path, patterns: Iterable[str]) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(raw_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def _regrid_daily_stack(
    da: xr.DataArray,
    lat_name: str,
    lon_name: str,
    time_name: str,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    res_deg: float,
    depth_name: Optional[str] = None,
    target_depths: Optional[np.ndarray] = None,
) -> np.ndarray:
    src_lats = da[lat_name].values
    src_lons = da[lon_name].values
    src_res = float(np.median(np.abs(np.diff(np.sort(src_lats))))) if len(src_lats) > 1 else res_deg
    method = "conservative_block" if src_res < 0.7 * res_deg else "bilinear"

    n_days = da.sizes[time_name]
    if depth_name and target_depths is not None:
        src_depths = da[depth_name].values
        out = np.full((n_days, len(target_depths), len(target_lats), len(target_lons)), np.nan, dtype=np.float32)
        for t in range(n_days):
            slab = da.isel({time_name: t}).transpose(depth_name, lat_name, lon_name).values
            horz = regrid_field_to_nio(slab, src_lats, src_lons, target_lats, target_lons, method=method, res_deg=res_deg)
            out[t] = interpolate_vertical_to_standard_depths(horz, src_depths, target_depths)
        return out

    out = np.full((n_days, len(target_lats), len(target_lons)), np.nan, dtype=np.float32)
    for t in range(n_days):
        slab = da.isel({time_name: t}).transpose(lat_name, lon_name).values
        out[t] = regrid_field_to_nio(slab, src_lats, src_lons, target_lats, target_lons, method=method, res_deg=res_deg)
    return out


def _parse_argo_nc(
    argo_path: Optional[Path],
    glorys_temp: np.ndarray,
    ocean_mask: np.ndarray,
    subbasin_map: np.ndarray,
    dates: np.ndarray,
    cfg: ProjectConfig,
) -> List[ArgoCast]:
    if argo_path is None or not argo_path.exists():
        return []
    dom = cfg.domain
    ds = xr.open_dataset(argo_path)
    try:
        temp_var = _find_var(ds, ["TEMP", "TEMP_ADJUSTED", "temp"])
        pres_var = _find_var(ds, ["PRES", "DEPH", "PRES_ADJUSTED", "depth"])
        lat_var = next(c for c in ["LATITUDE", "latitude", "lat"] if c in ds or c in ds.coords)
        lon_var = next(c for c in ["LONGITUDE", "longitude", "lon"] if c in ds or c in ds.coords)
        time_var = next(c for c in ["TIME", "time", "JULD"] if c in ds or c in ds.coords)

        lats = np.asarray(ds[lat_var].values, dtype=np.float64)
        lons = np.asarray(ds[lon_var].values, dtype=np.float64)
        times = np.asarray(ds[time_var].values).astype("datetime64[D]")
        temps = np.asarray(ds[temp_var].values, dtype=np.float32)
        pres = np.asarray(ds[pres_var].values, dtype=np.float32)
    finally:
        ds.close()

    base_dates = dates.astype("datetime64[D]")
    casts: List[ArgoCast] = []
    # Handle 1D point-stream (argopy N_POINTS) vs 2D (N_PROF, N_LEVELS)
    if temps.ndim == 1:
        order = np.lexsort((pres, lons, lats, times))
        cur_key: Optional[Tuple[int, float, float]] = None
        buf_z: List[float] = []
        buf_t: List[float] = []

        def _flush(key_tuple: Tuple[int, float, float], zs: List[float], ts: List[float]) -> None:
            d_idx, la, lo = key_tuple
            if len(zs) < 3:
                return
            iy, ix = collocate_lat_lon(la, lo, dom)
            if not ocean_mask[iy, ix]:
                return
            z_arr = np.array(zs, dtype=np.float32)
            t_arr = np.array(ts, dtype=np.float32)
            g_col = sample_profile_at_continuous_depths(glorys_temp[d_idx, :, iy, ix], dom.depths_array, z_arr)
            if np.all(np.isfinite(g_col)):
                casts.append(
                    ArgoCast(
                        day_idx=d_idx,
                        lat_idx=iy,
                        lon_idx=ix,
                        lat=la,
                        lon=lo,
                        depths_m=z_arr,
                        temps_c=t_arr,
                        glorys_temps_c=g_col,
                        subbasin_id=int(subbasin_map[iy, ix]),
                    )
                )

        for idx in order:
            z_v, t_v = float(pres[idx]), float(temps[idx])
            if not (np.isfinite(z_v) and np.isfinite(t_v) and 0.0 <= z_v <= 1000.0):
                continue
            d_match = np.where(base_dates == times[idx])[0]
            if len(d_match) == 0:
                continue
            key_t = (int(d_match[0]), round(float(lats[idx]), 3), round(float(lons[idx]), 3))
            if cur_key is not None and key_t != cur_key:
                _flush(cur_key, buf_z, buf_t)
                buf_z, buf_t = [], []
            cur_key = key_t
            buf_z.append(z_v)
            buf_t.append(t_v)
        if cur_key is not None:
            _flush(cur_key, buf_z, buf_t)
        return casts

    for i in range(temps.shape[0]):
        d_match = np.where(base_dates == times[i])[0]
        if len(d_match) == 0:
            continue
        d_idx = int(d_match[0])
        la, lo = float(lats[i]), float(lons[i])
        iy, ix = collocate_lat_lon(la, lo, dom)
        if not ocean_mask[iy, ix]:
            continue
        valid = np.isfinite(temps[i]) & np.isfinite(pres[i]) & (pres[i] >= 0.0) & (pres[i] <= 1000.0)
        if int(np.sum(valid)) < 3:
            continue
        z_arr = pres[i, valid].astype(np.float32)
        t_arr = temps[i, valid].astype(np.float32)
        ord_z = np.argsort(z_arr)
        z_arr, t_arr = z_arr[ord_z], t_arr[ord_z]
        g_col = sample_profile_at_continuous_depths(glorys_temp[d_idx, :, iy, ix], dom.depths_array, z_arr)
        if np.all(np.isfinite(g_col)):
            casts.append(
                ArgoCast(
                    day_idx=d_idx,
                    lat_idx=iy,
                    lon_idx=ix,
                    lat=la,
                    lon=lo,
                    depths_m=z_arr,
                    temps_c=t_arr,
                    glorys_temps_c=g_col,
                    subbasin_id=int(subbasin_map[iy, ix]),
                )
            )
    return casts


def build_real_nio_splits(
    raw_dir: str | Path,
    cfg: ProjectConfig | None = None,
) -> PreparedSplits:
    """Harmonize real CMEMS/Earthdata/Argo NetCDFs into leakage-free PreparedSplits."""
    conf = cfg or ProjectConfig()
    dom = conf.domain
    root = Path(raw_dir)

    glorys_p = _find_matching_file(root, ["glorys12*.nc", "*glorys*.nc"])
    sst_p = _find_matching_file(root, ["sst_ostia*.nc", "*sst*.nc"])
    sss_p = _find_matching_file(root, ["sss_multiobs*.nc", "*sss*.nc"])
    ssh_p = _find_matching_file(root, ["ssh_duacs*.nc", "*ssh*.nc"])
    argo_p = _find_matching_file(root, ["argo*.nc"])

    if not glorys_p or not sst_p:
        raise FileNotFoundError(
            f"Missing required NetCDFs in {root}. Expected glorys12*.nc and sst_ostia*.nc."
        )

    with xr.open_dataset(glorys_p) as ds_g:
        t_g = _find_coord(ds_g, ["time", "TIME"])
        lat_g = _find_coord(ds_g, ["latitude", "lat"])
        lon_g = _find_coord(ds_g, ["longitude", "lon"])
        dep_g = _find_coord(ds_g, ["depth", "lev", "z"])
        dates = np.asarray(ds_g[t_g].values)
        th_var = _find_var(ds_g, ["thetao", "temp", "votemper"])
        glorys_temp = _regrid_daily_stack(
            ds_g[th_var], lat_g, lon_g, t_g, dom.lats, dom.lons, dom.resolution_deg, dep_g, dom.depths_array
        )
        if "so" in ds_g:
            glorys_sal = _regrid_daily_stack(
                ds_g["so"], lat_g, lon_g, t_g, dom.lats, dom.lons, dom.resolution_deg, dep_g, dom.depths_array
            )
        else:
            glorys_sal = np.full_like(glorys_temp, 34.5)
        if "uo" in ds_g and "vo" in ds_g:
            u_curr = _regrid_daily_stack(
                ds_g["uo"].isel({dep_g: 0}), lat_g, lon_g, t_g, dom.lats, dom.lons, dom.resolution_deg
            )
            v_curr = _regrid_daily_stack(
                ds_g["vo"].isel({dep_g: 0}), lat_g, lon_g, t_g, dom.lats, dom.lons, dom.resolution_deg
            )
        else:
            u_curr = np.zeros((glorys_temp.shape[0], *dom.grid_shape), dtype=np.float32)
            v_curr = np.zeros_like(u_curr)

    with xr.open_dataset(sst_p) as ds_sst:
        t_s = _find_coord(ds_sst, ["time", "TIME"])
        lat_s = _find_coord(ds_sst, ["latitude", "lat"])
        lon_s = _find_coord(ds_sst, ["longitude", "lon"])
        v_s = _find_var(ds_sst, ["analysed_sst", "sst", "SST"])
        sst = _regrid_daily_stack(ds_sst[v_s], lat_s, lon_s, t_s, dom.lats, dom.lons, dom.resolution_deg)
        if np.nanmean(sst) > 150.0:
            sst = (sst - 273.15).astype(np.float32)

    if sss_p:
        with xr.open_dataset(sss_p) as ds_sss:
            t_sa = _find_coord(ds_sss, ["time", "TIME"])
            lat_sa = _find_coord(ds_sss, ["latitude", "lat"])
            lon_sa = _find_coord(ds_sss, ["longitude", "lon"])
            v_sa = _find_var(ds_sss, ["sos", "sss", "SSS"])
            sss = _regrid_daily_stack(ds_sss[v_sa], lat_sa, lon_sa, t_sa, dom.lats, dom.lons, dom.resolution_deg)
    else:
        sss = glorys_sal[:, 0].copy()

    if ssh_p:
        with xr.open_dataset(ssh_p) as ds_ssh:
            t_sh = _find_coord(ds_ssh, ["time", "TIME"])
            lat_sh = _find_coord(ds_ssh, ["latitude", "lat"])
            lon_sh = _find_coord(ds_ssh, ["longitude", "lon"])
            v_sh = _find_var(ds_ssh, ["adt", "sla", "zos", "ssh"])
            ssh = _regrid_daily_stack(ds_ssh[v_sh], lat_sh, lon_sh, t_sh, dom.lats, dom.lons, dom.resolution_deg)
    else:
        ssh = np.zeros_like(sst)

    # Align temporal length cleanly across datasets
    num_days = min(glorys_temp.shape[0], sst.shape[0], sss.shape[0], ssh.shape[0])
    glorys_temp = glorys_temp[:num_days]
    glorys_sal = glorys_sal[:num_days]
    sst = sst[:num_days]
    sss = sss[:num_days]
    ssh = ssh[:num_days]
    u_curr = u_curr[:num_days]
    v_curr = v_curr[:num_days]
    dates = dates[:num_days]

    # Optional winds from CCMP directory or climatological monsoon fallback
    u_wind = np.zeros_like(sst)
    v_wind = np.zeros_like(sst)
    winds_p = _find_matching_file(root, ["ccmp*.nc", "*wind*.nc", "ccmp_winds/*.nc"])
    if winds_p:
        with xr.open_dataset(winds_p) as ds_w:
            t_w = _find_coord(ds_w, ["time", "TIME"])
            lat_w = _find_coord(ds_w, ["latitude", "lat"])
            lon_w = _find_coord(ds_w, ["longitude", "lon"])
            uw_v = _find_var(ds_w, ["uwnd", "u10", "u_wind"])
            vw_v = _find_var(ds_w, ["vwnd", "v10", "v_wind"])
            u_wind = _regrid_daily_stack(ds_w[uw_v], lat_w, lon_w, t_w, dom.lats, dom.lons, dom.resolution_deg)[:num_days]
            v_wind = _regrid_daily_stack(ds_w[vw_v], lat_w, lon_w, t_w, dom.lats, dom.lons, dom.resolution_deg)[:num_days]

    ocean_mask = np.isfinite(glorys_temp[0, 0]) & np.isfinite(sst[0])
    subbasin_map = compute_nio_subbasins(dom.lats, dom.lons, ocean_mask)

    raw_surface = {
        "sst": sst,
        "sss": sss,
        "ssh": ssh,
        "u_curr": u_curr,
        "v_curr": v_curr,
        "u_wind": u_wind,
        "v_wind": v_wind,
    }

    t_train_end = max(1, int(0.70 * num_days))
    t_val_end = max(t_train_end + 1, int(0.85 * num_days))
    train_days = np.arange(0, t_train_end)
    val_days = np.arange(t_train_end, t_val_end)
    test_days = np.arange(t_val_end, num_days)

    train_raw = {k: v[:t_train_end] for k, v in raw_surface.items()}
    _, _, train_stats = harmonize_daily_cube(train_raw, dom, ocean_mask, stats=None)
    x_norm, _, _ = harmonize_daily_cube(raw_surface, dom, ocean_mask, stats=train_stats)

    def _fill_2d(arr_in: np.ndarray) -> np.ndarray:
        arr = arr_in.copy()
        for t in range(num_days):
            valid = np.isfinite(arr[t]) & ocean_mask
            if not np.all(valid[ocean_mask]):
                fill = arr[t - 1] if t > 0 else float(np.nanmean(arr[t][ocean_mask]))
                arr[t] = np.where(valid, arr[t], fill)
            arr[t] = np.where(ocean_mask, arr[t], 0.0)
        return arr.astype(np.float32)

    sst_raw = _fill_2d(sst)
    sss_raw = _fill_2d(sss)
    ssh_raw = _fill_2d(ssh)

    clim_grid = np.full(glorys_temp.shape[1:], np.nan, dtype=np.float32)
    clim_grid[:, ocean_mask] = np.nanmean(glorys_temp[:t_train_end][:, :, ocean_mask], axis=0).astype(np.float32)

    # Derive steric auxiliaries from GLORYS T/S profiles
    t_anom = np.nan_to_num(glorys_temp - clim_grid[None, ...], nan=0.0)
    thermosteric_eta = (2.2e-4 * np.trapezoid(t_anom, x=dom.depths_array, axis=1)).astype(np.float32)
    halosteric_eta = np.where(ocean_mask[None, :, :], -7.6e-4 * 120.0 * (sss_raw - 34.8), 0.0).astype(np.float32)

    # MLD & Barrier Layer proxy (0.5 C surface cooling threshold vs isothermal layer)
    t0 = np.nan_to_num(glorys_temp[:, 0:1], nan=28.0)
    is_mixed = np.nan_to_num(glorys_temp, nan=0.0) >= (t0 - 0.5)
    mld_m = np.sum(is_mixed * np.gradient(dom.depths_array)[None, :, None, None], axis=1).astype(np.float32)
    mld_m = np.where(ocean_mask[None, :, :], np.clip(mld_m, 10.0, 140.0), 0.0).astype(np.float32)
    barrier_flag = np.where(ocean_mask[None, :, :] & (sss_raw < 33.4) & (mld_m < 35.0), 1.0, 0.0).astype(np.float32)

    casts = _parse_argo_nc(argo_p, glorys_temp, ocean_mask, subbasin_map, dates, conf)
    train_casts = [c for c in casts if c.day_idx < t_train_end]
    val_casts = [c for c in casts if t_train_end <= c.day_idx < t_val_end]
    test_casts = [c for c in casts if c.day_idx >= t_val_end]

    return PreparedSplits(
        x_norm=x_norm,
        sst_raw=sst_raw,
        glorys_temp=glorys_temp,
        clim_grid=clim_grid,
        ocean_mask=ocean_mask,
        subbasin_map=subbasin_map,
        thermosteric_eta=thermosteric_eta,
        halosteric_eta=halosteric_eta,
        mld_m=mld_m,
        barrier_flag=barrier_flag,
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        train_casts=train_casts,
        val_casts=val_casts,
        test_casts=test_casts,
        sss_raw=sss_raw,
        ssh_raw=ssh_raw,
    )
