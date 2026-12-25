"""Tests for NPZ split cache roundtrip and real NetCDF ingestion."""

from pathlib import Path
import numpy as np
import xarray as xr

from steric_jepa.config import ProjectConfig
from steric_jepa.data.real_nio import (
    build_real_nio_splits,
    load_prepared_splits_npz,
    save_prepared_splits_npz,
    slice_serving_splits,
)
from steric_jepa.training.evaluate import prepare_chronological_splits


def test_prepared_splits_npz_roundtrip(tmp_path: Path):
    cfg = ProjectConfig()
    splits = prepare_chronological_splits(num_days=14, cfg=cfg)
    archive = tmp_path / "splits.npz"
    save_prepared_splits_npz(splits, archive)
    loaded = load_prepared_splits_npz(archive)

    assert loaded.x_norm.shape == splits.x_norm.shape
    assert np.allclose(loaded.sst_raw, splits.sst_raw)
    assert loaded.channel_mean is not None and len(loaded.channel_mean) == 12
    assert loaded.dates_iso is not None and len(loaded.dates_iso) == 14
    assert len(loaded.train_casts) == len(splits.train_casts)
    assert len(loaded.test_casts) == len(splits.test_casts)
    if splits.test_casts:
        assert np.allclose(loaded.test_casts[0].temps_c, splits.test_casts[0].temps_c)

    sliced = slice_serving_splits(loaded, keep_days=6)
    assert sliced.x_norm.shape[0] == 6
    assert sliced.dates_iso == loaded.dates_iso[-6:]


def test_build_real_nio_splits_from_netcdf(tmp_path: Path):
    cfg = ProjectConfig()
    dom = cfg.domain
    times = np.array(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06", "2023-01-07"], dtype="datetime64[D]")
    lats = dom.lats[::4]
    lons = dom.lons[::4]
    depths = np.array([0.0, 50.0, 200.0, 1000.0], dtype=np.float32)

    thetao = np.full((len(times), len(depths), len(lats), len(lons)), 22.0, dtype=np.float32)
    thetao[:, 0] = 28.5
    so = np.full_like(thetao, 34.5)
    uo = np.zeros_like(thetao)
    vo = np.zeros_like(thetao)

    xr.Dataset(
        {
            "thetao": (("time", "depth", "latitude", "longitude"), thetao),
            "so": (("time", "depth", "latitude", "longitude"), so),
            "uo": (("time", "depth", "latitude", "longitude"), uo),
            "vo": (("time", "depth", "latitude", "longitude"), vo),
        },
        coords={"time": times, "depth": depths, "latitude": lats, "longitude": lons},
    ).to_netcdf(tmp_path / "glorys12_thetao_test.nc")

    sst_k = np.full((len(times), len(lats), len(lons)), 301.5, dtype=np.float32)
    xr.Dataset(
        {"analysed_sst": (("time", "latitude", "longitude"), sst_k)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    ).to_netcdf(tmp_path / "sst_ostia_test.nc")

    wind_dir = tmp_path / "ccmp_winds"
    wind_dir.mkdir(parents=True, exist_ok=True)
    sub_times_1 = np.array(["2023-01-01T00:00", "2023-01-01T12:00", "2023-01-02T00:00"], dtype="datetime64[h]")
    xr.Dataset(
        {
            "uwnd": (("time", "latitude", "longitude"), np.full((3, len(lats), len(lons)), -4.0, dtype=np.float32)),
            "vwnd": (("time", "latitude", "longitude"), np.full((3, len(lats), len(lons)), 5.0, dtype=np.float32)),
        },
        coords={"time": sub_times_1, "latitude": lats, "longitude": lons},
    ).to_netcdf(wind_dir / "ccmp_part1.nc")

    xr.Dataset(
        {
            "TEMP": (("N_POINTS",), np.array([28.4, 24.0, 15.0, 7.0], dtype=np.float32)),
            "PRES": (("N_POINTS",), np.array([2.0, 45.0, 180.0, 800.0], dtype=np.float32)),
            "LATITUDE": (("N_POINTS",), np.full(4, 15.0, dtype=np.float32)),
            "LONGITUDE": (("N_POINTS",), np.full(4, 88.0, dtype=np.float32)),
            "TIME": (("N_POINTS",), np.full(4, times[-1])),
        }
    ).to_netcdf(tmp_path / "argo_nio.nc")

    splits = build_real_nio_splits(tmp_path, cfg=cfg)
    assert splits.x_norm.shape[1] == 19
    assert np.nanmean(splits.sst_raw) < 40.0  # converted Kelvin -> Celsius
    assert splits.data_source == "cmems+argo"
    assert len(splits.test_casts) == 1
    assert splits.test_casts[0].subbasin_id == 2
