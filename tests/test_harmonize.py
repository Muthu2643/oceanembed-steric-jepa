"""Tests for NIO domain grids, multi-resolution regridding, and derived surface physics."""

import numpy as np

from steric_jepa.config import DomainConfig, compute_nio_subbasins, load_config
from steric_jepa.data.harmonize import (
    compute_derived_surface_physics,
    harmonize_daily_cube,
    interpolate_vertical_to_standard_depths,
    regrid_field_to_nio,
)
from steric_jepa.data.synthetic_nio import build_nio_land_mask


def test_domain_grid_and_yaml_config():
    cfg = load_config("configs/nio_default.yaml")
    assert cfg.domain.grid_shape == (101, 241)
    assert len(cfg.domain.standard_depths_m) == 15
    assert cfg.model.subspaces.total == 128

    mask = build_nio_land_mask(cfg.domain.lats, cfg.domain.lons)
    sub = compute_nio_subbasins(cfg.domain.lats, cfg.domain.lons, mask)
    assert np.any(sub == 1)  # Arabian Sea
    assert np.any(sub == 2)  # Bay of Bengal
    assert np.any(sub == 3)  # Equatorial IO


def test_conservative_and_bilinear_regrid_nan_safe():
    dom = DomainConfig()
    # High-res 0.05 deg synthetic SST with NaN land strip
    src_lats = np.linspace(5.0, 30.0, 501, dtype=np.float32)
    src_lons = np.linspace(45.0, 105.0, 1201, dtype=np.float32)
    lat2d, lon2d = np.meshgrid(src_lats, src_lons, indexing="ij")
    sst_hr = (28.0 + 0.02 * lat2d - 0.01 * lon2d).astype(np.float32)
    sst_hr[lat2d > 24.0] = np.nan

    sst_cons = regrid_field_to_nio(
        sst_hr, src_lats, src_lons, dom.lats, dom.lons, method="conservative_block", res_deg=0.25
    )
    assert sst_cons.shape == (101, 241)
    assert np.isfinite(sst_cons[dom.lats < 23.5, :]).all()

    # 0.125 deg SSS bilinear
    sss_lats = np.linspace(5.0, 30.0, 201)
    sss_lons = np.linspace(45.0, 105.0, 481)
    sss_in = np.full((201, 481), 34.5, dtype=np.float32)
    sss_in[:10, :10] = np.nan
    sss_out = regrid_field_to_nio(sss_in, sss_lats, sss_lons, dom.lats, dom.lons, method="bilinear")
    assert sss_out.shape == (101, 241)
    assert np.isclose(sss_out[50, 50], 34.5, atol=1e-4)


def test_vertical_interpolation_and_harmonize_cube():
    dom = DomainConfig()
    src_depths = np.array([0.5, 10.0, 50.0, 150.0, 500.0, 1100.0], dtype=np.float32)
    cube = np.zeros((6, 101, 241), dtype=np.float32)
    for zi, z in enumerate(src_depths):
        cube[zi] = 30.0 - 0.02 * z
    interp = interpolate_vertical_to_standard_depths(cube, src_depths, dom.depths_array)
    assert interp.shape == (15, 101, 241)
    assert np.isclose(interp[-1, 0, 0], 10.0, atol=0.1)

    mask = build_nio_land_mask(dom.lats, dom.lons)
    t_len = 5
    rng = np.random.default_rng(0)
    raw = {}
    for k in ["sst", "sss", "ssh", "u_curr", "v_curr", "u_wind", "v_wind"]:
        arr = rng.normal(1.0, 0.1, size=(t_len, 101, 241)).astype(np.float32)
        arr[:, ~mask] = np.nan
        arr[2, 10:15, 20:25] = np.nan  # cloud/swath dropout
        raw[k] = arr

    derived = compute_derived_surface_physics(
        {k: v[0] for k, v in raw.items()}, dom.lats, ocean_mask=mask
    )
    assert set(derived.keys()) == {"vorticity", "divergence", "ekman_w", "grad_sss", "wind_power"}
    assert np.all(derived["ekman_w"][~mask] == 0.0)

    x_norm, masks, stats = harmonize_daily_cube(raw, dom, mask)
    assert x_norm.shape == (t_len, 19, 101, 241)
    assert masks.shape == (t_len, 7, 101, 241)
    assert np.isfinite(x_norm).all()
    assert stats.mean.shape == (12,)
