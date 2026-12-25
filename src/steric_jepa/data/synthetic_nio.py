"""Physics-driven North Indian Ocean synthetic benchmark for offline testing & CI.

Models key real-world NIO oceanographic contrasts at exact 0.25 deg (101 x 241):
1. Bay of Bengal (east of 77.5 E): freshwater river runoff (low SSS), strong
   halosteric SSH offset, shallow MLD < ILD barrier layer, and subsurface
   temperature inversions (+0.6 to +1.1 C warm pockets at 30-70 m).
2. Arabian Sea (west of 77.5 E): evaporative high SSS, SW monsoon upwelling
   cooling along Somali/Oman margins, and deeper thermosteric eddies.
3. Propagating Rossby/Kelvin mesoscale eddies over time, realistic satellite
   cloud/swath dropouts, and GLORYS12-vs-Argo mixed-layer/halocline biases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from steric_jepa.config import DomainConfig, compute_nio_subbasins
from steric_jepa.data.argo_matching import ArgoCast


@dataclass
class NioSyntheticDataset:
    """Container holding paired surface inputs, GLORYS targets, physics auxiliaries, and Argo casts."""

    raw_surface: Dict[str, np.ndarray]  # Each (T, H, W)
    glorys_temp: np.ndarray             # (T, 15, H, W)
    ocean_mask: np.ndarray              # (H, W) bool
    subbasin_map: np.ndarray            # (H, W) int64
    thermosteric_eta: np.ndarray        # (T, H, W)
    halosteric_eta: np.ndarray          # (T, H, W)
    mld_m: np.ndarray                   # (T, H, W)
    barrier_flag: np.ndarray            # (T, H, W) float32 in {0, 1}
    argo_casts: List[ArgoCast]


def build_nio_land_mask(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Construct realistic schematic Indian Peninsula + Arabian/SE-Asia land mask."""
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    ocean = np.ones_like(lat2d, dtype=bool)

    # Indian Peninsula triangular landmass (approx 8N..26N, 68E..88E tapering south)
    peninsula_west = 72.5 + np.maximum(0.0, 20.0 - lat2d) * 0.35
    peninsula_east = 86.5 - np.maximum(0.0, 20.0 - lat2d) * 0.65
    in_india = (lat2d >= 8.0) & (lon2d >= peninsula_west) & (lon2d <= peninsula_east)
    northern_land = (lat2d >= 23.0) & (lon2d >= 66.0) & (lon2d <= 97.5)
    arabian_land = (lat2d >= 16.5 + 0.35 * (lon2d - 45.0)) & (lon2d < 60.0)
    myanmar_thai = (lat2d >= 10.0) & (lon2d >= 97.5 - 0.15 * (lat2d - 10.0)) & (lon2d <= 105.0)
    sri_lanka = ((lat2d - 7.8) ** 2 / 1.4 ** 2 + (lon2d - 80.7) ** 2 / 1.0 ** 2) <= 1.0

    ocean[in_india | northern_land | arabian_land | myanmar_thai | sri_lanka] = False
    return ocean


def _true_profile_at_depths(
    depths: np.ndarray,
    sst: np.ndarray,
    thermo_amp: np.ndarray,
    mld: np.ndarray,
    barrier_strength: np.ndarray,
    inv_depth: np.ndarray,
) -> np.ndarray:
    """Evaluate physically realistic temperature profile at arbitrary depths (..., P) or (Z, ...)."""
    # Background tropical thermocline curve from ~29 C surface to ~6.5 C at 1000 m
    z = depths
    t_deep = 5.8 + 1.2 * thermo_amp
    z_thermo = 115.0 + 38.0 * thermo_amp  # thermocline depth modulated by baroclinic eddies
    scale = np.maximum(45.0, 0.45 * z_thermo)

    # Smooth surface-to-thermocline transition respecting MLD
    mixed_weight = 0.5 * (1.0 - np.tanh((z - mld) / 14.0))
    thermo_curve = t_deep + (sst - t_deep) / (1.0 + np.exp((z - z_thermo) / scale))
    t_base = mixed_weight * sst + (1.0 - mixed_weight) * thermo_curve

    # Bay of Bengal Barrier-Layer subsurface temperature inversion (warm lens below shallow MLD)
    inv_gauss = barrier_strength * np.exp(-0.5 * ((z - inv_depth) / 14.0) ** 2)
    return (t_base + inv_gauss).astype(np.float32)


def generate_synthetic_nio(
    num_days: int = 90,
    domain: DomainConfig | None = None,
    seed: int = 42,
    casts_per_day: int = 12,
) -> NioSyntheticDataset:
    """Generate paired multi-source satellite + GLORYS + continuous Argo dataset for NIO."""
    rng = np.random.default_rng(seed)
    dom = domain or DomainConfig()
    lats, lons = dom.lats, dom.lons
    h, w = dom.grid_shape
    ocean_mask = build_nio_land_mask(lats, lons)
    subbasin_map = compute_nio_subbasins(lats, lons, ocean_mask)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    depths = dom.depths_array

    sst = np.full((num_days, h, w), np.nan, dtype=np.float32)
    sss = np.full((num_days, h, w), np.nan, dtype=np.float32)
    ssh = np.full((num_days, h, w), np.nan, dtype=np.float32)
    u_curr = np.full((num_days, h, w), np.nan, dtype=np.float32)
    v_curr = np.full((num_days, h, w), np.nan, dtype=np.float32)
    u_wind = np.full((num_days, h, w), np.nan, dtype=np.float32)
    v_wind = np.full((num_days, h, w), np.nan, dtype=np.float32)

    glorys_temp = np.full((num_days, len(depths), h, w), np.nan, dtype=np.float32)
    thermosteric_eta = np.zeros((num_days, h, w), dtype=np.float32)
    halosteric_eta = np.zeros((num_days, h, w), dtype=np.float32)
    mld_m = np.zeros((num_days, h, w), dtype=np.float32)
    barrier_flag = np.zeros((num_days, h, w), dtype=np.float32)

    is_bob = subbasin_map == 2
    is_as = subbasin_map == 1
    argo_casts: List[ArgoCast] = []
    ocean_coords = np.argwhere(ocean_mask)

    for t in range(num_days):
        phase = 2.0 * np.pi * t / 45.0
        # Westward-propagating mesoscale Rossby eddies + basin gradient
        eddy1 = 0.85 * np.exp(-(((lat2d - 14.5) ** 2 + (lon2d - (88.0 - 0.12 * t)) ** 2) / 9.0))
        eddy2 = -0.75 * np.exp(-(((lat2d - 13.0) ** 2 + (lon2d - (64.0 - 0.09 * t)) ** 2) / 10.5))
        wave = 0.35 * np.sin(0.28 * lon2d + 0.18 * t) * np.cos(0.22 * lat2d)
        thermo_amp = (eddy1 + eddy2 + wave).astype(np.float32)

        # Wind forcing (SW monsoon-like jet stronger in Arabian Sea)
        uw_day = 5.5 * np.sin(phase + 0.08 * lat2d) + np.where(is_as, 3.8, 1.5)
        vw_day = 3.2 * np.cos(phase + 0.06 * lon2d) + np.where(is_as, 2.5, 0.8)
        wind_mag = np.sqrt(uw_day ** 2 + vw_day ** 2)

        # Freshwater plume in northern Bay of Bengal creates low SSS & barrier layer
        bob_plume = np.exp(-np.maximum(0.0, 21.0 - lat2d) / 5.5) * is_bob.astype(np.float32)
        sss_day = 35.1 + np.where(is_as, 1.15, -1.6) - 4.2 * bob_plume + 0.2 * np.cos(0.2 * lon2d - phase)
        sss_day = np.clip(sss_day, 27.5, 37.5).astype(np.float32)

        # SST cooled by Arabian Sea upwelling & deep wind mixing, warmer in stratified BoB
        upwelling_cool = 1.8 * np.exp(-((lon2d - 55.0) ** 2 / 22.0)) * is_as.astype(np.float32)
        sst_day = (28.7 - 0.06 * (lat2d - 5.0) - upwelling_cool + 0.55 * thermo_amp + 0.35 * np.sin(phase)).astype(np.float32)

        # Mixed layer deepens with wind power, shoals sharply under BoB freshwater stratification
        mld_day = np.clip(22.0 + 1.45 * wind_mag - 14.0 * bob_plume + 4.5 * thermo_amp, 10.0, 85.0).astype(np.float32)
        barrier_str = (1.15 * np.clip((33.4 - sss_day) / 2.2, 0.0, 1.2) * is_bob.astype(np.float32)).astype(np.float32)
        inv_depth = mld_day + 22.0

        # Steric decomposition: SSH = thermosteric + halosteric!
        eta_t = (0.16 * thermo_amp + 0.025 * (sst_day - 28.0)).astype(np.float32)
        eta_h = (0.048 * (35.0 - sss_day)).astype(np.float32)
        ssh_day = (eta_t + eta_h).astype(np.float32)

        # Geostrophic + wind-driven surface currents (m/s)
        dssh_dy, dssh_dx = np.gradient(ssh_day, 0.25 * 111_000.0)
        uo_day = (-2.2 * dssh_dy + 0.025 * uw_day).astype(np.float32)
        vo_day = (2.2 * dssh_dx + 0.025 * vw_day).astype(np.float32)

        # True ocean subsurface temperature on 15 standard levels
        true_3d = _true_profile_at_depths(
            depths[:, None, None],
            sst_day[None, :, :],
            thermo_amp[None, :, :],
            mld_day[None, :, :],
            barrier_str[None, :, :],
            inv_depth[None, :, :],
        )

        # GLORYS12 reanalysis target has realistic systematic model bias above 120 m:
        # over-smooths BoB barrier-layer inversion & slightly warm-biases upwelling zone
        glorys_bias = (
            -0.55 * barrier_str[None, :, :] * np.exp(-depths[:, None, None] / 75.0)
            + 0.40 * upwelling_cool[None, :, :] * np.exp(-depths[:, None, None] / 90.0)
        ).astype(np.float32)
        glorys_day = true_3d + glorys_bias + rng.normal(0.0, 0.06, size=true_3d.shape).astype(np.float32)

        # Apply realistic cloud / swath dropouts to SSS and SST
        sst_obs = sst_day.copy()
        sss_obs = sss_day.copy()
        cloud_sst = rng.random((h, w)) < 0.08
        swath_sss = rng.random((h, w)) < 0.14
        sst_obs[cloud_sst] = np.nan
        sss_obs[swath_sss] = np.nan

        for arr, target in [
            (sst_obs, sst), (sss_obs, sss), (ssh_day, ssh),
            (uo_day, u_curr), (vo_day, v_curr), (uw_day, u_wind), (vw_day, v_wind),
        ]:
            target[t] = np.where(ocean_mask, arr, np.nan)

        glorys_temp[t] = np.where(ocean_mask[None, :, :], glorys_day, np.nan)
        thermosteric_eta[t] = np.where(ocean_mask, eta_t, 0.0)
        halosteric_eta[t] = np.where(ocean_mask, eta_h, 0.0)
        mld_m[t] = np.where(ocean_mask, mld_day, 0.0)
        barrier_flag[t] = np.where(ocean_mask, (barrier_str > 0.25).astype(np.float32), 0.0)

        # Sample sparse Argo casts at irregular continuous depths (0..1000 m)
        chosen = rng.choice(len(ocean_coords), size=min(casts_per_day, len(ocean_coords)), replace=False)
        for idx in chosen:
            iy, ix = int(ocean_coords[idx, 0]), int(ocean_coords[idx, 1])
            z_cast = np.sort(
                np.concatenate([
                    np.array([2.5], dtype=np.float32),
                    rng.uniform(5.0, 1000.0, size=18).astype(np.float32),
                ])
            )
            t_true_cast = _true_profile_at_depths(
                z_cast,
                np.float32(sst_day[iy, ix]),
                np.float32(thermo_amp[iy, ix]),
                np.float32(mld_day[iy, ix]),
                np.float32(barrier_str[iy, ix]),
                np.float32(inv_depth[iy, ix]),
            ) + rng.normal(0.0, 0.05, size=len(z_cast)).astype(np.float32)

            # Collocated GLORYS interpolated to exact cast depths
            t_glorys_cast = np.interp(z_cast, depths, glorys_day[:, iy, ix]).astype(np.float32)
            argo_casts.append(
                ArgoCast(
                    day_idx=t,
                    lat_idx=iy,
                    lon_idx=ix,
                    lat=float(lats[iy]),
                    lon=float(lons[ix]),
                    depths_m=z_cast,
                    temps_c=t_true_cast,
                    glorys_temps_c=t_glorys_cast,
                    subbasin_id=int(subbasin_map[iy, ix]),
                )
            )

    return NioSyntheticDataset(
        raw_surface={
            "sst": sst,
            "sss": sss,
            "ssh": ssh,
            "u_curr": u_curr,
            "v_curr": v_curr,
            "u_wind": u_wind,
            "v_wind": v_wind,
        },
        glorys_temp=glorys_temp,
        ocean_mask=ocean_mask,
        subbasin_map=subbasin_map,
        thermosteric_eta=thermosteric_eta,
        halosteric_eta=halosteric_eta,
        mld_m=mld_m,
        barrier_flag=barrier_flag,
        argo_casts=argo_casts,
    )
