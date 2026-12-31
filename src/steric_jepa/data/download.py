"""Official SIH26066 dataset downloaders (CMEMS, NASA PO.DAAC, and Argo/INCOIS).

Requires optional dependencies: `pip install -e ".[download]"` plus user
credentials for Copernicus Marine Service (`CMEMS`) and NASA Earthdata.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Optional
from steric_jepa.config import DomainConfig


def download_cmems_products(
    out_dir: str | Path,
    start_date: str,
    end_date: str,
    domain: Optional[DomainConfig] = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download OSTIA SST, MULTIOBS SSS, DUACS SSH, and GLORYS12V1 (thetao/so/uo/vo) for NIO."""
    try:
        import copernicusmarine
    except ImportError as exc:
        raise ImportError(
            "Install optional download dependencies first: pip install -e '.[download]'"
        ) from exc

    dom = domain or DomainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    jobs = {
        "sst_ostia": ("METOFFICE-GLO-SST-L4-REP-OBS-SST", ["analysed_sst"]),
        "sss_multiobs": ("cmems_obs-mob_glo_phy-sss_my_multi_P1D", ["sos"]),
        "ssh_duacs": ("cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D", ["adt", "sla"]),
        "glorys12_thetao": ("cmems_mod_glo_phy_my_0.083deg_P1D-m", ["thetao", "so"]),
        "glorys12_uv": ("cmems_mod_glo_phy_my_0.083deg_P1D-m", ["uo", "vo"]),
    }

    fallbacks = {
        "sst_ostia": ("METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2", ["analysed_sst"]),
        "sss_multiobs": ("cmems_obs-mob_glo_phy-sss_nrt_multi_P1D", ["sos"]),
        "ssh_duacs": ("cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D", ["adt", "sla"]),
        "glorys12_thetao": ("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["thetao", "so"]),
        "glorys12_uv": ("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["uo", "vo"]),
    }

    paths: dict[str, Path] = {}
    for key, (dataset_id, variables) in jobs.items():
        target = out / f"{key}_{start_date}_{end_date}.nc"
        if not overwrite and target.exists() and target.stat().st_size > 4096:
            print(f"Using cached {key}: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
            paths[key] = target
            continue
        candidates = [(dataset_id, variables)]
        if key in fallbacks:
            candidates.append(fallbacks[key])
        last_err: Optional[Exception] = None
        for ds_id, ds_vars in candidates:
            kwargs = {
                "dataset_id": ds_id,
                "variables": ds_vars,
                "minimum_longitude": dom.lon_min,
                "maximum_longitude": dom.lon_max,
                "minimum_latitude": dom.lat_min,
                "maximum_latitude": dom.lat_max,
                "start_datetime": f"{start_date}T00:00:00",
                "end_datetime": f"{end_date}T23:59:59",
                "output_filename": target.name,
                "output_directory": str(out),
                "overwrite": True,
            }
            if key == "glorys12_thetao":
                kwargs["minimum_depth"] = 0.0
                kwargs["maximum_depth"] = 1050.0
            elif key == "glorys12_uv":
                kwargs["minimum_depth"] = 0.0
                kwargs["maximum_depth"] = 1.5
            try:
                print(f"Downloading {key} from {ds_id} ({start_date}..{end_date})...")
                copernicusmarine.subset(**kwargs)
                paths[key] = target
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"Note: {ds_id} failed for {key} ({exc}); checking fallback if available.")
        if last_err is not None:
            if key in ("glorys12_thetao", "sst_ostia"):
                raise last_err
            print(f"Warning: skipping optional {key}; downstream will use GLORYS/fallback.")
    return paths


def download_nasa_winds_currents(
    out_dir: str | Path,
    start_date: str,
    end_date: str,
    domain: Optional[DomainConfig] = None,
) -> dict[str, list[Path]]:
    """Download CCMP 10m winds and OSCAR surface currents from NASA Earthdata PO.DAAC."""
    try:
        import earthaccess
    except ImportError as exc:
        raise ImportError(
            "Install optional download dependencies first: pip install -e '.[download]'"
        ) from exc

    dom = domain or DomainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    earthaccess.login(strategy="environment")

    bbox = (dom.lon_min, dom.lat_min, dom.lon_max, dom.lat_max)
    collections = {
        "ccmp_winds": "CCMP_WINDS_10M6HR_L4_V3.1",
        "oscar_currents": "OSCAR_L4_OC_FINAL_V2.0",
    }
    downloaded: dict[str, list[Path]] = {}
    for key, short_name in collections.items():
        granules = earthaccess.search_data(
            short_name=short_name,
            bounding_box=bbox,
            temporal=(start_date, end_date),
        )
        sub_dir = out / key
        sub_dir.mkdir(parents=True, exist_ok=True)
        files = earthaccess.download(granules, str(sub_dir)) if granules else []
        downloaded[key] = [Path(f) for f in files]
    return downloaded


def download_argo_profiles_nio(
    out_path: str | Path,
    start_date: str,
    end_date: str,
    domain: Optional[DomainConfig] = None,
    overwrite: bool = False,
) -> Path:
    """Fetch independent Argo temperature/salinity casts in NIO via chunked gdac/argovis/erddap."""
    try:
        from argopy import DataFetcher
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "Install optional download dependencies first: pip install -e '.[download]'"
        ) from exc

    dom = domain or DomainConfig()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and out.exists() and out.stat().st_size > 4096:
        print(f"Using cached Argo NetCDF: {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
        return out

    d0 = date.fromisoformat(start_date[:10])
    d1 = date.fromisoformat(end_date[:10])
    chunks: list[tuple[str, str]] = []
    cur = d0
    while cur <= d1:
        nxt = min(d1, cur + timedelta(days=19))
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + timedelta(days=1)

    sources = (("gdac", {}), ("argovis", {"product": "argovis"}), ("erddap", {}))
    chunk_datasets = []
    last_err: Optional[Exception] = None
    for c_start, c_end in chunks:
        box = [dom.lon_min, dom.lon_max, dom.lat_min, dom.lat_max, 0.0, 1050.0, c_start, c_end]
        fetched = None
        for label, extra in sources:
            try:
                print(f"Fetching Argo casts [{c_start}..{c_end}] via argopy {label} (parallel=True)...")
                fetcher_kwargs = {"parallel": True, **extra} if extra else {"src": label, "parallel": True}
                fetched = DataFetcher(**fetcher_kwargs).region(box).to_xarray()
                break
            except Exception as exc:
                last_err = exc
                print(f"Note: Argo {label} failed for {c_start}..{c_end} ({exc}).")
        if fetched is not None and sum(fetched.sizes.values()) > 0:
            chunk_datasets.append(fetched)

    if not chunk_datasets:
        tried = [s[0] for s in sources]
        raise RuntimeError(f"All Argo sources ({tried}) failed for {start_date}..{end_date}: {last_err}")

    if len(chunk_datasets) == 1:
        ds = chunk_datasets[0]
    else:
        cat_dim = "N_POINTS" if "N_POINTS" in chunk_datasets[0].dims else next(iter(chunk_datasets[0].dims))
        ds = xr.concat(
            chunk_datasets,
            dim=cat_dim,
            data_vars="minimal",
            compat="override",
            combine_attrs="drop_conflicts",
        )
    ds.to_netcdf(out)
    n_pts = ds.sizes.get("N_POINTS", sum(ds.sizes.values()))
    print(f"Saved real Argo casts -> {out.name} ({n_pts} points)")
    return out
