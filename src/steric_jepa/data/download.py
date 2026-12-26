"""Official SIH26066 dataset downloaders (CMEMS, NASA PO.DAAC, and Argo/INCOIS).

Requires optional dependencies: `pip install -e ".[download]"` plus user
credentials for Copernicus Marine Service (`CMEMS`) and NASA Earthdata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from steric_jepa.config import DomainConfig


def download_cmems_products(
    out_dir: str | Path,
    start_date: str,
    end_date: str,
    domain: Optional[DomainConfig] = None,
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
        "sss_multiobs": ("MULTIOBS_GLO_PHY_S_SURFACE_MYNRT_015_013", ["sos"]),
        "ssh_duacs": ("SEALEVEL_GLO_PHY_L4_MY_008_047", ["adt", "sla"]),
        "glorys12_thetao": ("cmems_mod_glo_phy_my_0.083deg_P1D-m", ["thetao", "so"]),
        "glorys12_uv": ("cmems_mod_glo_phy_my_0.083deg_P1D-m", ["uo", "vo"]),
    }

    fallbacks = {
        "sst_ostia": ("METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2", ["analysed_sst"]),
        "ssh_duacs": ("SEALEVEL_GLO_PHY_L4_NRT_008_046", ["adt", "sla"]),
        "glorys12_thetao": ("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["thetao", "so"]),
        "glorys12_uv": ("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["uo", "vo"]),
    }

    paths: dict[str, Path] = {}
    for key, (dataset_id, variables) in jobs.items():
        target = out / f"{key}_{start_date}_{end_date}.nc"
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
) -> Path:
    """Fetch independent Argo temperature/salinity casts in NIO via argopy ERDDAP."""
    try:
        from argopy import DataFetcher
    except ImportError as exc:
        raise ImportError(
            "Install optional download dependencies first: pip install -e '.[download]'"
        ) from exc

    dom = domain or DomainConfig()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = (
        DataFetcher(src="erddap")
        .region([dom.lon_min, dom.lon_max, dom.lat_min, dom.lat_max, 0.0, 1050.0, start_date, end_date])
        .to_xarray()
    )
    ds.to_netcdf(out)
    return out
