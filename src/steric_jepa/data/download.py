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
    """Download OSTIA SST, MULTIOBS SSS, DUACS SSH, and GLORYS12V1 for NIO."""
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
    }

    paths: dict[str, Path] = {}
    for key, (dataset_id, variables) in jobs.items():
        target = out / f"{key}_{start_date}_{end_date}.nc"
        kwargs = {
            "dataset_id": dataset_id,
            "variables": variables,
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
        copernicusmarine.subset(**kwargs)
        paths[key] = target
    return paths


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
