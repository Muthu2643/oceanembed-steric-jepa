"""Tests for FastAPI inference endpoints (without requiring external httpx dependency)."""

import gc

from steric_jepa.api.server import (
    _compute_benchmark_summary,
    _get_runtime_state,
    _reconstruct_day_cube,
    get_benchmarks,
    get_depth_slice,
    get_transect,
    get_vertical_profile,
    health,
    metadata,
    simulate_counterfactual,
)


def test_fastapi_handlers_return_valid_payloads():
    try:
        h = health()
        assert h["status"] == "ok"
        assert h["model"] == "STERIC-JEPA"

        m = metadata()
        assert len(m["lats"]) == 101
        assert len(m["lons"]) == 241
        assert len(m["depths_m"]) == 15
        test_day = m["test_days"][0]

        for lyr in ("temp", "halo_norm", "argo_delta", "tchp"):
            sl = get_depth_slice(day_idx=test_day, depth_idx=5, layer=lyr)
            assert len(sl["grid"]) == 101
            assert len(sl["grid"][0]) == 241

        tr = get_transect(day_idx=test_day, axis="lat", coord=15.0)
        assert tr["axis"] == "lat"
        assert len(tr["temp_matrix"]) == 15
        assert len(tr["temp_matrix"][0]) == 241

        # Bay of Bengal ocean coordinate (~15 N, 88 E)
        prof = get_vertical_profile(day_idx=test_day, lat=15.0, lon=88.0)
        assert prof["subbasin"] == "Bay of Bengal"
        assert len(prof["pred_temp_c"]) == 15
        assert len(prof["continuous_profile"]["depths_m"]) == 50
        assert prof["diagnostics"]["tchp_kj_cm2"] >= 0.0

        bench = get_benchmarks()
        assert len(bench["models"]) == 4
        assert len(bench["depth_bands"]) >= 3

        sim = simulate_counterfactual(
            day_idx=test_day, lat=15.0, lon=88.0, delta_sst=-1.8, delta_sss=-2.0, delta_wind=14.0
        )
        assert len(sim["depths_m"]) == 50
        assert len(sim["perturbed_temp_c"]) == 50
        assert set(sim["deltas"].keys()) == {"tchp_kj_cm2", "d20_m", "bob_inversion_c", "barrier_prob"}
        assert any(abs(v) > 0.0 for v in sim["latent_delta"].values())
    finally:
        _compute_benchmark_summary.cache_clear()
        _reconstruct_day_cube.cache_clear()
        _get_runtime_state.cache_clear()
        gc.collect()
