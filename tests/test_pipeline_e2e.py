"""End-to-end chronological training and evaluation smoke test on NIO synthetic benchmark."""

import gc
import numpy as np

from steric_jepa.training.evaluate import run_benchmark


def test_end_to_end_benchmark_runs_cleanly():
    results = run_benchmark(num_days=28, epochs=2, hidden_dim=48)
    expected_keys = {
        "Climatology",
        "MLR (ARMOR3D-Step1)",
        "2D U-Net",
        "Conv2D+GRU (SIH-Proto)",
        "STERIC-JEPA (Stage1)",
        "STERIC-JEPA (Full+Argo+Conf)",
        "Diagnostics_LastTestDay",
    }
    assert expected_keys.issubset(results.keys())

    full = results["STERIC-JEPA (Full+Argo+Conf)"]
    assert np.isfinite(full["rmse"]) and full["rmse"] < 2.0
    assert np.isfinite(full["crps"])
    assert 0.50 <= full["picp_90"] <= 1.0
    assert results["Diagnostics_LastTestDay"]["max_tchp_kj_cm2"] > 0.0
    assert results["Diagnostics_LastTestDay"]["bob_max_inversion_c"] > 0.0
    gc.collect()
