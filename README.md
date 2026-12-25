# OceanEmbed: STERIC-JEPA (SIH26066)

**Steric-Disentangled Joint-Embedding Predictive Architecture** with Continuous Implicit Vertical Baroclinic Basis & Conformal Argo Debiasing for North Indian Ocean (`5°N–30°N, 45°E–105°E`) subsurface temperature reconstruction (`0–1000 m`).

## Portable Workspace Note
This directory is completely self-contained and can be moved to `My Projects\OceanEmbed_STERIC_JEPA` at any time.

## Architecture Highlights
1. **Cross-Modal Surface-to-Subsurface JEPA:** Predicts masked subsurface baroclinic latent representations from a 15-day causal surface window (`SST, SSS, SSH, U/V currents, U/V winds + derived vorticity/Ekman pumping/SSS gradients`) without wasting capacity on pixel-level reconstruction.
2. **Steric & Dynamical Disentanglement (`z = [z_thermo, z_halo, z_ekman, z_topo]`):** Separates Bay of Bengal freshwater halosteric / barrier-layer stratification from Arabian Sea thermosteric dynamics via VICReg cross-covariance decorrelation and auxiliary physics heads.
3. **Continuous Neural Vertical Baroclinic Basis:** Queries `T(x, y, z, t)` at any continuous depth `z ∈ [0, 1000] m`, enabling exact training/testing against raw Argo casts without vertical interpolation artifacts.
4. **Stage-2 Sim-to-Real Argo Residual + Stratified Conformal Calibration:** Removes `GLORYS12` mixed-layer biases and outputs calibrated 90% prediction intervals across depth bands and sub-basins (`Bay of Bengal`, `Arabian Sea`, `Equatorial IO`).
5. **Operational INCOIS Hazard Metrics:** Derives Tropical Cyclone Heat Potential (`TCHP`), `D20` isotherm depth, Barrier Layer Thickness (`BLT`), and subsurface temperature inversion alerts.

## Quickstart (Python Pipeline & Tests)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
python -m steric_jepa.training.evaluate --days 35 --epochs 4
```

## Interactive Scientific Web Dashboard (FastAPI + Next.js)
Launch both the Python `STERIC-JEPA` FastAPI inference backend (`:8000`) and the TypeScript Next.js dashboard (`:3000`) with a single script:

```powershell
.\start_app.ps1
# Or run the production Next.js bundle:
.\start_app.ps1 -Prod
```

Or run them in two separate terminals:

```powershell
# Terminal 1 — FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn steric_jepa.api.server:app --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js frontend
cd web
npm.cmd install --no-audit --no-fund
npm.cmd run dev
```

### Runtime Environment Variables & API Endpoints
- `STERIC_JEPA_CHECKPOINT`: Optional path to a saved `.pt` checkpoint trained on full NIO data. When unset, the API caches a fast synthetic NIO demo model at `checkpoints/demo_steric_jepa_v2.pt` (disable caching with `STERIC_JEPA_NO_CACHE=1`).
- `STERIC_API_URL`: Backend URL proxied by Next.js `/api/*` rewrites (defaults to `http://127.0.0.1:8000`).
- **Endpoints:** `GET /health`, `GET /meta`, `GET /benchmarks`, `GET /slice?day_idx=&depth_idx=&layer=`, `GET /transect?day_idx=&axis=(lat|lon)&coord=`, `GET /profile?day_idx=&lat=&lon=`.
