# Kaggle CPU + T4 GPU + Hugging Face Workflow (`oceanembed-steric-jepa`)

## 1. Secrets to Set in Kaggle (`Add-ons -> Secrets`)
- **Required for uploads:** `HF_TOKEN` (Hugging Face **Write** token)
- **For real Copernicus + Argo data (`--source cmems`):**
  - `COPERNICUSMARINE_SERVICE_USERNAME`
  - `COPERNICUSMARINE_SERVICE_PASSWORD`
- **Optional for NASA PO.DAAC CCMP Winds / OSCAR Currents:**
  - `EARTHDATA_USERNAME`
  - `EARTHDATA_PASSWORD`

## 2. Setup Cell (Run in Kaggle Notebook)
```bash
!git clone https://github.com/Muthu2643/oceanembed-steric-jepa.git
%cd oceanembed-steric-jepa
!pip install -q --no-deps -e .
!pip install -q huggingface_hub xarray netCDF4 fastapi uvicorn pyyaml copernicusmarine argopy earthaccess
```

## 3. Data Prep -> `muth45u/nio-steric-cache`
*(Run on Kaggle CPU Accelerator so you save GPU hours)*
```bash
# Real CMEMS + Argo NIO data (59-day window fits cleanly in Kaggle 20 GB disk):
!python kaggle/kaggle_pipeline.py --stage prep-data --source cmems --start-date 2023-01-01 --end-date 2023-02-28 --push-hf

# Or fast synthetic benchmark archive:
!python kaggle/kaggle_pipeline.py --stage prep-data --source synthetic --days 90 --push-hf
```

## 4. T4 GPU Training -> `muth45u/oceanembed-steric-jepa`
*(Switch Accelerator to **GPU T4 x2**)*
```bash
!python kaggle/kaggle_pipeline.py --stage train --data-source auto --epochs-s1 25 --epochs-s2 15 --hidden-dim 64 --basis-modes 12 --push-hf
```

`demo_steric_jepa_v2.pt`, `serving_splits.npz`, and `benchmark_metrics.json` (including multi-baseline + depth-band comparisons) are uploaded automatically to Hugging Face and served live by your Vercel deployment (`https://oceanembed-steric-jepa.vercel.app/`).
