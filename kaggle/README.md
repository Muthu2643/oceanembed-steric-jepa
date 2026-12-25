# Kaggle GPU + Hugging Face Workflow (`oceanembed-steric-jepa`)

## 1. Secrets to Set in Kaggle (`Add-ons -> Secrets`)
- `HF_TOKEN`: Your Hugging Face **Write** token (required to push checkpoints/datasets).
- Optional (for real satellite/reanalysis data `--source cmems`):
  - `COPERNICUSMARINE_SERVICE_USERNAME` / `COPERNICUSMARINE_SERVICE_PASSWORD`
  - `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`

## 2. Cell 1 (Run in Kaggle Notebook)
```bash
!git clone https://github.com/Muthu2643/oceanembed-steric-jepa.git
%cd oceanembed-steric-jepa
!pip install -q --no-deps -e .
!pip install -q huggingface_hub xarray netCDF4 fastapi uvicorn pyyaml
```

## 3. CPU Data Prep -> `muth45u/nio-steric-cache`
*(Run on CPU Accelerator to save GPU hours)*
```bash
!python kaggle/kaggle_pipeline.py --stage prep-data --days 90 --push-hf
```

## 4. T4 GPU Training -> `muth45u/oceanembed-steric-jepa`
*(Switch Kaggle Accelerator to **GPU T4 x2**)*
```bash
!python kaggle/kaggle_pipeline.py --stage train --days 90 --epochs-s1 20 --epochs-s2 12 --hidden-dim 32 --basis-modes 8 --push-hf
```

Once uploaded, your Vercel deployment automatically downloads `demo_steric_jepa_v2.pt` from `https://huggingface.co/muth45u/oceanembed-steric-jepa`.
