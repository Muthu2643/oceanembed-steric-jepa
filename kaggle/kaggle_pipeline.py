"""Kaggle CPU/GPU runner that syncs datasets and checkpoints with Hugging Face Hub.

Usage inside Kaggle Notebook:
  # 1) CPU Data Preparation -> pushes dataset cache to muth45u/nio-steric-cache
  python kaggle/kaggle_pipeline.py --stage prep-data --days 90

  # 2) T4 GPU Training -> trains STERIC-JEPA and pushes weights to muth45u/oceanembed-steric-jepa
  python kaggle/kaggle_pipeline.py --stage train --days 90 --epochs-s1 20 --epochs-s2 12 --hidden-dim 64
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

from steric_jepa.config import ModelConfig, ProjectConfig, TrainingConfig
from steric_jepa.physics.ocean_metrics import (
    compute_gaussian_crps,
    compute_picp,
    compute_point_metrics,
)
from steric_jepa.training.evaluate import prepare_chronological_splits
from steric_jepa.training.train import predict_on_casts, save_checkpoint, train_steric_jepa


DEFAULT_HF_DATASET_REPO = "muth45u/nio-steric-cache"
DEFAULT_HF_MODEL_REPO = "muth45u/oceanembed-steric-jepa"


def _get_hf_token() -> str | None:
    """Resolve HF_TOKEN from environment or Kaggle UserSecretsClient."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception:
        return None


def _upload_file_to_hf(local_path: Path, repo_id: str, repo_type: str, path_in_repo: str) -> None:
    from huggingface_hub import HfApi

    token = _get_hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN not found. Add your Hugging Face Write token in Kaggle Add-ons -> Secrets as HF_TOKEN."
        )
    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"Update {path_in_repo} from Kaggle pipeline",
    )
    print(f"Uploaded {local_path.name} -> https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}")


def run_prep_data(args: argparse.Namespace) -> None:
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig()

    if args.source == "cmems":
        from steric_jepa.data.download import download_argo_profiles_nio, download_cmems_products

        raw_dir = out_dir / "raw_nc"
        cmems_paths = download_cmems_products(raw_dir, args.start_date, args.end_date, cfg.domain)
        argo_path = download_argo_profiles_nio(raw_dir / "argo_nio.nc", args.start_date, args.end_date, cfg.domain)
        manifest = {
            "source": "cmems+argo",
            "start_date": args.start_date,
            "end_date": args.end_date,
            "files": {k: str(v.name) for k, v in cmems_paths.items()},
            "argo_file": argo_path.name,
        }
        manifest_path = out_dir / "dataset_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if args.push_hf:
            _upload_file_to_hf(manifest_path, args.dataset_repo, "dataset", "dataset_manifest.json")
            for p in [*cmems_paths.values(), argo_path]:
                _upload_file_to_hf(p, args.dataset_repo, "dataset", f"raw_nc/{p.name}")
        return

    splits = prepare_chronological_splits(num_days=args.days, cfg=cfg)
    cache_npz = out_dir / f"nio_splits_{args.days}d.npz"
    np.savez_compressed(
        cache_npz,
        x_norm=splits.x_norm,
        sst_raw=splits.sst_raw,
        glorys_temp=splits.glorys_temp,
        clim_grid=splits.clim_grid,
        ocean_mask=splits.ocean_mask,
        subbasin_map=splits.subbasin_map,
        thermosteric_eta=splits.thermosteric_eta,
        halosteric_eta=splits.halosteric_eta,
        mld_m=splits.mld_m,
        barrier_flag=splits.barrier_flag,
        train_days=splits.train_days,
        val_days=splits.val_days,
        test_days=splits.test_days,
    )
    meta_path = out_dir / "dataset_manifest.json"
    meta_path.write_text(
        json.dumps(
            {
                "source": "synthetic_nio",
                "num_days": args.days,
                "grid_shape": list(cfg.domain.grid_shape),
                "channels": int(splits.x_norm.shape[1]),
                "archive": cache_npz.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Prepared cached dataset archive at {cache_npz} ({cache_npz.stat().st_size / 1e6:.2f} MB)")
    if args.push_hf:
        _upload_file_to_hf(cache_npz, args.dataset_repo, "dataset", cache_npz.name)
        _upload_file_to_hf(meta_path, args.dataset_repo, "dataset", "dataset_manifest.json")


def run_train(args: argparse.Namespace) -> None:
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training STERIC-JEPA on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    base_cfg = ProjectConfig()
    cfg = ProjectConfig(
        domain=base_cfg.domain,
        model=ModelConfig(hidden_dim=args.hidden_dim, num_basis_modes=args.basis_modes),
        training=TrainingConfig(
            epochs_stage1=args.epochs_s1,
            epochs_stage2=args.epochs_s2,
            batch_size=args.batch_size,
        ),
    )

    splits = prepare_chronological_splits(num_days=args.days, cfg=cfg)
    model, calibrator, history = train_steric_jepa(splits, cfg, device=device)

    ckpt_path = out_dir / args.checkpoint_name
    save_checkpoint(ckpt_path, model, calibrator, cfg)

    eval_casts = splits.test_casts if splits.test_casts else splits.val_casts
    p_mean, p_std, obs_t, z_all, sb_all = predict_on_casts(
        model, splits, eval_casts, cfg, device, apply_stage2=True
    )
    low, high, eff_std = calibrator.predict_intervals(p_mean, p_std, z_all, sb_all)
    metrics = compute_point_metrics(p_mean, obs_t)
    metrics["bob_rmse"] = compute_point_metrics(p_mean[sb_all == 2], obs_t[sb_all == 2])["rmse"]
    metrics["as_rmse"] = compute_point_metrics(p_mean[sb_all == 1], obs_t[sb_all == 1])["rmse"]
    metrics["crps"] = compute_gaussian_crps(p_mean, eff_std, obs_t)
    metrics["picp_90"] = compute_picp(low, high, obs_t)
    metrics["device"] = str(device)
    metrics["stage1_final_loss"] = float(history["stage1_loss"][-1]) if history["stage1_loss"] else None
    metrics["stage2_final_loss"] = float(history["stage2_loss"][-1]) if history["stage2_loss"] else None

    metrics_path = out_dir / "benchmark_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Evaluation Metrics:", json.dumps(metrics, indent=2))

    if args.push_hf:
        _upload_file_to_hf(ckpt_path, args.model_repo, "model", ckpt_path.name)
        _upload_file_to_hf(metrics_path, args.model_repo, "model", "benchmark_metrics.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle -> Hugging Face STERIC-JEPA pipeline")
    parser.add_argument("--stage", choices=["prep-data", "train"], required=True)
    parser.add_argument("--source", choices=["synthetic", "cmems"], default="synthetic")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-03-31")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--epochs-s1", type=int, default=15)
    parser.add_argument("--epochs-s2", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--basis-modes", type=int, default=8)
    parser.add_argument("--work-dir", default="checkpoints")
    parser.add_argument("--checkpoint-name", default="demo_steric_jepa_v2.pt")
    parser.add_argument("--dataset-repo", default=DEFAULT_HF_DATASET_REPO)
    parser.add_argument("--model-repo", default=DEFAULT_HF_MODEL_REPO)
    parser.add_argument("--push-hf", action="store_true", help="Upload outputs to Hugging Face Hub")
    args = parser.parse_args()

    if args.stage == "prep-data":
        run_prep_data(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
