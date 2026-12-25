"""Kaggle CPU/GPU runner syncing real/synthetic datasets & GPU weights with Hugging Face Hub.

Usage inside Kaggle Notebook:
  # 1a) CPU Real Satellite + Argo Prep -> pushes muth45u/nio-steric-cache
  python kaggle/kaggle_pipeline.py --stage prep-data --source cmems --start-date 2023-01-01 --end-date 2023-03-31 --push-hf

  # 1b) Or CPU Synthetic Prep -> pushes muth45u/nio-steric-cache
  python kaggle/kaggle_pipeline.py --stage prep-data --source synthetic --days 90 --push-hf

  # 2) T4 GPU Training (auto-loads cached NPZ from muth45u/nio-steric-cache) -> pushes muth45u/oceanembed-steric-jepa
  python kaggle/kaggle_pipeline.py --stage train --data-source auto --epochs-s1 25 --epochs-s2 15 --hidden-dim 64 --basis-modes 12 --push-hf
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional
import numpy as np
import torch

from steric_jepa.config import ModelConfig, ProjectConfig, TrainingConfig
from steric_jepa.data.real_nio import (
    build_real_nio_splits,
    load_prepared_splits_npz,
    save_prepared_splits_npz,
)
from steric_jepa.physics.ocean_metrics import (
    compute_gaussian_crps,
    compute_picp,
    compute_point_metrics,
)
from steric_jepa.training.evaluate import prepare_chronological_splits
from steric_jepa.training.train import PreparedSplits, predict_on_casts, save_checkpoint, train_steric_jepa


DEFAULT_HF_DATASET_REPO = "muth45u/nio-steric-cache"
DEFAULT_HF_MODEL_REPO = "muth45u/oceanembed-steric-jepa"


def _get_hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception:
        return None


def _inject_kaggle_secrets_to_env() -> None:
    """Load optional CMEMS & Earthdata credentials from Kaggle Secrets into os.environ."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
    except Exception:
        return
    for key in (
        "COPERNICUSMARINE_SERVICE_USERNAME",
        "COPERNICUSMARINE_SERVICE_PASSWORD",
        "EARTHDATA_USERNAME",
        "EARTHDATA_PASSWORD",
        "HF_TOKEN",
    ):
        if key not in os.environ:
            try:
                val = client.get_secret(key)
                if val:
                    os.environ[key] = val.strip()
            except Exception:
                pass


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
    prefix = "datasets/" if repo_type == "dataset" else ""
    print(f"Uploaded {local_path.name} -> https://huggingface.co/{prefix}{repo_id}")


def _download_hf_dataset_archive(dataset_repo: str, work_dir: Path) -> Optional[Path]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    token = _get_hf_token()
    try:
        manifest_file = hf_hub_download(
            repo_id=dataset_repo,
            filename="dataset_manifest.json",
            repo_type="dataset",
            local_dir=str(work_dir),
            token=token,
        )
        manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
        archive_name = manifest.get("archive")
        if not archive_name:
            return None
        archive_file = hf_hub_download(
            repo_id=dataset_repo,
            filename=archive_name,
            repo_type="dataset",
            local_dir=str(work_dir),
            token=token,
        )
        return Path(archive_file)
    except Exception as exc:
        print(f"Note: could not load HF dataset cache from {dataset_repo} ({exc})")
        return None


def run_prep_data(args: argparse.Namespace) -> None:
    _inject_kaggle_secrets_to_env()
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig()

    if args.source == "cmems":
        from steric_jepa.data.download import (
            download_argo_profiles_nio,
            download_cmems_products,
            download_nasa_winds_currents,
        )

        raw_dir = out_dir / "raw_nc"
        download_cmems_products(raw_dir, args.start_date, args.end_date, cfg.domain)
        download_argo_profiles_nio(raw_dir / "argo_nio.nc", args.start_date, args.end_date, cfg.domain)
        if os.environ.get("EARTHDATA_USERNAME") and os.environ.get("EARTHDATA_PASSWORD"):
            download_nasa_winds_currents(raw_dir, args.start_date, args.end_date, cfg.domain)
        else:
            print("Note: EARTHDATA_USERNAME/PASSWORD not set; skipping optional CCMP/OSCAR download.")

        splits = build_real_nio_splits(raw_dir, cfg=cfg)
        archive_name = f"nio_splits_cmems_{args.start_date}_{args.end_date}.npz"
        cache_npz = out_dir / archive_name
        save_prepared_splits_npz(splits, cache_npz)
        manifest = {
            "source": "cmems+argo",
            "start_date": args.start_date,
            "end_date": args.end_date,
            "num_days": int(splits.x_norm.shape[0]),
            "n_train_casts": len(splits.train_casts),
            "n_val_casts": len(splits.val_casts),
            "n_test_casts": len(splits.test_casts),
            "archive": archive_name,
        }
    else:
        splits = prepare_chronological_splits(num_days=args.days, cfg=cfg)
        archive_name = f"nio_splits_{args.days}d.npz"
        cache_npz = out_dir / archive_name
        save_prepared_splits_npz(splits, cache_npz)
        manifest = {
            "source": "synthetic_nio",
            "num_days": args.days,
            "n_train_casts": len(splits.train_casts),
            "n_val_casts": len(splits.val_casts),
            "n_test_casts": len(splits.test_casts),
            "archive": archive_name,
        }

    meta_path = out_dir / "dataset_manifest.json"
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared complete PreparedSplits archive at {cache_npz} ({cache_npz.stat().st_size / 1e6:.2f} MB)")
    if args.push_hf:
        _upload_file_to_hf(cache_npz, args.dataset_repo, "dataset", cache_npz.name)
        _upload_file_to_hf(meta_path, args.dataset_repo, "dataset", "dataset_manifest.json")


def _resolve_training_splits(args: argparse.Namespace, cfg: ProjectConfig, out_dir: Path) -> tuple[PreparedSplits, str]:
    if args.data_source in ("hf-cache", "auto"):
        archive_path = _download_hf_dataset_archive(args.dataset_repo, out_dir)
        if archive_path and archive_path.exists():
            splits = load_prepared_splits_npz(archive_path)
            if len(splits.train_casts) > 0 or len(splits.test_casts) > 0:
                print(f"Loaded cached splits from Hugging Face archive {archive_path.name} ({splits.x_norm.shape[0]} days)")
                return splits, f"hf-cache:{archive_path.name}"
            if args.data_source == "hf-cache":
                return splits, f"hf-cache:{archive_path.name}"
            print("Note: cached NPZ had no packed Argo casts; regenerating full splits locally.")

    if args.data_source == "real":
        raw_dir = Path(args.raw_dir)
        splits = build_real_nio_splits(raw_dir, cfg=cfg)
        return splits, f"real:{raw_dir.name}"

    splits = prepare_chronological_splits(num_days=args.days, cfg=cfg)
    return splits, f"synthetic:{args.days}d"


def run_train(args: argparse.Namespace) -> None:
    _inject_kaggle_secrets_to_env()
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

    splits, data_tag = _resolve_training_splits(args, cfg, out_dir)
    use_amp = (device.type == "cuda") and (not args.no_amp)
    model, calibrator, history = train_steric_jepa(
        splits, cfg, device=device, use_amp=use_amp, use_cosine_lr=True
    )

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
    metrics["data_source"] = data_tag
    metrics["hidden_dim"] = args.hidden_dim
    metrics["basis_modes"] = args.basis_modes
    metrics["n_test_casts"] = len(eval_casts)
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
    parser.add_argument("--data-source", choices=["auto", "hf-cache", "real", "synthetic"], default="auto")
    parser.add_argument("--raw-dir", default="checkpoints/raw_nc")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-03-31")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--epochs-s1", type=int, default=25)
    parser.add_argument("--epochs-s2", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--basis-modes", type=int, default=12)
    parser.add_argument("--no-amp", action="store_true")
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
