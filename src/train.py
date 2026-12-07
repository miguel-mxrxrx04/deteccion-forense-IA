"""
Reproducible From-Scratch Training Script for Forensic AI Image Detection.

Features:
  - Strict 100% from-scratch initialization (seed=42, zero pretrained weights)
  - Automatic Mixed Precision (AMP) on NVIDIA RTX GPUs
  - Linear warmup + Cosine Annealing LR schedule
  - Early stopping on Validation AUC-ROC (or Val Loss)
  - Supports 4 ablation architectures: `rgb_only`, `srm_only`, `fft_only`, `forensic_fusion`
  - Saves best checkpoint, epoch history (JSON + CSV), and 300 DPI training curves plot

Usage:
    python -m src.train --config configs/config.yaml --architecture forensic_fusion --exp-name m4_fusion
    python -m src.train --config configs/config.yaml --architecture rgb_only --exp-name m1_rgb
    python -m src.train --config configs/config.yaml --architecture srm_only --exp-name m2_srm
    python -m src.train --config configs/config.yaml --architecture fft_only --exp-name m3_fft
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import build_dataloaders
from src.metrics import compute_forensic_metrics
from src.models import ARCH_ALIASES, build_loss, build_model, count_parameters
from src.utils import get_device, load_config, save_json, set_seed, setup_logger


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> Tuple[float, Dict[str, Any]]:
    model.train()
    running_loss = 0.0
    n_seen = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for batch in tqdm(loader, desc="Train", leave=False):
        rgb = batch["rgb"].to(device, non_blocking=True)
        fft = batch["fft"].to(device, non_blocking=True)
        raw = batch["raw"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(rgb=rgb, fft=fft, raw=raw)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        bs = len(labels)
        running_loss += float(loss.item()) * bs
        n_seen += bs
        probs = torch.sigmoid(logits.detach().float()).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())

    avg_loss = running_loss / max(1, n_seen)
    y_true = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)
    metrics = compute_forensic_metrics(y_true, y_probs)
    return avg_loss, metrics


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, Dict[str, Any], Dict[str, float]]:
    model.eval()
    running_loss = 0.0
    n_seen = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_gates: List[np.ndarray] = []

    for batch in tqdm(loader, desc="Val  ", leave=False):
        rgb = batch["rgb"].to(device, non_blocking=True)
        fft = batch["fft"].to(device, non_blocking=True)
        raw = batch["raw"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(rgb=rgb, fft=fft, raw=raw)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

        bs = len(labels)
        running_loss += float(loss.item()) * bs
        n_seen += bs
        all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        if "gates" in outputs:
            all_gates.append(outputs["gates"].float().cpu().numpy())

    avg_loss = running_loss / max(1, n_seen)
    y_true = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)
    metrics = compute_forensic_metrics(y_true, y_probs)

    mean_gates: Dict[str, float] = {}
    if all_gates and hasattr(model, "modality_names"):
        gate_vals = np.concatenate(all_gates, axis=0).mean(axis=0)
        mean_gates = {name: float(val) for name, val in zip(model.modality_names, gate_vals)}

    return avg_loss, metrics, mean_gates


def plot_training_history(history: List[Dict[str, Any]], save_path: Path, dpi: int = 300) -> None:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_auc"], label="Train AUC", marker="o", markersize=3)
    axes[1].plot(df["epoch"], df["val_auc"], label="Val AUC", marker="s", markersize=3)
    axes[1].set_title("AUC-ROC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.40, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(
        df["epoch"], df["val_eer"], label="Val EER (lower=better)", color="crimson", marker="^", markersize=3
    )
    axes[2].plot(
        df["epoch"], df["val_bal_acc"], label="Val Balanced Acc", color="teal", marker="s", markersize=3
    )
    axes[2].set_title("Val Balanced Acc & EER")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def run_training(cfg: Dict[str, Any]) -> Path:
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    cfg["model"]["pretrained"] = False  # Enforce 100% from-scratch training

    device = get_device(cfg["experiment"]["device"])
    use_amp = bool(cfg["experiment"].get("mixed_precision", True)) and device.type == "cuda"
    dpi = int(cfg.get("explainability", {}).get("dpi", 300))

    exp_name = cfg["experiment"]["name"]
    out_dir = Path(cfg["experiment"]["output_dir"]) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("train", log_file=out_dir / "train.log")

    logger.info(
        f"Experiment: {exp_name} | Arch: {cfg['model']['architecture']} (from scratch, seed={seed}) | "
        f"Device: {device} | AMP: {use_amp}"
    )

    loaders = build_dataloaders(cfg)
    logger.info(
        f"Dataset sizes -> train: {len(loaders['train'].dataset)} "
        f"{loaders['train'].dataset.class_counts()} | "
        f"val: {len(loaders['val'].dataset)} {loaders['val'].dataset.class_counts()} | "
        f"test: {len(loaders['test'].dataset)} {loaders['test'].dataset.class_counts()}"
    )

    model = build_model(cfg).to(device)
    param_stats = count_parameters(model)
    logger.info(
        f"Model parameters -> total: {param_stats['total']:,} | "
        f"trainable: {param_stats['trainable']:,} | frozen (30-SRM bank): {param_stats['frozen']:,}"
    )

    criterion = build_loss(cfg)
    t_cfg = cfg["training"]
    lr = float(t_cfg["learning_rate"])
    wd = float(t_cfg["weight_decay"])
    epochs = int(t_cfg["epochs"])
    warmup_epochs = min(int(t_cfg.get("warmup_epochs", 0)), max(0, epochs - 1))
    patience = int(t_cfg.get("early_stopping_patience", 6))
    monitor = t_cfg.get("monitor_metric", "auc")
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)

    cosine_epochs = max(1, epochs - warmup_epochs)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=lr * 0.01
    )
    if warmup_epochs > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0 / float(warmup_epochs + 1), end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )
    else:
        scheduler = cosine_sched
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)

    best_score = -np.inf if monitor == "auc" else np.inf
    epochs_no_improve = 0
    best_ckpt_path = out_dir / "best_model.pt"
    history: List[Dict[str, Any]] = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        train_loss, train_m = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, use_amp, grad_clip
        )
        val_loss, val_m, mean_gates = validate(model, loaders["val"], criterion, device, use_amp)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - ep_t0

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_auc": train_m["auc_roc"],
            "train_bal_acc": train_m["balanced_accuracy"],
            "val_loss": val_loss,
            "val_auc": val_m["auc_roc"],
            "val_bal_acc": val_m["balanced_accuracy"],
            "val_f1": val_m["f1_score"],
            "val_eer": val_m["eer"],
            "epoch_seconds": elapsed,
        }
        for k, v in mean_gates.items():
            record[f"gate_{k.lower()}"] = v
        history.append(record)

        gate_str = (
            " | Gates: " + ", ".join(f"{k}={v:.2f}" for k, v in mean_gates.items())
            if mean_gates
            else ""
        )
        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss={train_loss:.4f} AUC={train_m['auc_roc']:.4f} | "
            f"Val Loss={val_loss:.4f} AUC={val_m['auc_roc']:.4f} "
            f"BalAcc={val_m['balanced_accuracy']:.4f} EER={val_m['eer']:.4f}{gate_str}"
        )

        score = val_m["auc_roc"] if monitor == "auc" else val_loss
        if np.isnan(score):
            score = -val_loss if monitor == "auc" else val_loss
        improved = (score > best_score) if monitor == "auc" else (score < best_score)

        if improved or epoch == 1:
            best_score = score
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "val_metrics": val_m,
                    "param_stats": param_stats,
                },
                best_ckpt_path,
            )
            logger.info(f"  -> Saved best checkpoint ({monitor}={best_score:.4f}) to {best_ckpt_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping triggered after {patience} epochs without improvement.")
                break

    total_time = time.time() - start_time
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    save_json(
        {
            "experiment": exp_name,
            "architecture": cfg["model"]["architecture"],
            "from_scratch": True,
            "seed": seed,
            "param_stats": param_stats,
            "best_monitor_value": float(best_score),
            "total_training_seconds": total_time,
            "history": history,
        },
        out_dir / "training_summary.json",
    )
    plot_training_history(history, out_dir / "training_curves.png", dpi=dpi)
    logger.info(f"Training completed in {total_time / 60:.2f} min. Best model: {best_ckpt_path}")
    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a From-Scratch Forensic AI Image Detector.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        choices=list(ARCH_ALIASES.keys()),
    )
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="Cap samples for smoke test.")
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["model"]["pretrained"] = False
    if args.architecture:
        cfg["model"]["architecture"] = args.architecture
    if args.exp_name:
        cfg["experiment"]["name"] = args.exp_name
    elif args.architecture:
        cfg["experiment"]["name"] = f"forensic_{args.architecture}"
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["experiment"]["num_workers"] = args.num_workers
    if args.max_samples is not None:
        cfg["data"]["max_samples_smoke"] = args.max_samples
    if args.data_dir:
        cfg["data"]["data_dir"] = args.data_dir

    run_training(cfg)


if __name__ == "__main__":
    main()
