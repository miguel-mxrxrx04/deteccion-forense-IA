"""
Comprehensive Forensic Evaluation, Post-Processing Robustness & Cross-Generator Suite.

Evaluates a trained checkpoint across:
  1. Clean In-Domain Test Split (AUC-ROC, Balanced Acc, F1-Score, EER, Confusion Matrix)
  2. JPEG Compression Degradation (Q=90, Q=75, Q=50)
  3. Spatial Resizing Degradation (0.75x, 0.50x downscale-upscale)
  4. Gaussian Blur Degradation (sigma=1.0, 2.0)
  5. Zero-Shot Cross-Generator Practice 2 Splits (`real_celeba` vs `fake_pix2pix` cGAN & `fake_diffusion` DDIM)

Generates 300 DPI publication-ready figures and a LaTeX-ready summary table (`results_table.tex`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import build_dataloaders, build_degraded_loader, build_ood_suite_loaders
from src.metrics import compute_forensic_metrics
from src.models import build_model
from src.utils import get_device, load_config, save_json, set_seed, setup_logger


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_gates: List[np.ndarray] = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        rgb = batch["rgb"].to(device, non_blocking=True)
        fft = batch["fft"].to(device, non_blocking=True)
        raw = batch["raw"].to(device, non_blocking=True)
        labels = batch["label"]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(rgb=rgb, fft=fft, raw=raw)
            probs = torch.sigmoid(outputs["logits"].float()).cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels.numpy())
        if "gates" in outputs:
            all_gates.append(outputs["gates"].float().cpu().numpy())

    y_true = np.concatenate(all_labels).astype(int)
    y_probs = np.concatenate(all_probs).astype(float)

    mean_gates: Dict[str, float] = {}
    if all_gates and hasattr(model, "modality_names"):
        gate_vals = np.concatenate(all_gates, axis=0).mean(axis=0)
        mean_gates = {name: float(v) for name, v in zip(model.modality_names, gate_vals)}

    return y_true, y_probs, mean_gates


def plot_roc_curves(
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: Path,
    dpi: int = 300,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for label, (y_true, y_probs, auc_val) in roc_data.items():
        if len(np.unique(y_true)) < 2 or np.isnan(auc_val):
            continue
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{label} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("Forensic Detection ROC Curves: Robustness & Cross-Generator")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def plot_confusion_matrix(
    cm_dict: Dict[str, int], title: str, save_path: Path, dpi: int = 300
) -> None:
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Real", "Pred AI-Fake"],
        yticklabels=["True Real", "True AI-Fake"],
        ax=ax,
    )
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def plot_robustness_bar(summary_rows: List[Dict[str, Any]], save_path: Path, dpi: int = 300) -> None:
    df = pd.DataFrame(summary_rows)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(df))
    w = 0.36
    ax.bar(x - w / 2, df["auc_roc"], width=w, label="AUC-ROC", color="#1f77b4")
    ax.bar(x + w / 2, df["balanced_accuracy"], width=w, label="Balanced Acc", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(df["condition"], rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(0.35, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Robustness under Post-Processing (JPEG / Resize / Blur) & Zero-Shot Cross-Generator")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def plot_gate_shifts(
    summary_rows: List[Dict[str, Any]],
    modality_names: List[str],
    save_path: Path,
    dpi: int = 300,
) -> None:
    """Visualize how GatedAttentionFusion dynamically reweights RGB / SRM / FFT across conditions."""
    gate_cols = [f"gate_{m.lower()}" for m in modality_names]
    if not summary_rows or not all(col in summary_rows[0] for col in gate_cols):
        return

    df = pd.DataFrame(summary_rows)
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    bottom = np.zeros(len(df))
    colors = ["#4c72b0", "#55a868", "#dd8452"]
    for idx, (m_name, col) in enumerate(zip(modality_names, gate_cols)):
        vals = df[col].values
        ax.bar(df["condition"], vals, bottom=bottom, label=m_name, color=colors[idx % len(colors)])
        bottom += vals

    ax.set_ylabel("Mean Attention Gate Weight")
    ax.set_title("Adaptive Modality Gate Weights across Degradations & Generators")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=28, ha="right", fontsize=8.5)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def format_latex_table(rows: List[Dict[str, Any]], caption: str = "Forensic Robustness Results") -> str:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Condition & AUC-ROC $\uparrow$ & Bal. Acc $\uparrow$ & F1-Score $\uparrow$ & EER $\downarrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        cond = str(r["condition"]).replace("_", r"\_")
        lines.append(
            f"{cond} & {r['auc_roc']:.4f} & {r['balanced_accuracy']:.4f} & "
            f"{r['f1_score']:.4f} & {r['eer']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def evaluate_checkpoint(
    checkpoint_path: Path,
    override_config: str | None = None,
    ood_dir: str | None = None,
    skip_stress: bool = False,
    max_samples: int | None = None,
    num_workers: int | None = None,
) -> Dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = load_config(override_config) if override_config else dict(ckpt["config"])

    cfg["model"] = dict(cfg["model"])
    cfg["model"]["pretrained"] = False
    cfg["data"] = dict(cfg["data"])
    cfg["experiment"] = dict(cfg["experiment"])

    if max_samples is not None:
        cfg["data"]["max_samples_smoke"] = max_samples
    if num_workers is not None:
        cfg["experiment"]["num_workers"] = num_workers

    set_seed(int(cfg["experiment"]["seed"]))
    device = get_device(cfg["experiment"]["device"])
    use_amp = bool(cfg["experiment"].get("mixed_precision", True)) and device.type == "cuda"
    dpi = int(cfg.get("explainability", {}).get("dpi", 300))

    eval_dir = checkpoint_path.parent / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("evaluate", log_file=eval_dir / "evaluate.log")

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded checkpoint: {checkpoint_path} (arch={cfg['model']['architecture']})")

    threshold = float(cfg["evaluation"].get("threshold", 0.5))
    loaders = build_dataloaders(cfg)

    test_conditions: List[Tuple[str, DataLoader]] = [("Clean Test", loaders["test"])]

    if not skip_stress:
        for q in cfg["evaluation"].get("jpeg_qualities", [90, 75, 50]):
            test_conditions.append((f"JPEG Q={q}", build_degraded_loader(cfg, "jpeg", q)))
        for scale in cfg["evaluation"].get("resize_scales", [0.75, 0.5]):
            test_conditions.append((f"Resize {scale:.2f}x", build_degraded_loader(cfg, "resize", scale)))
        for sigma in cfg["evaluation"].get("blur_sigmas", [1.0, 2.0]):
            test_conditions.append((f"Blur sigma={sigma}", build_degraded_loader(cfg, "blur", sigma)))

    ood_suite = build_ood_suite_loaders(cfg, ood_dir=ood_dir)
    for ood_name, ood_loader in ood_suite.items():
        test_conditions.append((ood_name, ood_loader))
        logger.info(f"Registered OOD split '{ood_name}' ({len(ood_loader.dataset)} images).")

    all_results: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    for cond_name, loader in test_conditions:
        y_true, y_probs, mean_gates = predict_loader(model, loader, device, use_amp=use_amp)
        metrics = compute_forensic_metrics(y_true, y_probs, threshold=threshold)
        metrics["gates"] = mean_gates
        all_results[cond_name] = metrics
        roc_data[cond_name] = (y_true, y_probs, metrics["auc_roc"])

        row = {
            "condition": cond_name,
            "auc_roc": metrics["auc_roc"],
            "pr_auc": metrics["pr_auc"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "f1_score": metrics["f1_score"],
            "eer": metrics["eer"],
            "eer_threshold": metrics["eer_threshold"],
            "num_samples": metrics["num_samples"],
        }
        for k, v in mean_gates.items():
            row[f"gate_{k.lower()}"] = v
        summary_rows.append(row)

        logger.info(
            f"[{cond_name:18s}] AUC={metrics['auc_roc']:.4f} | "
            f"BalAcc={metrics['balanced_accuracy']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | EER={metrics['eer']:.4f}"
        )

    save_json(all_results, eval_dir / "metrics_report.json")
    pd.DataFrame(summary_rows).to_csv(eval_dir / "metrics_summary.csv", index=False)

    latex_str = format_latex_table(
        summary_rows, caption=f"Evaluation, Robustness & Cross-Generator ({cfg['model']['architecture']})"
    )
    (eval_dir / "results_table.tex").write_text(latex_str, encoding="utf-8")

    plot_roc_curves(roc_data, eval_dir / "roc_curves.png", dpi=dpi)
    plot_confusion_matrix(
        all_results["Clean Test"]["confusion_matrix"],
        title=f"Confusion Matrix - Clean Test ({cfg['model']['architecture']})",
        save_path=eval_dir / "confusion_matrix_clean.png",
        dpi=dpi,
    )
    if "OOD Cross-Gen (P2)" in all_results:
        plot_confusion_matrix(
            all_results["OOD Cross-Gen (P2)"]["confusion_matrix"],
            title=f"Confusion Matrix - Zero-Shot Practice 2 ({cfg['model']['architecture']})",
            save_path=eval_dir / "confusion_matrix_ood_p2.png",
            dpi=dpi,
        )
    plot_robustness_bar(summary_rows, eval_dir / "robustness_comparison.png", dpi=dpi)
    if hasattr(model, "modality_names") and len(model.modality_names) > 1:
        plot_gate_shifts(summary_rows, model.modality_names, eval_dir / "modality_gates_shift.png", dpi=dpi)

    logger.info(f"Evaluation artifacts (300 DPI) saved to {eval_dir.resolve()}")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate forensic model & run stress tests.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--config", type=str, default=None, help="Optional override config.yaml")
    parser.add_argument("--ood-dir", type=str, default=None, help="Optional custom OOD folder")
    parser.add_argument("--skip-stress", action="store_true", help="Only evaluate clean test split.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=Path(args.checkpoint),
        override_config=args.config,
        ood_dir=args.ood_dir,
        skip_stress=args.skip_stress,
        max_samples=args.max_samples,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
