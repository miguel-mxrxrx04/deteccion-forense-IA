"""
Comprehensive Forensic Evaluation, Post-Processing Robustness & Cross-Generator Suite
(Single-Model & 4-Model Consolidated Ablation Mode for Native 64x64 Patches).

Evaluates trained checkpoints across:
  1. In-Domain Clean Test (`CenterCrop(64, 64)` 1:1 patch)
  2. In-Domain 4-Quadrant Native Multi-Patch Test (`4 x 64x64` non-interpolated quadrants)
  3. Post-Processing Robustness on In-Domain Test:
       - JPEG Compression: Q=90, Q=75, Q=50
       - Spatial Rescaling: 0.50x -> 1.00x (32x32 -> 64x64)
       - Gaussian Blur: sigma=1.0
  4. Zero-Shot Cross-Generator Practice 2 (`data/cross_generator_p2/`, native 64x64):
       - `OOD Pix2Pix (cGAN)` : `real_celeba` vs. `fake_pix2pix`
       - `OOD DDIM (Diff)`    : `real_celeba` vs. `fake_diffusion`
       - `OOD Cross-Gen (P2)` : `real_celeba` vs. (`fake_pix2pix` + `fake_diffusion`)

In `--consolidate` mode, evaluates all 4 ablation models (`rgb_only`, `srm_only`, `fft_only`,
`forensic_fusion`) and writes:
  - `outputs/resultados_consolidados.json`
  - `outputs/tabla_latex_resultados.tex` (formatted with `booktabs` for Overleaf)
  - `outputs/figuras_paper/fig5_comparativa_ablacion_robustez.png` (300 DPI)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import (
    build_dataloaders,
    build_degraded_loader,
    build_multipatch_loader,
    build_ood_suite_loaders,
)
from src.metrics import compute_forensic_metrics
from src.models import build_model, count_parameters
from src.utils import get_device, load_config, save_json, set_seed, setup_logger

ABLATION_ORDER = ["rgb_only", "srm_only", "fft_only", "forensic_fusion"]
MODEL_LABELS = {
    "rgb_only": "M1: RGB-Only",
    "srm_only": "M2: SRM-Only (30 HPF)",
    "fft_only": "M3: FFT-Only (2D+1D)",
    "forensic_fusion": "M4: Forensic Fusion",
}


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Run inference on standard `(B, C, H, W)` or multi-patch `(B, Q, C, H, W)` DataLoader."""
    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_gates: List[np.ndarray] = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        rgb = batch["rgb"].to(device, non_blocking=True)
        fft = batch["fft"].to(device, non_blocking=True)
        raw = batch["raw"].to(device, non_blocking=True)
        labels = batch["label"]

        is_multipatch = rgb.ndim == 5
        if is_multipatch:
            b, q, c, h, w = rgb.shape
            rgb = rgb.view(b * q, c, h, w)
            fft = fft.view(b * q, c, h, w)
            raw = raw.view(b * q, c, h, w)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(rgb=rgb, fft=fft, raw=raw)
            probs = torch.sigmoid(outputs["logits"].float())

        if is_multipatch:
            probs = probs.view(b, q).mean(dim=1)
            if "gates" in outputs:
                gates_b = outputs["gates"].float().view(b, q, -1).mean(dim=1)
                all_gates.append(gates_b.cpu().numpy())
        else:
            if "gates" in outputs:
                all_gates.append(outputs["gates"].float().cpu().numpy())

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    y_true = np.concatenate(all_labels).astype(int)
    y_probs = np.concatenate(all_probs).astype(float)

    mean_gates: Dict[str, float] = {}
    if all_gates and hasattr(model, "modality_names"):
        gate_vals = np.concatenate(all_gates, axis=0).mean(axis=0)
        mean_gates = {name: float(v) for name, v in zip(model.modality_names, gate_vals)}

    return y_true, y_probs, mean_gates


def _enrich_oracle_threshold_metrics(
    y_true: np.ndarray, y_probs: np.ndarray, metrics: Dict[str, Any]
) -> Dict[str, Any]:
    """Also compute Balanced Accuracy & F1 at the EER operating threshold for OOD calibration analysis."""
    eer_thr = float(metrics.get("eer_threshold", 0.5))
    if np.isfinite(eer_thr) and len(np.unique(y_true)) == 2:
        y_pred_eer = (y_probs >= eer_thr).astype(int)
        metrics["bal_acc_at_eer"] = float(balanced_accuracy_score(y_true, y_pred_eer))
        metrics["f1_at_eer"] = float(f1_score(y_true, y_pred_eer, zero_division=0))
    else:
        metrics["bal_acc_at_eer"] = metrics["balanced_accuracy"]
        metrics["f1_at_eer"] = metrics["f1_score"]
    return metrics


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

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Azar (AUC = 0.50)")
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    ax.set_title("Curvas ROC Forenses: In-Domain, Robustez y Cross-Generator")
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
        xticklabels=["Pred Real", "Pred IA"],
        yticklabels=["Real", "IA"],
        ax=ax,
    )
    ax.set_title(title, fontsize=9.5)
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
    ax.set_ylabel("Métrica")
    ax.set_title("Robustez ante Post-Procesado (JPEG / Reescalado) y Generalización Zero-Shot")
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
    gate_cols = [f"gate_{m.lower()}" for m in modality_names]
    if not summary_rows or not all(col in summary_rows[0] for col in gate_cols):
        return

    df = pd.DataFrame(summary_rows)
    fig, ax = plt.subplots(figsize=(9.8, 4.3))
    bottom = np.zeros(len(df))
    colors = ["#4c72b0", "#55a868", "#dd8452"]
    for idx, (m_name, col) in enumerate(zip(modality_names, gate_cols)):
        vals = df[col].values
        ax.bar(df["condition"], vals, bottom=bottom, label=m_name, color=colors[idx % len(colors)])
        bottom += vals

    ax.set_ylabel("Peso Medio de Compuerta ($g_k$)")
    ax.set_title("Adaptación Dinámica de Compuertas Multimodales por Condición")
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
    param_stats = count_parameters(model)
    arch_name = cfg["model"]["architecture"]
    logger.info(f"Loaded checkpoint: {checkpoint_path} (arch={arch_name}, epoch={ckpt.get('epoch')})")

    threshold = float(cfg["evaluation"].get("threshold", 0.5))
    loaders = build_dataloaders(cfg)

    test_conditions: List[Tuple[str, DataLoader]] = [("Clean Test", loaders["test"])]

    if bool(cfg["evaluation"].get("multi_patch_eval", True)):
        test_conditions.append(("Clean 4-Quad", build_multipatch_loader(cfg, split="test")))

    if not skip_stress:
        for q in cfg["evaluation"].get("jpeg_qualities", [90, 75, 50]):
            test_conditions.append((f"JPEG Q={q}", build_degraded_loader(cfg, "jpeg", q)))
        for scale in cfg["evaluation"].get("resize_scales", [0.5]):
            test_conditions.append((f"Resize {scale:.2f}x", build_degraded_loader(cfg, "resize", scale)))
        for sigma in cfg["evaluation"].get("blur_sigmas", [1.0]):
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
        metrics = _enrich_oracle_threshold_metrics(y_true, y_probs, metrics)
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
            "bal_acc_at_eer": metrics["bal_acc_at_eer"],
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

    payload = {
        "architecture": arch_name,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "param_stats": param_stats,
        "val_metrics_best_epoch": ckpt.get("val_metrics", {}),
        "conditions": all_results,
    }
    save_json(payload, eval_dir / "metrics_report.json")
    pd.DataFrame(summary_rows).to_csv(eval_dir / "metrics_summary.csv", index=False)

    latex_str = format_latex_table(
        summary_rows, caption=f"Evaluation, Robustness & Cross-Generator ({arch_name})"
    )
    (eval_dir / "results_table.tex").write_text(latex_str, encoding="utf-8")

    plot_roc_curves(roc_data, eval_dir / "roc_curves.png", dpi=dpi)
    plot_confusion_matrix(
        all_results["Clean Test"]["confusion_matrix"],
        title=f"Confusion Matrix - Clean Test ({arch_name})",
        save_path=eval_dir / "confusion_matrix_clean.png",
        dpi=dpi,
    )
    if "OOD Cross-Gen (P2)" in all_results:
        plot_confusion_matrix(
            all_results["OOD Cross-Gen (P2)"]["confusion_matrix"],
            title=f"Confusion Matrix - Practice 2 OOD ({arch_name})",
            save_path=eval_dir / "confusion_matrix_ood_p2.png",
            dpi=dpi,
        )
    plot_robustness_bar(summary_rows, eval_dir / "robustness_comparison.png", dpi=dpi)
    if hasattr(model, "modality_names") and len(model.modality_names) > 1:
        plot_gate_shifts(summary_rows, model.modality_names, eval_dir / "modality_gates_shift.png", dpi=dpi)

    logger.info(f"Evaluation artifacts (300 DPI) saved to {eval_dir.resolve()}")
    return payload


def _fmt_bold(val: float, best: float, higher_is_better: bool = True) -> str:
    if np.isnan(val):
        return "--"
    is_best = (val >= best - 1e-6) if higher_is_better else (val <= best + 1e-6)
    s = f"{val:.4f}"
    return rf"\textbf{{{s}}}" if is_best else s


def generate_consolidated_latex(consolidated: Dict[str, Any]) -> str:
    """
    Build publication-ready `booktabs` LaTeX tables for Overleaf covering:
      1. In-Domain Ablation (1-Patch 64x64 & 4-Quadrant Multi-Patch 64x64) + Parameter Count
      2. Post-Processing Forensic Robustness (JPEG Q=90, Q=75, Q=50 & Resize 0.50x)
      3. Zero-Shot Cross-Generator Generalization on Practice 2 (`fake_pix2pix` vs `fake_diffusion`)
    """
    models = [m for m in ABLATION_ORDER if m in consolidated["models"]]

    # --- TABLE 1: In-Domain Ablation ---
    c1 = "Clean Test"
    c4 = "Clean 4-Quad"
    best_t1 = {}
    for metric, hib in [("auc_roc", True), ("balanced_accuracy", True), ("f1_score", True), ("eer", False)]:
        vals = [consolidated["models"][m]["conditions"][c1][metric] for m in models]
        best_t1[metric] = max(vals) if hib else min(vals)
    has_4q = all(c4 in consolidated["models"][m]["conditions"] for m in models)
    best_4q_auc = (
        max(consolidated["models"][m]["conditions"][c4]["auc_roc"] for m in models) if has_4q else 0.0
    )

    lines: List[str] = [
        "% ==============================================================================",
        "% Tablas LaTeX generadas automáticamente (booktabs) — Proyecto Final UPM",
        "% Copiar y pegar en Overleaf (requiere \\usepackage{booktabs})",
        "% ==============================================================================",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Estudio de ablación \textit{in-domain} sobre GenImage (Stable Diffusion v1.4, parches nativos $64\times64$, $N=1\,500$). Todos los modelos entrenados desde cero (\texttt{seed=42}).}",
        r"\label{tab:ablation_indomain}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Modelo (Rama) & \#Parám. & AUC-ROC $\uparrow$ & Bal. Acc. $\uparrow$ & F1-Score $\uparrow$ & EER $\downarrow$ & AUC (4-Quad) $\uparrow$ \\",
        r"\midrule",
    ]
    for m in models:
        m_data = consolidated["models"][m]
        d1 = m_data["conditions"][c1]
        p_m = m_data["param_stats"]["total"] / 1e6
        auc_4q_str = (
            _fmt_bold(m_data["conditions"][c4]["auc_roc"], best_4q_auc, True) if has_4q else "--"
        )
        lines.append(
            f"{MODEL_LABELS.get(m, m)} & {p_m:.2f}\\,M & "
            f"{_fmt_bold(d1['auc_roc'], best_t1['auc_roc'], True)} & "
            f"{_fmt_bold(d1['balanced_accuracy'], best_t1['balanced_accuracy'], True)} & "
            f"{_fmt_bold(d1['f1_score'], best_t1['f1_score'], True)} & "
            f"{_fmt_bold(d1['eer'], best_t1['eer'], False)} & "
            f"{auc_4q_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # --- TABLE 2: Robustness (JPEG Q=90, Q=75, Q=50 & Resize 0.50x) ---
    rob_conds = [
        ("Clean Test", "Limpio"),
        ("JPEG Q=90", "JPEG $Q{=}90$"),
        ("JPEG Q=75", "JPEG $Q{=}75$"),
        ("JPEG Q=50", "JPEG $Q{=}50$"),
        ("Resize 0.50x", "Reesc. $0.5\\times$"),
    ]
    rob_conds = [(k, lbl) for k, lbl in rob_conds if k in consolidated["models"][models[0]]["conditions"]]

    best_rob_auc = {
        k: max(consolidated["models"][m]["conditions"][k]["auc_roc"] for m in models)
        for k, _ in rob_conds
    }
    best_rob_eer = {
        k: min(consolidated["models"][m]["conditions"][k]["eer"] for m in models)
        for k, _ in rob_conds
    }

    col_spec = "l" + "c" * len(rob_conds)
    header_cols = " & ".join(lbl for _, lbl in rob_conds)
    lines.extend(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\caption{Test de robustez forense ante degradaciones post-procesado sobre Test \textit{In-Domain} ($64\times64$ nativo). Se reporta AUC-ROC $\uparrow$ (arriba) y EER $\downarrow$ (abajo).}",
            r"\label{tab:robustness}",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            rf"Modelo (AUC-ROC $\uparrow$ / EER $\downarrow$) & {header_cols} \\",
            r"\midrule",
        ]
    )
    for m in models:
        conds = consolidated["models"][m]["conditions"]
        auc_cells = " & ".join(
            _fmt_bold(conds[k]["auc_roc"], best_rob_auc[k], True) for k, _ in rob_conds
        )
        lines.append(f"{MODEL_LABELS.get(m, m)} (AUC) & {auc_cells} \\\\")
    lines.append(r"\midrule")
    for m in models:
        conds = consolidated["models"][m]["conditions"]
        eer_cells = " & ".join(
            _fmt_bold(conds[k]["eer"], best_rob_eer[k], False) for k, _ in rob_conds
        )
        lines.append(f"{MODEL_LABELS.get(m, m)} (EER) & {eer_cells} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # --- TABLE 3: Zero-Shot Cross-Generator Practice 2 ---
    ood_keys = [
        ("OOD Pix2Pix (cGAN)", "CelebA vs. Pix2Pix (cGAN)"),
        ("OOD DDIM (Diff)", "CelebA vs. DDIM (Difusión)"),
        ("OOD Cross-Gen (P2)", "Práctica 2 Global ($N{=}108$)"),
    ]
    ood_keys = [(k, lbl) for k, lbl in ood_keys if k in consolidated["models"][models[0]]["conditions"]]
    if ood_keys:
        lines.extend(
            [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\small",
                r"\caption{Generalización \textit{zero-shot cross-generator} sobre los generadores propios de la Práctica 2 a resolución nativa $64\times64$ (entrenados sobre CelebAMask-HQ).}",
                r"\label{tab:cross_generator_p2}",
                r"\begin{tabular}{llcccc}",
                r"\toprule",
                r"Subconjunto OOD & Modelo & AUC-ROC $\uparrow$ & Bal. Acc. $\uparrow$ & F1-Score $\uparrow$ & EER $\downarrow$ \\",
                r"\midrule",
            ]
        )
        for idx_k, (k, lbl) in enumerate(ood_keys):
            b_auc = max(consolidated["models"][m]["conditions"][k]["auc_roc"] for m in models)
            b_ba = max(consolidated["models"][m]["conditions"][k]["balanced_accuracy"] for m in models)
            b_f1 = max(consolidated["models"][m]["conditions"][k]["f1_score"] for m in models)
            b_eer = min(consolidated["models"][m]["conditions"][k]["eer"] for m in models)
            for idx_m, m in enumerate(models):
                d = consolidated["models"][m]["conditions"][k]
                sub_col = lbl if idx_m == 0 else ""
                lines.append(
                    f"{sub_col} & {MODEL_LABELS.get(m, m)} & "
                    f"{_fmt_bold(d['auc_roc'], b_auc, True)} & "
                    f"{_fmt_bold(d['balanced_accuracy'], b_ba, True)} & "
                    f"{_fmt_bold(d['f1_score'], b_f1, True)} & "
                    f"{_fmt_bold(d['eer'], b_eer, False)} \\\\"
                )
            if idx_k < len(ood_keys) - 1:
                lines.append(r"\midrule")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    return "\n".join(lines)


def plot_consolidated_ablation_figure(
    consolidated: Dict[str, Any], save_path: Path, dpi: int = 300
) -> None:
    """Create a 2-panel 300 DPI comparative figure across all 4 ablation models."""
    models = [m for m in ABLATION_ORDER if m in consolidated["models"]]
    if not models:
        return

    palette = {
        "rgb_only": "#4c72b0",
        "srm_only": "#55a868",
        "fft_only": "#dd8452",
        "forensic_fusion": "#c44e52",
    }
    markers = {"rgb_only": "o", "srm_only": "s", "fft_only": "^", "forensic_fusion": "D"}

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left panel: JPEG & Resize robustness decay curves (AUC-ROC)
    rob_order = ["Clean Test", "JPEG Q=90", "JPEG Q=75", "JPEG Q=50", "Resize 0.50x"]
    rob_order = [c for c in rob_order if c in consolidated["models"][models[0]]["conditions"]]
    x_idx = np.arange(len(rob_order))
    for m in models:
        ys = [consolidated["models"][m]["conditions"][c]["auc_roc"] for c in rob_order]
        lw = 2.6 if m == "forensic_fusion" else 1.9
        axes[0].plot(
            x_idx,
            ys,
            marker=markers.get(m, "o"),
            linewidth=lw,
            color=palette.get(m),
            label=MODEL_LABELS.get(m, m),
        )
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(rob_order, rotation=20, ha="right")
    axes[0].set_ylabel("AUC-ROC")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_title("A) Robustez ante Compresión JPEG y Reescalado (64x64)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Right panel: In-Domain vs Zero-Shot Cross-Generator (Pix2Pix vs DDIM)
    bar_conds = ["Clean Test", "Clean 4-Quad", "OOD Pix2Pix (cGAN)", "OOD DDIM (Diff)"]
    bar_conds = [c for c in bar_conds if c in consolidated["models"][models[0]]["conditions"]]
    xb = np.arange(len(bar_conds))
    width = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        vals = [consolidated["models"][m]["conditions"][c]["auc_roc"] for c in bar_conds]
        offset = (i - (len(models) - 1) / 2.0) * width
        axes[1].bar(
            xb + offset,
            vals,
            width=width,
            color=palette.get(m),
            label=MODEL_LABELS.get(m, m),
            alpha=0.92,
        )
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1.0, alpha=0.5)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(bar_conds, rotation=20, ha="right")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_ylim(0.35, 1.04)
    axes[1].set_title("B) Ablación In-Domain vs. Zero-Shot Cross-Generator (Práctica 2)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def run_consolidated_evaluation(
    output_root: Path = Path("outputs"),
    override_config: Optional[str] = None,
    ood_dir: Optional[str] = None,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate all 4 trained ablation models and write consolidated JSON, LaTeX, and 300 DPI chart."""
    logger = setup_logger("consolidate")
    models_payload: Dict[str, Any] = {}

    for arch in ABLATION_ORDER:
        ckpt_path = output_root / arch / "best_model.pt"
        if not ckpt_path.exists():
            logger.warning(f"Checkpoint not found for '{arch}' at {ckpt_path}; skipping.")
            continue
        logger.info(f"=== Evaluating ablation model: {arch} ({ckpt_path}) ===")
        res = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            override_config=override_config,
            ood_dir=ood_dir,
            num_workers=num_workers,
        )
        # Attach training summary metadata if present
        train_sum_path = output_root / arch / "training_summary.json"
        if train_sum_path.exists():
            import json

            train_meta = json.loads(train_sum_path.read_text(encoding="utf-8"))
            res["total_training_seconds"] = train_meta.get("total_training_seconds")
            res["epochs_trained"] = len(train_meta.get("history", []))
        models_payload[arch] = res

    consolidated = {
        "project": "Detección Forense de Imágenes Generadas por IA — Métodos Generativos (ETSISI - UPM)",
        "native_patch_resolution": "64x64 (1:1 pixel lattice, zero pre-resizing)",
        "seed": 42,
        "from_scratch": True,
        "in_domain_dataset": "data/genimage_sd14_stratified (8000 train / 1500 val / 1500 test)",
        "cross_generator_dataset": "data/cross_generator_p2 (28 real_celeba / 18 fake_pix2pix / 62 fake_diffusion)",
        "models": models_payload,
    }

    json_out = output_root / "resultados_consolidados.json"
    tex_out = output_root / "tabla_latex_resultados.tex"
    save_json(consolidated, json_out)

    latex_doc = generate_consolidated_latex(consolidated)
    tex_out.write_text(latex_doc, encoding="utf-8")

    paper_figs_dir = output_root / "figuras_paper"
    plot_consolidated_ablation_figure(
        consolidated, paper_figs_dir / "fig5_comparativa_ablacion_robustez.png", dpi=300
    )

    logger.info(f"Saved consolidated JSON -> {json_out.resolve()}")
    logger.info(f"Saved booktabs LaTeX tables -> {tex_out.resolve()}")
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate forensic model(s) & run stress tests.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to single best_model.pt")
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="Evaluate all 4 ablation models in outputs/ and write consolidated JSON & LaTeX tables.",
    )
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--config", type=str, default=None, help="Optional override config.yaml")
    parser.add_argument("--ood-dir", type=str, default=None, help="Optional custom OOD folder")
    parser.add_argument("--skip-stress", action="store_true", help="Only evaluate clean test split.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    if args.consolidate:
        run_consolidated_evaluation(
            output_root=Path(args.output_root),
            override_config=args.config,
            ood_dir=args.ood_dir,
            num_workers=args.num_workers,
        )
    elif args.checkpoint:
        evaluate_checkpoint(
            checkpoint_path=Path(args.checkpoint),
            override_config=args.config,
            ood_dir=args.ood_dir,
            skip_stress=args.skip_stress,
            max_samples=args.max_samples,
            num_workers=args.num_workers,
        )
    else:
        raise ValueError("Provide either --checkpoint <path> or --consolidate.")


if __name__ == "__main__":
    main()
