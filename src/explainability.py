"""
Forensic Explainability & Spectral Analysis Module (300 DPI Scientific Figures).

Produces publication-ready figures for the UPM LaTeX report & oral defense:
  1. `average_2d_fft_spectra.png` (300 DPI): Mean 2D FFT Log-Magnitude (`fftshift`) for
     Real vs. AI-Generated (Stable Diffusion v1.4) + Spectral Difference Map.
  2. `azimuthal_frequency_profile.png` (300 DPI): 1D Azimuthal (Radial) Power Spectrum Roll-Off
     comparison with +/- 1 std bands.
  3. `cross_generator_p2_spectra.png` (300 DPI): Zero-Shot Cross-Generator spectral comparison
     across Practice 2 (`real_celeba` vs. `fake_pix2pix` cGAN checkerboard harmonics vs.
     `fake_diffusion` DDIM high-frequency roll-off).
  4. `srm_30_filter_bank.png` (300 DPI): Visual atlas of all 30 canonical 5x5 SRM high-pass filters.
  5. `forensic_gradcam_gallery.png` (300 DPI): 4-column diagnostic gallery
     (RGB | 2D FFT Log-Spectrum | 30-SRM Residual | Grad-CAM + Modality Gate Weights).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import build_dataloaders, compute_azimuthal_average, compute_fft_log_spectrum
from src.models import SRMFilterLayer, build_30_srm_kernels, build_model
from src.utils import get_device, load_config, save_json, set_seed, setup_logger


class ForensicGradCAM:
    """
    Hook-based Grad-CAM compatible with `rgb_only`, `srm_only`, `fft_only`, and `forensic_fusion`.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out) -> None:
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
        raw: torch.Tensor,
        target_size: Tuple[int, int] = (256, 256),
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        outputs = self.model(rgb=rgb, fft=fft, raw=raw)
        logit = outputs["logits"][0]
        prob_fake = float(torch.sigmoid(logit).item())

        logit.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        gates = outputs["gates"][0].detach().cpu().numpy() if "gates" in outputs else None
        return cam_np, prob_fake, gates


def overlay_heatmap(rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image."""
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * colored.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def plot_srm_30_bank(save_path: Path, dpi: int = 300) -> None:
    """Plot the complete 5x6 atlas of the 30 canonical 5x5 SRM high-pass filters."""
    bank = build_30_srm_kernels()  # (30, 5, 5)
    titles = (
        [f"1st-Ord #{i+1}" for i in range(8)]
        + [f"2nd-Ord #{i+1}" for i in range(4)]
        + [f"3rd-Ord #{i+1}" for i in range(8)]
        + ["SQUARE 3x3", "SQUARE 5x5"]
        + [f"EDGE 3x3 #{i+1}" for i in range(4)]
        + [f"EDGE 5x5 #{i+1}" for i in range(4)]
    )

    fig, axes = plt.subplots(5, 6, figsize=(12.5, 9.8))
    for idx, (ax, kernel, title) in enumerate(zip(axes.flat, bank, titles)):
        vmax = float(np.max(np.abs(kernel)))
        ax.imshow(kernel, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"F{idx+1:02d}: {title}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Canonical 30-Filter Spatial Rich Model (SRM) Zero-Sum High-Pass Bank (5x5)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def analyze_average_spectra(
    loader: DataLoader,
    save_dir: Path,
    max_samples: int = 500,
    dpi: int = 300,
) -> Dict[str, float]:
    """
    Compute and plot at 300 DPI:
      1. Mean 2D FFT Log-Magnitude Spectrum for Real vs. AI-Generated images & difference map.
      2. 1D Azimuthal (Radial) Frequency Profile showing high-frequency roll-off & periodic peaks.
    """
    real_specs: List[np.ndarray] = []
    fake_specs: List[np.ndarray] = []
    real_radials: List[np.ndarray] = []
    fake_radials: List[np.ndarray] = []
    radii: Optional[np.ndarray] = None

    for batch in loader:
        ffts = batch["fft"].numpy()
        labels = batch["label"].numpy()
        for spec, lbl in zip(ffts, labels):
            spec_gray = spec.mean(axis=0)
            r_norm, profile = compute_azimuthal_average(spec_gray)
            radii = r_norm
            if int(lbl) == 0 and len(real_specs) < max_samples:
                real_specs.append(spec_gray)
                real_radials.append(profile)
            elif int(lbl) == 1 and len(fake_specs) < max_samples:
                fake_specs.append(spec_gray)
                fake_radials.append(profile)
        if len(real_specs) >= max_samples and len(fake_specs) >= max_samples:
            break

    mean_real = np.mean(real_specs, axis=0)
    mean_fake = np.mean(fake_specs, axis=0)
    diff_spec = mean_fake - mean_real

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    vmin = min(mean_real.min(), mean_fake.min())
    vmax = max(mean_real.max(), mean_fake.max())

    im0 = axes[0].imshow(mean_real, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Mean 2D FFT Spectrum - Real (n={len(real_specs)})")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(mean_fake, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Mean 2D FFT Spectrum - AI SD v1.4 (n={len(fake_specs)})")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    abs_max = max(abs(diff_spec.min()), abs(diff_spec.max()), 1e-6)
    im2 = axes[2].imshow(diff_spec, cmap="coolwarm", vmin=-abs_max, vmax=abs_max)
    axes[2].set_title("Spectral Difference (AI - Real)")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_dir / "average_2d_fft_spectra.png", dpi=dpi)
    plt.close(fig)

    real_rad_arr = np.asarray(real_radials)
    fake_rad_arr = np.asarray(fake_radials)
    real_mean, real_std = real_rad_arr.mean(axis=0), real_rad_arr.std(axis=0)
    fake_mean, fake_std = fake_rad_arr.mean(axis=0), fake_rad_arr.std(axis=0)

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    assert radii is not None
    ax.plot(radii, real_mean, label="Real Photographs", color="#1f77b4", linewidth=2.2)
    ax.fill_between(radii, real_mean - real_std, real_mean + real_std, color="#1f77b4", alpha=0.18)

    ax.plot(radii, fake_mean, label="AI-Generated (SD v1.4)", color="#d62728", linewidth=2.2)
    ax.fill_between(radii, fake_mean - fake_std, fake_mean + fake_std, color="#d62728", alpha=0.18)

    ax.set_xlabel("Normalized Spatial Frequency $r / f_{\\mathrm{Nyquist}} \\in [0, 1]$")
    ax.set_ylabel("Standardized Log-Magnitude Spectrum")
    ax.set_title("1D Azimuthal Radial Decay Profile: Real vs. Latent Diffusion")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "azimuthal_frequency_profile.png", dpi=dpi)
    plt.close(fig)

    hf_mask = radii >= 0.7
    hf_gap = float(np.mean(fake_mean[hf_mask] - real_mean[hf_mask]))
    return {
        "n_real_analyzed": len(real_specs),
        "n_ai_analyzed": len(fake_specs),
        "high_freq_spectral_gap_ai_minus_real": hf_gap,
    }


def analyze_practice2_cross_spectra(
    ood_dir: Path,
    save_dir: Path,
    native_p2_size: int = 64,
    dpi: int = 300,
) -> Optional[Dict[str, float]]:
    """
    Compare 2D FFT Log-Magnitude & 1D Azimuthal Profiles across Practice 2 subsets
    at their true native 64x64 generator pixel lattice (avoiding upsampling Sinc lobes):
      - `real_celeba`     (Real CelebAMask-HQ 64x64)
      - `fake_pix2pix`    (cGAN SPADE-Pix2Pix 64x64 -> transposed-conv Nyquist harmonics)
      - `fake_diffusion`  (DDIM v-prediction Diffusion 64x64 -> iterative denoising spectrum)
    """
    subsets = [
        ("real_celeba", "Real CelebA (64x64)", "#1f77b4"),
        ("fake_pix2pix", "cGAN Pix2Pix (64x64)", "#ff7f0e"),
        ("fake_diffusion", "Diffusion DDIM (64x64)", "#d62728"),
    ]
    if not all((ood_dir / sub).exists() for sub, _, _ in subsets):
        return None

    mean_2d: Dict[str, np.ndarray] = {}
    radial_curves: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for sub, _, _ in subsets:
        specs, rads = [], []
        radii_ref = None
        for p in sorted((ood_dir / sub).glob("*.png")):
            with Image.open(p) as im:
                im_native = im.convert("RGB").resize(
                    (native_p2_size, native_p2_size), resample=Image.Resampling.BOX
                )
                arr = np.asarray(im_native, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
            fft_spec = compute_fft_log_spectrum(tensor, eps=1e-6, normalize=True).numpy().mean(axis=0)
            r_norm, prof = compute_azimuthal_average(fft_spec)
            radii_ref = r_norm
            specs.append(fft_spec)
            rads.append(prof)
        if not specs:
            return None
        mean_2d[sub] = np.mean(specs, axis=0)
        rad_arr = np.asarray(rads)
        assert radii_ref is not None
        radial_curves[sub] = (radii_ref, rad_arr.mean(axis=0), rad_arr.std(axis=0))

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1))
    vmin = min(m.min() for m in mean_2d.values())
    vmax = max(m.max() for m in mean_2d.values())

    for idx, (sub, label, _) in enumerate(subsets):
        im_plot = axes[idx].imshow(mean_2d[sub], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[idx].set_title(f"2D FFT: {label}", fontsize=10)
        axes[idx].axis("off")
        plt.colorbar(im_plot, ax=axes[idx], fraction=0.046)

    ax_rad = axes[3]
    for sub, label, color in subsets:
        r_x, r_mean, r_std = radial_curves[sub]
        ax_rad.plot(r_x, r_mean, label=label, color=color, linewidth=2.0)
        ax_rad.fill_between(r_x, r_mean - 0.5 * r_std, r_mean + 0.5 * r_std, color=color, alpha=0.15)
    ax_rad.set_title("1D Azimuthal Profile (Practice 2)", fontsize=10)
    ax_rad.set_xlabel("Normalized Frequency")
    ax_rad.set_ylabel("Log-Magnitude")
    ax_rad.legend(fontsize=8)
    ax_rad.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "cross_generator_p2_spectra.png", dpi=dpi)
    plt.close(fig)

    r_x, real_m, _ = radial_curves["real_celeba"]
    _, gan_m, _ = radial_curves["fake_pix2pix"]
    _, diff_m, _ = radial_curves["fake_diffusion"]
    hf = r_x >= 0.6
    return {
        "p2_hf_gap_pix2pix_minus_real": float(np.mean(gan_m[hf] - real_m[hf])),
        "p2_hf_gap_ddim_minus_real": float(np.mean(diff_m[hf] - real_m[hf])),
    }


def generate_gradcam_gallery(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    save_dir: Path,
    num_samples: int = 8,
    dpi: int = 300,
) -> None:
    """Create a 300 DPI 4-column forensic gallery: RGB | 2D FFT | 30-SRM Residual | Grad-CAM."""
    target_layer = model.get_gradcam_target_layer()
    gradcam = ForensicGradCAM(model, target_layer)
    srm_layer = SRMFilterLayer().to(device)

    collected = []
    n_real, n_fake = 0, 0
    target_each = max(1, num_samples // 2)

    for batch in loader:
        for i in range(len(batch["label"])):
            lbl = int(batch["label"][i].item())
            if lbl == 0 and n_real >= target_each:
                continue
            if lbl == 1 and n_fake >= target_each:
                continue
            collected.append(
                {
                    "rgb": batch["rgb"][i : i + 1],
                    "fft": batch["fft"][i : i + 1],
                    "raw": batch["raw"][i : i + 1],
                    "label": lbl,
                }
            )
            if lbl == 0:
                n_real += 1
            else:
                n_fake += 1
            if len(collected) >= num_samples:
                break
        if len(collected) >= num_samples:
            break

    n_rows = len(collected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, item in enumerate(collected):
        rgb = item["rgb"].to(device)
        fft = item["fft"].to(device)
        raw = item["raw"].to(device)
        h, w = raw.shape[-2], raw.shape[-1]

        heatmap, prob_fake, gates = gradcam.generate(rgb, fft, raw, target_size=(h, w))
        raw_np = np.clip(raw[0].permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        fft_vis = fft[0].mean(dim=0).cpu().numpy()
        with torch.no_grad():
            srm_vis = srm_layer(raw)[0].abs().mean(dim=0).cpu().numpy()
        cam_overlay = overlay_heatmap(raw_np, heatmap, alpha=0.45)

        gt_str = "REAL" if item["label"] == 0 else "AI-FAKE"
        pred_str = "AI-FAKE" if prob_fake >= 0.5 else "REAL"
        gate_info = ""
        if gates is not None and hasattr(model, "modality_names"):
            gate_info = " | " + " ".join(f"{n}:{v:.2f}" for n, v in zip(model.modality_names, gates))

        axes[row_idx, 0].imshow(raw_np)
        axes[row_idx, 0].set_title(f"GT: {gt_str} | Pred: {pred_str} ({prob_fake:.2f})", fontsize=9)
        axes[row_idx, 1].imshow(fft_vis, cmap="inferno")
        axes[row_idx, 1].set_title("2D FFT Log-Spectrum (`fftshift`)", fontsize=9)
        axes[row_idx, 2].imshow(srm_vis, cmap="viridis")
        axes[row_idx, 2].set_title("30-SRM High-Pass Energy", fontsize=9)
        axes[row_idx, 3].imshow(cam_overlay)
        axes[row_idx, 3].set_title(f"Grad-CAM{gate_info}", fontsize=8.5)

        for col in range(4):
            axes[row_idx, col].axis("off")

    gradcam.remove_hooks()
    plt.tight_layout()
    plt.savefig(save_dir / "forensic_gradcam_gallery.png", dpi=dpi)
    plt.close(fig)


def run_explainability(
    checkpoint_path: Path,
    override_config: str | None = None,
    max_samples: int | None = None,
    num_workers: int | None = None,
) -> None:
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
    dpi = int(cfg.get("explainability", {}).get("dpi", 300))

    save_dir = checkpoint_path.parent / "explainability"
    save_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("explainability", log_file=save_dir / "explainability.log")

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    loaders = build_dataloaders(cfg)
    max_spec = int(cfg["explainability"].get("num_samples_spectrum", 500))
    n_cam = int(cfg["explainability"].get("gradcam_samples", 8))

    logger.info(f"Rendering 30-filter SRM bank atlas at {dpi} DPI...")
    plot_srm_30_bank(save_dir / "srm_30_filter_bank.png", dpi=dpi)

    logger.info(f"Computing average 2D FFT spectra and 1D azimuthal profiles ({dpi} DPI)...")
    spec_stats = analyze_average_spectra(loaders["test"], save_dir, max_samples=max_spec, dpi=dpi)

    ood_dir = Path(cfg["data"].get("ood_test_dir", "data/cross_generator_p2"))
    p2_stats = analyze_practice2_cross_spectra(
        ood_dir=ood_dir,
        save_dir=save_dir,
        native_p2_size=64,
        dpi=dpi,
    )
    if p2_stats:
        spec_stats.update(p2_stats)

    save_json(spec_stats, save_dir / "spectral_analysis_summary.json")
    logger.info(f"Spectral summary: {spec_stats}")

    logger.info(f"Generating Grad-CAM + 30-SRM + 2D-FFT forensic gallery ({n_cam} samples, {dpi} DPI)...")
    generate_gradcam_gallery(model, loaders["test"], device, save_dir, num_samples=n_cam, dpi=dpi)
    logger.info(f"All 300 DPI explainability figures saved to {save_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI forensic explainability plots.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    run_explainability(
        Path(args.checkpoint),
        override_config=args.config,
        max_samples=args.max_samples,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
