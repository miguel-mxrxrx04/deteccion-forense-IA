"""
Forensic Explainability & Spectral Analysis Module (300 DPI Paper Figures Suite).

Generates publication-ready 300 DPI figures in `outputs/figuras_paper/` for the UPM LaTeX report:
  1. `fig1_espectro_fft2d_promedio.png` (300 DPI):
     Mean 2D FFT Log-Magnitude Spectra (`fftshift`, 64x64 native):
     Row 1: Real ImageNet vs. Diffusion SD v1.4 vs. Spectral Difference (SD v1.4 - Real).
     Row 2: Practice 2 Real CelebA vs. DDIM Diffusion vs. Pix2Pix cGAN (native 64x64).
  2. `fig2_caida_radial_azimutal_1d.png` (300 DPI):
     1D Azimuthal Power Roll-Off Curve comparing Real, SD v1.4, our DDIM Diffusion (P2),
     and our Pix2Pix cGAN (P2), plus relative spectral deviation Delta S(r).
  3. `fig3_mapas_residuos_srm.png` & `fig3b_atlas_30_filtros_srm.png` (300 DPI):
     Visual comparison of high-pass SRM residual maps across Real, SD v1.4, DDIM, and Pix2Pix,
     alongside the complete 30-filter canonical 5x5 SRM bank.
  4. `fig4_gradcam_espacial_espectral_aciertos_fallos.png` (300 DPI):
     Simultaneous Spatial & Spectral 2D-FFT Grad-CAM attribution maps over both correct
     detections (TN, TP) and failure cases (FP, FN) with per-sample modality gate weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import (
    build_dataloaders,
    compute_azimuthal_average,
    compute_fft_log_spectrum,
)
from src.models import SRMFilterLayer, build_30_srm_kernels, build_model
from src.utils import get_device, load_config, save_json, set_seed, setup_logger


class DualForensicGradCAM:
    """
    Simultaneous Spatial/SRM and Spectral (2D FFT) Grad-CAM extractor in a single backward pass.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        spatial_layer: torch.nn.Module,
        spectral_layer: Optional[torch.nn.Module] = None,
    ) -> None:
        self.model = model
        self.sp_act: Optional[torch.Tensor] = None
        self.sp_grad: Optional[torch.Tensor] = None
        self.ft_act: Optional[torch.Tensor] = None
        self.ft_grad: Optional[torch.Tensor] = None

        self._handles = [
            spatial_layer.register_forward_hook(self._save_sp_act),
            spatial_layer.register_full_backward_hook(self._save_sp_grad),
        ]
        self.has_spectral = spectral_layer is not None and spectral_layer is not spatial_layer
        if self.has_spectral and spectral_layer is not None:
            self._handles.append(spectral_layer.register_forward_hook(self._save_ft_act))
            self._handles.append(spectral_layer.register_full_backward_hook(self._save_ft_grad))

    def _save_sp_act(self, module, inp, out) -> None:
        self.sp_act = out.detach()

    def _save_sp_grad(self, module, grad_in, grad_out) -> None:
        self.sp_grad = grad_out[0].detach()

    def _save_ft_act(self, module, inp, out) -> None:
        self.ft_act = out.detach()

    def _save_ft_grad(self, module, grad_in, grad_out) -> None:
        self.ft_grad = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @staticmethod
    def _compute_cam(
        act: Optional[torch.Tensor],
        grad: Optional[torch.Tensor],
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        if act is None or grad is None:
            return np.zeros(target_size, dtype=np.float32)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            return ((cam_np - c_min) / (c_max - c_min)).astype(np.float32)
        return np.zeros_like(cam_np, dtype=np.float32)

    def generate(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
        raw: torch.Tensor,
        explain_class: int = 1,
        target_size: Tuple[int, int] = (64, 64),
    ) -> Tuple[np.ndarray, np.ndarray, float, Optional[np.ndarray]]:
        """
        Compute Spatial Grad-CAM and Spectral Grad-CAM for a single patch (`B=1`).
        Backpropagates `+logit` when explaining AI prediction (`explain_class=1`) or `-logit`
        when explaining Real prediction (`explain_class=0`), ensuring meaningful attribution
        even for low-logit TN/FN samples.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        outputs = self.model(rgb=rgb, fft=fft, raw=raw)
        logit = outputs["logits"][0]
        prob_fake = float(torch.sigmoid(logit).item())

        score = logit if explain_class == 1 else -logit
        score.backward()

        sp_cam = self._compute_cam(self.sp_act, self.sp_grad, target_size)
        if self.has_spectral:
            ft_cam = self._compute_cam(self.ft_act, self.ft_grad, target_size)
        else:
            ft_cam = sp_cam.copy()

        gates = outputs["gates"][0].detach().cpu().numpy() if "gates" in outputs else None
        return sp_cam, ft_cam, prob_fake, gates


# Keep alias for backward-compatible unit tests
class ForensicGradCAM(DualForensicGradCAM):
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        super().__init__(model, spatial_layer=target_layer, spectral_layer=None)

    def generate(  # type: ignore[override]
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
        raw: torch.Tensor,
        target_size: Tuple[int, int] = (64, 64),
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        sp_cam, _, prob_fake, gates = super().generate(
            rgb, fft, raw, explain_class=1, target_size=target_size
        )
        return sp_cam, prob_fake, gates


def overlay_heatmap(base_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image."""
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * base_uint8.astype(np.float32) + alpha * colored.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def spectrum_to_rgb_uint8(spec_2d: np.ndarray) -> np.ndarray:
    """Render a 2D log-magnitude spectrum into an inferno RGB uint8 image for Grad-CAM overlay."""
    s_min, s_max = float(spec_2d.min()), float(spec_2d.max())
    norm = (spec_2d - s_min) / max(s_max - s_min, 1e-6)
    cmap = matplotlib.colormaps["inferno"]
    rgb = (cmap(norm)[..., :3] * 255.0).astype(np.uint8)
    return rgb


def plot_srm_30_bank(save_path: Path, dpi: int = 300) -> None:
    """Plot the complete 5x6 atlas of the 30 canonical 5x5 SRM high-pass filters."""
    bank = build_30_srm_kernels()
    titles = (
        [f"1st-Ord #{i+1}" for i in range(8)]
        + [f"2nd-Ord #{i+1}" for i in range(4)]
        + [f"3rd-Ord #{i+1}" for i in range(8)]
        + ["SQUARE 3x3", "SQUARE 5x5"]
        + [f"EDGE 3x3 #{i+1}" for i in range(4)]
        + [f"EDGE 5x5 #{i+1}" for i in range(4)]
    )

    fig, axes = plt.subplots(5, 6, figsize=(12.2, 9.5))
    for idx, (ax, kernel, title) in enumerate(zip(axes.flat, bank, titles)):
        vmax = float(np.max(np.abs(kernel)))
        ax.imshow(kernel, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"F{idx+1:02d}: {title}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Banco Canónico de 30 Filtros Paso Alto SRM (5x5, Suma Nula)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def _load_p2_spectra_and_samples(
    ood_dir: Path, patch_size: int = 64
) -> Dict[str, Dict[str, Any]]:
    """Load all native 64x64 Practice 2 subsets and compute 2D FFT & 1D radial profiles."""
    out: Dict[str, Dict[str, Any]] = {}
    for sub in ("real_celeba", "fake_diffusion", "fake_pix2pix"):
        sub_dir = ood_dir / sub
        if not sub_dir.exists():
            continue
        specs, rads, raws = [], [], []
        radii_ref = None
        for p in sorted(sub_dir.glob("*.png")):
            with Image.open(p) as im:
                rgb_im = im.convert("RGB")
                if rgb_im.size != (patch_size, patch_size):
                    rgb_im = rgb_im.resize((patch_size, patch_size), resample=Image.Resampling.NEAREST)
                arr = np.asarray(rgb_im, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
            fft_spec = compute_fft_log_spectrum(tensor, eps=1e-6, normalize=True).numpy().mean(axis=0)
            r_norm, prof = compute_azimuthal_average(fft_spec)
            radii_ref = r_norm
            specs.append(fft_spec)
            rads.append(prof)
            raws.append(tensor)
        if specs and radii_ref is not None:
            rad_arr = np.asarray(rads)
            out[sub] = {
                "mean_2d": np.mean(specs, axis=0),
                "radii": radii_ref,
                "rad_mean": rad_arr.mean(axis=0),
                "rad_std": rad_arr.std(axis=0),
                "sample_raw": raws[0],
                "count": len(specs),
            }
    return out


def generate_spectral_figures(
    test_loader: DataLoader,
    ood_dir: Path,
    paper_dir: Path,
    legacy_dir: Path,
    max_samples: int = 750,
    patch_size: int = 64,
    dpi: int = 300,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """
    Generate Figure 1 (Mean 2D FFT & Spectral Difference) and Figure 2 (4-Way 1D Azimuthal Roll-Off)
    at 300 DPI on native 64x64 patches. Also returns representative raw sample tensors for Figure 3.
    """
    real_specs: List[np.ndarray] = []
    sd14_specs: List[np.ndarray] = []
    real_rads: List[np.ndarray] = []
    sd14_rads: List[np.ndarray] = []
    radii: Optional[np.ndarray] = None

    rep_real_raw: Optional[torch.Tensor] = None
    rep_sd14_raw: Optional[torch.Tensor] = None

    for batch in test_loader:
        ffts = batch["fft"].numpy()
        labels = batch["label"].numpy()
        raws = batch["raw"]
        for i, (spec, lbl) in enumerate(zip(ffts, labels)):
            spec_gray = spec.mean(axis=0)
            r_norm, profile = compute_azimuthal_average(spec_gray)
            radii = r_norm
            if int(lbl) == 0 and len(real_specs) < max_samples:
                real_specs.append(spec_gray)
                real_rads.append(profile)
                if rep_real_raw is None:
                    rep_real_raw = raws[i].clone()
            elif int(lbl) == 1 and len(sd14_specs) < max_samples:
                sd14_specs.append(spec_gray)
                sd14_rads.append(profile)
                if rep_sd14_raw is None:
                    rep_sd14_raw = raws[i].clone()
        if len(real_specs) >= max_samples and len(sd14_specs) >= max_samples:
            break

    assert radii is not None
    mean_real_2d = np.mean(real_specs, axis=0)
    mean_sd14_2d = np.mean(sd14_specs, axis=0)
    diff_sd14_2d = mean_sd14_2d - mean_real_2d

    p2_data = _load_p2_spectra_and_samples(ood_dir, patch_size=patch_size)
    has_p2 = all(k in p2_data for k in ("real_celeba", "fake_diffusion", "fake_pix2pix"))

    # --- FIGURE 1: Mean 2D FFT Spectra (In-Domain + Practice 2) ---
    n_rows_f1 = 2 if has_p2 else 1
    fig, axes = plt.subplots(n_rows_f1, 3, figsize=(13.2, 4.1 * n_rows_f1))
    if n_rows_f1 == 1:
        axes = np.expand_dims(axes, axis=0)

    vmin = float(min(mean_real_2d.min(), mean_sd14_2d.min()))
    vmax = float(max(mean_real_2d.max(), mean_sd14_2d.max()))

    im0 = axes[0, 0].imshow(mean_real_2d, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"A) FFT 2D Real ImageNet (64x64, n={len(real_specs)})", fontsize=9.5)
    axes[0, 0].axis("off")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(mean_sd14_2d, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title(f"B) FFT 2D Difusión SD v1.4 (64x64, n={len(sd14_specs)})", fontsize=9.5)
    axes[0, 1].axis("off")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    abs_max = float(max(abs(diff_sd14_2d.min()), abs(diff_sd14_2d.max()), 1e-6))
    im2 = axes[0, 2].imshow(diff_sd14_2d, cmap="coolwarm", vmin=-abs_max, vmax=abs_max)
    axes[0, 2].set_title("C) Diferencia Espectral (SD v1.4 - Real)", fontsize=9.5)
    axes[0, 2].axis("off")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    if has_p2:
        p2_vmin = float(min(p2_data[k]["mean_2d"].min() for k in ("real_celeba", "fake_diffusion", "fake_pix2pix")))
        p2_vmax = float(max(p2_data[k]["mean_2d"].max() for k in ("real_celeba", "fake_diffusion", "fake_pix2pix")))
        for col_i, (sub_k, title_k) in enumerate(
            [
                ("real_celeba", f"D) FFT 2D Real CelebA (64x64, n={p2_data['real_celeba']['count']})"),
                ("fake_diffusion", f"E) FFT 2D Nuestra Difusión DDIM (n={p2_data['fake_diffusion']['count']})"),
                ("fake_pix2pix", f"F) FFT 2D Nuestra cGAN Pix2Pix (n={p2_data['fake_pix2pix']['count']})"),
            ]
        ):
            imp = axes[1, col_i].imshow(p2_data[sub_k]["mean_2d"], cmap="inferno", vmin=p2_vmin, vmax=p2_vmax)
            axes[1, col_i].set_title(title_k, fontsize=9.5)
            axes[1, col_i].axis("off")
            plt.colorbar(imp, ax=axes[1, col_i], fraction=0.046)

    plt.tight_layout()
    fig.savefig(paper_dir / "fig1_espectro_fft2d_promedio.png", dpi=dpi)
    fig.savefig(legacy_dir / "average_2d_fft_spectra.png", dpi=dpi)
    plt.close(fig)

    # --- FIGURE 2: 1D Azimuthal Power Roll-Off (4-Way Comparison + Differential Profile) ---
    real_rad_arr = np.asarray(real_rads)
    sd14_rad_arr = np.asarray(sd14_rads)
    real_m, real_s = real_rad_arr.mean(axis=0), real_rad_arr.std(axis=0)
    sd14_m, sd14_s = sd14_rad_arr.mean(axis=0), sd14_rad_arr.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.7))

    axes[0].plot(radii, real_m, label="Real (ImageNet, 64x64)", color="#1f77b4", linewidth=2.3)
    axes[0].fill_between(radii, real_m - 0.5 * real_s, real_m + 0.5 * real_s, color="#1f77b4", alpha=0.14)

    axes[0].plot(radii, sd14_m, label="Stable Diffusion v1.4 (64x64)", color="#d62728", linewidth=2.3)
    axes[0].fill_between(radii, sd14_m - 0.5 * sd14_s, sd14_m + 0.5 * sd14_s, color="#d62728", alpha=0.14)

    axes[1].axhline(0.0, color="#1f77b4", linestyle="--", linewidth=1.3, label=r"Referencia Real ($\Delta S = 0$)")
    axes[1].plot(
        radii,
        sd14_m - real_m,
        label="SD v1.4 - Real ImageNet",
        color="#d62728",
        linewidth=2.2,
    )

    stats: Dict[str, Any] = {
        "patch_size": patch_size,
        "n_real_imagenet": len(real_specs),
        "n_sd14": len(sd14_specs),
        "hf_gap_sd14_minus_real": float(np.mean((sd14_m - real_m)[radii >= 0.6])),
    }

    if has_p2:
        r_p2 = p2_data["real_celeba"]["radii"]
        c_real_m = p2_data["real_celeba"]["rad_mean"]
        ddim_m = p2_data["fake_diffusion"]["rad_mean"]
        pix_m = p2_data["fake_pix2pix"]["rad_mean"]

        axes[0].plot(
            r_p2,
            ddim_m,
            label="Nuestra Difusión DDIM (P2, 64x64)",
            color="#9467bd",
            linewidth=2.1,
            linestyle="-.",
        )
        axes[0].plot(
            r_p2,
            pix_m,
            label="Nuestra cGAN Pix2Pix (P2, 64x64)",
            color="#ff7f0e",
            linewidth=2.1,
            linestyle=":",
        )

        axes[1].plot(
            r_p2,
            ddim_m - c_real_m,
            label="Nuestra Difusión DDIM - Real CelebA",
            color="#9467bd",
            linewidth=2.1,
            linestyle="-.",
        )
        axes[1].plot(
            r_p2,
            pix_m - c_real_m,
            label="Nuestra cGAN Pix2Pix - Real CelebA",
            color="#ff7f0e",
            linewidth=2.1,
            linestyle=":",
        )
        hf_p2 = r_p2 >= 0.6
        stats["hf_gap_ddim_minus_celeba"] = float(np.mean((ddim_m - c_real_m)[hf_p2]))
        stats["hf_gap_pix2pix_minus_celeba"] = float(np.mean((pix_m - c_real_m)[hf_p2]))

    axes[0].set_xlabel("Frecuencia Espacial Normalizada $r / f_{\\mathrm{Nyquist}} \\in [0, 1]$")
    axes[0].set_ylabel("Log-Magnitud Espectral Estandarizada $S(r)$")
    axes[0].set_title("A) Caída Radial Azimutal 1D (Escala Nativa 64x64)")
    axes[0].legend(fontsize=8.3)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Frecuencia Espacial Normalizada $r / f_{\\mathrm{Nyquist}} \\in [0, 1]$")
    axes[1].set_ylabel("Desviación Espectral $\\Delta S(r) = \\bar{S}_{\\mathrm{IA}}(r) - \\bar{S}_{\\mathrm{Real}}(r)$")
    axes[1].set_title("B) Huella Diferencial por Familia Generativa")
    axes[1].legend(fontsize=8.3)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(paper_dir / "fig2_caida_radial_azimutal_1d.png", dpi=dpi)
    fig.savefig(legacy_dir / "azimuthal_frequency_profile.png", dpi=dpi)
    plt.close(fig)

    rep_samples: Dict[str, torch.Tensor] = {}
    if rep_real_raw is not None:
        rep_samples["Fotografía Real (ImageNet)"] = rep_real_raw
    if rep_sd14_raw is not None:
        rep_samples["Difusión Latente (SD v1.4)"] = rep_sd14_raw
    if has_p2:
        rep_samples["Nuestra Difusión DDIM (P2)"] = p2_data["fake_diffusion"]["sample_raw"]
        rep_samples["Nuestra cGAN Pix2Pix (P2)"] = p2_data["fake_pix2pix"]["sample_raw"]

    return stats, rep_samples


def generate_srm_residual_figure(
    rep_samples: Dict[str, torch.Tensor],
    device: torch.device,
    paper_dir: Path,
    legacy_dir: Path,
    dpi: int = 300,
) -> None:
    """
    Generate Figure 3: Visual comparison of high-pass SRM residuals across Real, SD v1.4,
    DDIM Diffusion, and Pix2Pix cGAN (64x64 native patches).
    """
    if not rep_samples:
        return

    srm_layer = SRMFilterLayer().to(device)
    rows = list(rep_samples.items())
    n_rows = len(rows)

    fig, axes = plt.subplots(n_rows, 4, figsize=(13.0, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (title, raw_t) in enumerate(rows):
        inp = raw_t.unsqueeze(0).to(device)
        with torch.no_grad():
            srm_maps = srm_layer(inp)[0].cpu().numpy()  # (30, 64, 64)

        rgb_np = np.clip(raw_t.permute(1, 2, 0).numpy() * 255.0, 0, 255).astype(np.uint8)
        energy_all = np.mean(np.abs(srm_maps), axis=0)
        # Filter index 8 = 2nd-order horizontal residual; index 21 = SQUARE 5x5 isotropic residual
        f_2nd_dir = np.abs(srm_maps[8])
        f_sq5 = np.abs(srm_maps[21])

        axes[r_idx, 0].imshow(rgb_np)
        axes[r_idx, 0].set_title(f"{title}\n(Parche Nativo 64x64)", fontsize=9)

        axes[r_idx, 1].imshow(energy_all, cmap="viridis", vmin=0.0, vmax=0.8)
        axes[r_idx, 1].set_title("Energía Media 30-SRM", fontsize=9)

        axes[r_idx, 2].imshow(f_2nd_dir, cmap="magma", vmin=0.0, vmax=1.0)
        axes[r_idx, 2].set_title("SRM 2.º Orden Direccional (F09)", fontsize=9)

        axes[r_idx, 3].imshow(f_sq5, cmap="magma", vmin=0.0, vmax=1.0)
        axes[r_idx, 3].set_title("SRM Isotrópico SQUARE 5x5 (F22)", fontsize=9)

        for c in range(4):
            axes[r_idx, c].axis("off")

    plt.tight_layout()
    fig.savefig(paper_dir / "fig3_mapas_residuos_srm.png", dpi=dpi)
    fig.savefig(legacy_dir / "srm_residual_comparison.png", dpi=dpi)
    plt.close(fig)


def generate_gradcam_hits_and_failures(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    paper_dir: Path,
    legacy_dir: Path,
    dpi: int = 300,
) -> Dict[str, Any]:
    """
    Generate Figure 4: Spatial & Spectral Grad-CAM over both correct detections (TN, TP)
    and failure cases (FP, FN) on 64x64 native patches.
    """
    model.eval()
    buckets: Dict[str, List[Tuple[float, Dict[str, Any]]]] = {
        "TN": [],
        "TP": [],
        "FP": [],
        "FN": [],
    }

    # Scan test loader to collect clearest hits (TN, TP) and genuine errors (FP, FN)
    with torch.no_grad():
        for batch in loader:
            rgb_b = batch["rgb"].to(device)
            fft_b = batch["fft"].to(device)
            raw_b = batch["raw"].to(device)
            lbl_b = batch["label"].numpy()

            out = model(rgb=rgb_b, fft=fft_b, raw=raw_b)
            probs = torch.sigmoid(out["logits"].float()).cpu().numpy()

            for i in range(len(lbl_b)):
                y = int(lbl_b[i])
                p = float(probs[i])
                pred = 1 if p >= 0.5 else 0
                item = {
                    "rgb": batch["rgb"][i : i + 1].clone(),
                    "fft": batch["fft"][i : i + 1].clone(),
                    "raw": batch["raw"][i : i + 1].clone(),
                    "label": y,
                    "prob": p,
                }
                if y == 0 and pred == 0:
                    buckets["TN"].append((1.0 - p, item))
                elif y == 1 and pred == 1:
                    buckets["TP"].append((p, item))
                elif y == 0 and pred == 1:
                    buckets["FP"].append((p, item))
                elif y == 1 and pred == 0:
                    buckets["FN"].append((1.0 - p, item))

    selected: List[Tuple[str, str, Dict[str, Any]]] = []
    case_titles = [
        ("TN", "ACIERTO REAL (TN)"),
        ("TP", "ACIERTO IA (TP)"),
        ("FP", "FALLO: FALSA ALARMA (FP)"),
        ("FN", "FALLO: FUGA FORENSE (FN)"),
    ]
    for code, label_str in case_titles:
        candidates = sorted(buckets[code], key=lambda x: x[0], reverse=True)
        if candidates:
            # Pick representative strong example (top-ranked)
            selected.append((code, label_str, candidates[0][1]))

    sp_layer = model.get_gradcam_target_layer()
    ft_layer = (
        model.get_spectral_gradcam_target_layer()
        if hasattr(model, "get_spectral_gradcam_target_layer")
        else None
    )
    dual_cam = DualForensicGradCAM(model, spatial_layer=sp_layer, spectral_layer=ft_layer)
    srm_layer = SRMFilterLayer().to(device)

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 5, figsize=(15.5, 3.15 * max(1, n_rows)))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    case_summary: Dict[str, Any] = {k: len(v) for k, v in buckets.items()}

    for row_idx, (code, title_prefix, item) in enumerate(selected):
        rgb = item["rgb"].to(device)
        fft = item["fft"].to(device)
        raw = item["raw"].to(device)
        h, w = raw.shape[-2], raw.shape[-1]

        pred_cls = 1 if item["prob"] >= 0.5 else 0
        sp_cam, ft_cam, prob_fake, gates = dual_cam.generate(
            rgb, fft, raw, explain_class=pred_cls, target_size=(h, w)
        )

        raw_np = np.clip(raw[0].permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        fft_gray = fft[0].mean(dim=0).cpu().numpy()
        fft_rgb = spectrum_to_rgb_uint8(fft_gray)
        with torch.no_grad():
            srm_vis = srm_layer(raw)[0].abs().mean(dim=0).cpu().numpy()

        sp_overlay = overlay_heatmap(raw_np, sp_cam, alpha=0.45)
        ft_overlay = overlay_heatmap(fft_rgb, ft_cam, alpha=0.45)

        gt_str = "Real" if item["label"] == 0 else "IA (SD v1.4)"
        gate_str = ""
        if gates is not None and hasattr(model, "modality_names"):
            gate_str = "\nGates " + " ".join(
                f"{n}:{v:.2f}" for n, v in zip(model.modality_names, gates)
            )

        axes[row_idx, 0].imshow(raw_np)
        axes[row_idx, 0].set_title(
            f"{title_prefix}\nGT: {gt_str} | P(IA)={prob_fake:.2f}", fontsize=8.8, fontweight="bold"
        )

        axes[row_idx, 1].imshow(srm_vis, cmap="viridis")
        axes[row_idx, 1].set_title("Residuo Paso Alto 30-SRM", fontsize=8.8)

        axes[row_idx, 2].imshow(sp_overlay)
        axes[row_idx, 2].set_title(f"Grad-CAM Espacial/SRM{gate_str}", fontsize=8.3)

        axes[row_idx, 3].imshow(fft_gray, cmap="inferno")
        axes[row_idx, 3].set_title("Espectro FFT 2D (`fftshift`)", fontsize=8.8)

        axes[row_idx, 4].imshow(ft_overlay)
        axes[row_idx, 4].set_title("Grad-CAM Espectral (FFT 2D)", fontsize=8.8)

        for col in range(5):
            axes[row_idx, col].axis("off")

    dual_cam.remove_hooks()
    plt.tight_layout()
    fig.savefig(paper_dir / "fig4_gradcam_espacial_espectral_aciertos_fallos.png", dpi=dpi)
    fig.savefig(legacy_dir / "forensic_gradcam_gallery.png", dpi=dpi)
    plt.close(fig)
    return case_summary


def run_explainability(
    checkpoint_path: Path,
    override_config: str | None = None,
    paper_dir_override: str | None = None,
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

    legacy_dir = checkpoint_path.parent / "explainability"
    legacy_dir.mkdir(parents=True, exist_ok=True)

    paper_dir = Path(
        paper_dir_override
        or cfg.get("explainability", {}).get("paper_figures_dir", "outputs/figuras_paper")
    )
    paper_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("explainability", log_file=legacy_dir / "explainability.log")

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    loaders = build_dataloaders(cfg)
    max_spec = int(cfg.get("explainability", {}).get("num_samples_spectrum", 750))
    patch_size = int(cfg["data"]["image_size"])
    ood_dir = Path(cfg["data"].get("ood_test_dir", "data/cross_generator_p2"))

    logger.info(f"1/4 Rendering 30-filter SRM bank atlas ({dpi} DPI)...")
    plot_srm_30_bank(paper_dir / "fig3b_atlas_30_filtros_srm.png", dpi=dpi)
    plot_srm_30_bank(legacy_dir / "srm_30_filter_bank.png", dpi=dpi)

    logger.info(f"2/4 Computing 2D FFT spectra and 4-way 1D azimuthal profiles ({dpi} DPI)...")
    spec_stats, rep_samples = generate_spectral_figures(
        test_loader=loaders["test"],
        ood_dir=ood_dir,
        paper_dir=paper_dir,
        legacy_dir=legacy_dir,
        max_samples=max_spec,
        patch_size=patch_size,
        dpi=dpi,
    )

    logger.info(f"3/4 Rendering SRM high-pass residual visual maps ({dpi} DPI)...")
    generate_srm_residual_figure(
        rep_samples=rep_samples,
        device=device,
        paper_dir=paper_dir,
        legacy_dir=legacy_dir,
        dpi=dpi,
    )

    logger.info(f"4/4 Rendering Spatial & Spectral Grad-CAM over hits (TN/TP) & failures (FP/FN)...")
    case_counts = generate_gradcam_hits_and_failures(
        model=model,
        loader=loaders["test"],
        device=device,
        paper_dir=paper_dir,
        legacy_dir=legacy_dir,
        dpi=dpi,
    )
    spec_stats["test_confusion_counts"] = case_counts

    save_json(spec_stats, paper_dir / "spectral_and_gradcam_summary.json")
    save_json(spec_stats, legacy_dir / "spectral_analysis_summary.json")
    logger.info(f"Paper figures (300 DPI) saved to {paper_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI forensic paper figures.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--paper-dir", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    run_explainability(
        Path(args.checkpoint),
        override_config=args.config,
        paper_dir_override=args.paper_dir,
        max_samples=args.max_samples,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
