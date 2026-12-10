import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

# Añadir raíz del repo al PYTHONPATH para importar src.models
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINTS = {
    "Exp. 1 — ForensicFusionNet (GenImage SD v1.4, 64x64 nativo)": "outputs/forensic_fusion/best_model.pt",
    "Exp. 1 — SRM-Only (Alta transferencia OOD)": "outputs/srm_only/best_model.pt",
    "Exp. 2A — ForensicFusionNet (CelebA + Pix2Pix cGAN)": "outputs/exp2_A_pix2pix_forensic_fusion/best_model.pt",
    "Exp. 2B — ForensicFusionNet (CelebA + DDIM Difusión)": "outputs/exp2_B_ddim_forensic_fusion/best_model.pt",
}

_LOADED_MODELS = {}


def load_forensic_model(ckpt_label: str):
    if ckpt_label in _LOADED_MODELS:
        return _LOADED_MODELS[ckpt_label]

    ckpt_path = ROOT_DIR / CHECKPOINTS[ckpt_label]
    if not ckpt_path.exists():
        return None

    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    cfg = checkpoint.get("config", {})

    # Inferir arquitectura desde el nombre del checkpoint o configuración
    if "srm_only" in str(ckpt_path):
        arch = "srm_only"
    elif "fft_only" in str(ckpt_path):
        arch = "fft_only"
    elif "rgb_only" in str(ckpt_path):
        arch = "rgb_only"
    else:
        arch = cfg.get("model", {}).get("architecture", "forensic_fusion")

    from src.models.architectures import build_model
    model_cfg = cfg if "model" in cfg else {"model": {"architecture": arch, "image_size": 64}}
    model_cfg["model"]["architecture"] = arch
    model = build_model(model_cfg).to(DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    _LOADED_MODELS[ckpt_label] = model
    return model


def extract_native_64_patch(pil_img: Image.Image) -> Image.Image:
    """Extrae un recorte central 64x64 a escala nativa 1:1 sin interpolación."""
    img = pil_img.convert("RGB")
    w, h = img.size
    if w < 64 or h < 64:
        # Padding reflectivo si alguna dimensión es menor de 64 px
        arr = np.array(img)
        pad_h = max(0, 64 - h)
        pad_w = max(0, 64 - w)
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        img = Image.fromarray(arr)
        w, h = img.size

    left = (w - 64) // 2
    top = (h - 64) // 2
    return img.crop((left, top, left + 64, top + 64))


def compute_srm_and_fft_figures(patch_64: Image.Image):
    """Genera visualizaciones forenses del residuo SRM (filtro SQUARE 3x3) y FFT 2D."""
    arr = np.asarray(patch_64, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Filtro SRM canónico SQUARE 3x3 (q=4) con truncamiento TLU (tau=3.0)
    kernel = np.array([[-1, 2, -1],
                       [ 2,-4,  2],
                       [-1, 2, -1]], dtype=np.float32) / 4.0
    t_gray = torch.from_numpy(gray * 255.0).unsqueeze(0).unsqueeze(0)
    t_kern = torch.from_numpy(kernel).unsqueeze(0).unsqueeze(0)
    res = F.conv2d(t_gray, t_kern, padding=1).squeeze().numpy()
    res_tlu = np.clip(res, -3.0, 3.0) / 3.0

    # FFT 2D con ventana de Hann 2D para evitar fugas espectrales
    h, w = gray.shape
    hann = np.outer(np.hanning(h), np.hanning(w))
    centered = (gray - gray.mean()) * hann
    fft2 = np.fft.fftshift(np.fft.fft2(centered))
    mag_log = np.log(np.abs(fft2) + 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=160)
    axes[0].imshow(patch_64)
    axes[0].set_title("Parche Nativo 64×64 (1:1)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    im1 = axes[1].imshow(res_tlu, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[1].set_title("Residuo Paso Alto SRM (TLU τ=3)", fontsize=10, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(mag_log, cmap="inferno")
    axes[2].set_title("Espectro Log-Magnitud FFT 2D", fontsize=10, fontweight="bold")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig


def analyze_image(input_img: Image.Image, ckpt_label: str, threshold: float):
    if input_img is None:
        return None, "Sube una imagen o selecciona un ejemplo.", None

    patch_64 = extract_native_64_patch(input_img)
    fig_forensic = compute_srm_and_fft_figures(patch_64)

    model = load_forensic_model(ckpt_label)
    if model is None:
        return (
            {"Error": 1.0},
            f"⚠️ Checkpoint no encontrado localmente en `{CHECKPOINTS[ckpt_label]}`.\n"
            "Puedes seguir inspeccionando el residuo SRM y el espectro FFT 2D a la derecha.",
            fig_forensic,
        )

    # Normalización estándar ImageNet/tensor [0,1] usada en el pipeline
    arr = np.asarray(patch_64, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(tensor)
        if isinstance(out, dict):
            logit = out["logits"]
            gates = out.get("gates", None)
        elif isinstance(out, tuple):
            logit, gates = out[0], out[1] if len(out) > 1 else None
        else:
            logit, gates = out, None

        prob_ai = float(torch.sigmoid(logit).squeeze().item())

    prob_real = 1.0 - prob_ai
    verdict = "🚨 GENERADA POR IA (Sintética)" if prob_ai >= threshold else "✅ FOTOGRAFÍA REAL (Natural)"

    diag_lines = [
        f"### Veredicto: {verdict}",
        f"- **Probabilidad Sintética ($P_{{IA}}$):** `{prob_ai:.4f}` (umbral activo $\\tau = {threshold:.2f}$)",
        f"- **Resolución analizada:** Parche central nativo `64×64` px (escala 1:1 sin interpolación)",
    ]

    if gates is not None:
        g = gates.squeeze().detach().cpu().numpy()
        if g.size == 3:
            diag_lines.append(
                f"- **Compuertas Dinámicas (`GatedAttentionFusion`):** "
                f"RGB = `{g[0]*100:.1f}%` | SRM = `{g[1]*100:.1f}%` | FFT = `{g[2]*100:.1f}%`"
            )

    scores = {"Sintética (IA)": prob_ai, "Real (Natural)": prob_real}
    return scores, "\n".join(diag_lines), fig_forensic


def collect_examples():
    candidates = [
        "data/cross_generator_p2/real_celeba",
        "data/cross_generator_p2/fake_pix2pix",
        "data/cross_generator_p2/fake_diffusion",
        "data/genimage_sd14_stratified/test/real",
        "data/genimage_sd14_stratified/test/ai",
    ]
    examples = []
    for folder in candidates:
        p = ROOT_DIR / folder
        if p.exists():
            imgs = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")))
            if imgs:
                examples.append([str(imgs[0]), list(CHECKPOINTS.keys())[0], 0.50])
    return examples


with gr.Blocks(theme=gr.themes.Soft(), title="Detector Forense de Imágenes IA — UPM") as demo:
    gr.Markdown(
        "# 🔍 Detector Forense Multimodal de Imágenes Generadas por IA\n"
        "**Métodos Generativos (ETSISI — UPM)** · Arquitectura híbrida entrenada desde cero "
        "(`RGB + 30 filtros SRM + FFT 2D/Azimutal`) sobre parches nativos $64\\times 64$ sin interpolación."
    )

    with gr.Row():
        with gr.Column(scale=1):
            in_image = gr.Image(type="pil", label="Imagen de entrada (cualquier resolución)")
            in_model = gr.Dropdown(
                choices=list(CHECKPOINTS.keys()),
                value=list(CHECKPOINTS.keys())[0],
                label="Checkpoint del detector",
            )
            in_thresh = gr.Slider(
                minimum=0.05, maximum=0.95, value=0.50, step=0.01,
                label="Umbral de decisión τ (ajustar ~0.20 para OOD en difusión pura)"
            )
            btn_run = gr.Button("Analizar Huella Forense", variant="primary")

        with gr.Column(scale=2):
            out_label = gr.Label(num_top_classes=2, label="Distribución de Probabilidad")
            out_md = gr.Markdown("Sube una imagen y pulsa **Analizar Huella Forense**.")
            out_plot = gr.Plot(label="Evidencia Física: Espacio Nativo, Residuo SRM y Espectro FFT 2D")

    ex = collect_examples()
    if ex:
        gr.Examples(
            examples=ex,
            inputs=[in_image, in_model, in_thresh],
            label="Muestras rápidas del repositorio (Práctica 2 y GenImage)",
        )

    btn_run.click(
        fn=analyze_image,
        inputs=[in_image, in_model, in_thresh],
        outputs=[out_label, out_md, out_plot],
    )

if __name__ == "__main__":
    # Expone la aplicación en el puerto estándar 7860
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)