import io
import sys
import traceback
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.forensics import (
    ForensicCropOrResize,
    apply_jpeg_compression,
    compute_fft_log_spectrum,
    extract_four_quadrant_patches,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AUTO_LABEL = "Auto — Detección Universal + Atribución de Generador (Todos los modelos)"

CHECKPOINTS = {
    AUTO_LABEL: ("auto", "auto"),
    "Exp. 1 — ForensicFusionNet (GenImage SD v1.4 · AUC 0.9997)": ("outputs/forensic_fusion/best_model.pt", "forensic_fusion"),
    "Exp. 1 — SRM-Only (Alta transferencia OOD · Pix2Pix 0.806)": ("outputs/srm_only/best_model.pt", "srm_only"),
    "Exp. 1 — FFT-Only (Espectral puro · 4-Quad AUC 0.9988)": ("outputs/fft_only/best_model.pt", "fft_only"),
    "Exp. 1 — RGB-Only (Baseline espacial · AUC 0.9603)": ("outputs/rgb_only/best_model.pt", "rgb_only"),
    "Exp. 2A — ForensicFusionNet (CelebA + Pix2Pix · AUC 0.9963)": ("outputs/exp2_A_pix2pix_forensic_fusion/best_model.pt", "forensic_fusion"),
    "Exp. 2B — ForensicFusionNet (CelebA + DDIM · AUC 0.9725)": ("outputs/exp2_B_ddim_forensic_fusion/best_model.pt", "forensic_fusion"),
}

_LOADED_MODELS = {}


def load_base_config():
    cfg_path = ROOT_DIR / "configs" / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {"model": {"image_size": 64}}


def load_forensic_model(ckpt_label: str):
    if ckpt_label in _LOADED_MODELS:
        return _LOADED_MODELS[ckpt_label]

    rel_path, arch = CHECKPOINTS[ckpt_label]
    ckpt_path = ROOT_DIR / rel_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No existe el checkpoint: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    cfg = load_base_config()
    if isinstance(checkpoint, dict) and "config" in checkpoint and isinstance(checkpoint["config"], dict):
        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in checkpoint["config"].items()}
    cfg.setdefault("model", {})
    cfg["model"] = dict(cfg["model"])
    cfg["model"]["architecture"] = arch
    cfg["model"]["pretrained"] = False
    cfg["model"]["image_size"] = 64

    from src.models.architectures import build_model
    model = build_model(cfg).to(DEVICE)

    clean_sd = {
        k.replace("_orig_mod.", "").replace("module.", ""): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    _LOADED_MODELS[ckpt_label] = model
    return model


_TO_TENSOR = transforms.ToTensor()
_NORMALIZE_RGB = transforms.Normalize(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)
_CENTER_CROP_64 = ForensicCropOrResize(size=64, train=False, allow_random_crop=False)


def preprocess_patch_and_fft(patch_64: Image.Image):
    """Genera los tensores RGB normalizado, FFT 2D y RAW [0, 1] idénticos a src/data/dataset.py."""
    rgb_raw = _TO_TENSOR(patch_64.convert("RGB"))  # (3, 64, 64) float32 en [0, 1]
    fft_tensor = compute_fft_log_spectrum(rgb_raw, eps=1e-6, normalize=True)
    rgb_norm = _NORMALIZE_RGB(rgb_raw)
    return rgb_norm, fft_tensor, rgb_raw


def apply_jpeg_simulation(pil_img: Image.Image, quality: int) -> Image.Image:
    """Aplica recompresión JPEG 4:2:0 idéntica a FixedJPEGCompression de src/data/forensics.py."""
    if quality >= 100:
        return pil_img.convert("RGB")
    return apply_jpeg_compression(pil_img, int(quality))


def extract_patches_64(pil_img: Image.Image, multi_patch: bool):
    """Extrae parche central 64x64 o 4 cuadrantes nativos 64x64 idénticos a src/data/dataset.py."""
    img = pil_img.convert("RGB")
    if not multi_patch:
        return [_CENTER_CROP_64(img)]
    return extract_four_quadrant_patches(img, size=64)


def render_forensic_panel(patch_64: Image.Image):
    """Genera el panel visual oscuro con el parche nativo 64x64, residuo SRM y espectro FFT 2D."""
    arr = np.asarray(patch_64, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    kernel = np.array([[-1, 2, -1],
                       [ 2,-4,  2],
                       [-1, 2, -1]], dtype=np.float32) / 4.0
    t_gray = torch.from_numpy(gray * 255.0).unsqueeze(0).unsqueeze(0)
    t_kern = torch.from_numpy(kernel).unsqueeze(0).unsqueeze(0)
    res = F.conv2d(t_gray, t_kern, padding=1).squeeze().numpy()
    res_tlu = np.clip(res, -3.0, 3.0) / 3.0

    h, w = gray.shape
    hann = np.outer(np.hanning(h), np.hanning(w))
    centered = (gray - gray.mean()) * hann
    fft2 = np.fft.fftshift(np.fft.fft2(centered))
    mag_log = np.log(np.abs(fft2) + 1e-6)

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#0f172a",
        "text.color": "#e2e8f0",
        "axes.labelcolor": "#94a3b8",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    axes[0].imshow(patch_64)
    axes[0].set_title("1. Parche Nativo 64×64 (Escala 1:1)", fontsize=9.5, fontweight="bold", pad=8)
    axes[0].axis("off")

    im1 = axes[1].imshow(res_tlu, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[1].set_title("2. Residuo Paso Alto SRM (TLU τ=3)", fontsize=9.5, fontweight="bold", pad=8)
    axes[1].axis("off")
    cb1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.outline.set_edgecolor("#334155")

    im2 = axes[2].imshow(mag_log, cmap="magma")
    axes[2].set_title("3. Espectro Log-Magnitud FFT 2D", fontsize=9.5, fontweight="bold", pad=8)
    axes[2].axis("off")
    cb2 = plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.outline.set_edgecolor("#334155")

    plt.tight_layout(pad=1.2)
    return fig


def run_forward(model, rgb_batch: torch.Tensor, fft_batch: torch.Tensor, raw_batch: torch.Tensor):
    """Llama a model.forward() con AMP autocast igual que src/evaluate.py."""
    use_amp = DEVICE.type == "cuda"
    with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
        return model(rgb=rgb_batch, fft=fft_batch, raw=raw_batch)


def extract_logits_and_gates(out):
    if isinstance(out, dict):
        logits = out.get("logits", out.get("logit", out.get("out")))
        gates = out.get("gates", out.get("gate_weights", out.get("modality_weights")))
        return logits, gates
    if isinstance(out, (tuple, list)):
        logits = out[0]
        gates = out[1] if len(out) > 1 and torch.is_tensor(out[1]) else None
        return logits, gates
    return out, None


def run_auto_ensemble(rgb_batch: torch.Tensor, fft_batch: torch.Tensor, raw_batch: torch.Tensor):
    """Evalúa todos los especialistas cargados y atribuye el generador más probable."""
    candidates = [
        ("Stable Diffusion v1.4 (Exp. 1 · GenImage)", "Exp. 1 — ForensicFusionNet (GenImage SD v1.4 · AUC 0.9997)"),
        ("cGAN Pix2Pix (Exp. 2A · Dominio Facial)", "Exp. 2A — ForensicFusionNet (CelebA + Pix2Pix · AUC 0.9963)"),
        ("Difusión DDIM (Exp. 2B · Dominio Facial)", "Exp. 2B — ForensicFusionNet (CelebA + DDIM · AUC 0.9725)"),
        ("Transferencia OOD General (Exp. 1 · SRM-Only)", "Exp. 1 — SRM-Only (Alta transferencia OOD · Pix2Pix 0.806)"),
    ]
    best_prob = -1.0
    best_source = "Ningún checkpoint disponible en disco"
    best_gates = None
    breakdown = []

    for source_name, label in candidates:
        if label not in CHECKPOINTS:
            continue
        rel_path = CHECKPOINTS[label][0]
        if not (ROOT_DIR / rel_path).exists():
            continue
        m = load_forensic_model(label)
        with torch.no_grad():
            out = run_forward(m, rgb_batch, fft_batch, raw_batch)
            logits, gates = extract_logits_and_gates(out)
            prob = float(torch.sigmoid(logits.float()).mean().item())
            breakdown.append((source_name, prob))
            if prob > best_prob:
                best_prob = prob
                best_source = source_name
                best_gates = gates.float().mean(dim=0).detach().cpu().numpy() if gates is not None else None

    if best_prob < 0:
        raise FileNotFoundError("No se encontró ningún archivo best_model.pt en outputs/ para ejecutar el modo Auto.")

    return best_prob, best_source, best_gates, breakdown


def build_verdict_html(
    prob_ai: float,
    threshold: float,
    gates,
    jpeg_q: int,
    multi_patch: bool,
    n_patches: int,
    orig_size,
    attributed_source: str = None,
    breakdown: list = None,
):
    is_ai = prob_ai >= threshold
    accent = "#ef4444" if is_ai else "#10b981"
    bg_badge = "rgba(239, 68, 68, 0.14)" if is_ai else "rgba(16, 185, 129, 0.14)"
    border_badge = "rgba(239, 68, 68, 0.45)" if is_ai else "rgba(16, 185, 129, 0.45)"
    verdict_title = "SINTÉTICA · GENERADA POR IA" if is_ai else "FOTOGRAFÍA REAL · SENSOR ÓPTICO"
    verdict_icon = "⚠" if is_ai else "✓"

    jpeg_label = "Sin compresión (PNG nativo)" if jpeg_q >= 100 else f"JPEG Q={jpeg_q}"
    crop_label = f"Multi-parche ({n_patches}×64×64)" if multi_patch else "Parche central 64×64 (1:1)"

    attribution_html = ""
    if attributed_source is not None:
        attr_text = (
            f"Arquitectura atribuida: <strong style='color:#f8fafc;'>{attributed_source}</strong>"
            if is_ai else
            "Atribución: <strong style='color:#10b981;'>Ningún especialista detecta huella sintética sobre el umbral</strong>"
        )
        chips_html = ""
        if breakdown:
            chips = "".join(
                f"<span style='background:#0f172a; border:1px solid #1e293b; padding:3px 8px; border-radius:6px; font-size:11px; color:#cbd5e1;'>"
                f"{name.split(' (')[0]}: <strong style='color:{'#fca5a5' if p >= threshold else '#6ee7b7'};'>{p*100:.1f}%</strong></span>"
                for name, p in breakdown
            )
            chips_html = f"<div style='display:flex; flex-wrap:wrap; gap:6px; margin-top:8px;'>{chips}</div>"

        attribution_html = f"""
        <div style="margin-top:12px; padding:10px 12px; background:rgba(56, 189, 248, 0.08); border:1px solid rgba(56, 189, 248, 0.25); border-radius:8px; font-size:12px; color:#bae6fd;">
            <div>🔍 {attr_text}</div>
            {chips_html}
        </div>
        """

    gates_html = ""
    if gates is not None and gates.size == 3:
        g_rgb, g_srm, g_fft = float(gates[0]) * 100, float(gates[1]) * 100, float(gates[2]) * 100
        gates_html = f"""
        <div style="margin-top:14px; padding-top:12px; border-top:1px solid #1e293b;">
            <div style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:8px; letter-spacing:0.04em;">
                ATENCIÓN DINÁMICA DE RAMAS (GATED ATTENTION FUSION)
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px;">
                <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:8px 10px;">
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1;">
                        <span>Espacial RGB</span><strong style="color:#38bdf8;">{g_rgb:.1f}%</strong>
                    </div>
                    <div style="height:6px; background:#1e293b; border-radius:4px; margin-top:6px; overflow:hidden;">
                        <div style="width:{g_rgb:.1f}%; height:100%; background:#38bdf8;"></div>
                    </div>
                </div>
                <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:8px 10px;">
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1;">
                        <span>Residuos SRM</span><strong style="color:#a78bfa;">{g_srm:.1f}%</strong>
                    </div>
                    <div style="height:6px; background:#1e293b; border-radius:4px; margin-top:6px; overflow:hidden;">
                        <div style="width:{g_srm:.1f}%; height:100%; background:#a78bfa;"></div>
                    </div>
                </div>
                <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:8px 10px;">
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1;">
                        <span>Espectro FFT</span><strong style="color:#f59e0b;">{g_fft:.1f}%</strong>
                    </div>
                    <div style="height:6px; background:#1e293b; border-radius:4px; margin-top:6px; overflow:hidden;">
                        <div style="width:{g_fft:.1f}%; height:100%; background:#f59e0b;"></div>
                    </div>
                </div>
            </div>
        </div>
        """
    else:
        gates_html = """
        <div style="margin-top:12px; font-size:12px; color:#64748b;">
            Modelo unimodal seleccionado (las compuertas RGB / SRM / FFT se muestran al elegir <strong>ForensicFusionNet</strong>).
        </div>
        """

    return f"""
    <div style="background:#111827; border:1px solid #1e293b; border-radius:12px; padding:16px 18px; font-family:Inter,system-ui,sans-serif;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px;">
            <div style="display:inline-flex; align-items:center; gap:8px; background:{bg_badge}; border:1px solid {border_badge}; color:{accent}; padding:6px 14px; border-radius:999px; font-weight:700; font-size:13px; letter-spacing:0.03em;">
                <span>{verdict_icon}</span><span>{verdict_title}</span>
            </div>
            <div style="font-size:13px; color:#94a3b8;">
                Probabilidad IA: <strong style="color:#f8fafc; font-size:16px;">{prob_ai*100:.2f}%</strong>
                <span style="margin-left:8px; color:#64748b;">(Umbral τ = {threshold:.2f})</span>
            </div>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:14px; margin-top:12px; font-size:12px; color:#94a3b8;">
            <span>Entrada original: <strong style="color:#e2e8f0;">{orig_size[0]}×{orig_size[1]} px</strong></span>
            <span>Análisis: <strong style="color:#e2e8f0;">{crop_label}</strong></span>
            <span>Canal: <strong style="color:#e2e8f0;">{jpeg_label}</strong></span>
        </div>
        {attribution_html}
        {gates_html}
    </div>
    """


def analyze_image(input_img: Image.Image, ckpt_label: str, threshold: float, jpeg_q: int, multi_patch: bool):
    if input_img is None:
        empty_html = """
        <div style="background:#111827; border:1px dashed #334155; border-radius:12px; padding:22px; text-align:center; color:#94a3b8;">
            Carga una imagen o haz clic en cualquiera de los casos de demostración inferiores.
        </div>
        """
        return empty_html, None

    fig_forensic = None
    try:
        orig_size = input_img.size
        use_multi = bool(multi_patch) and (orig_size[0] >= 128 and orig_size[1] >= 128)
        # Paridad estricta con build_eval_pil_transform / ForensicMultiPatchDataset:
        # 1) extraer parche(s) nativo(s) 64x64 sin interpolación, 2) aplicar degradación JPEG 4:2:0
        raw_patches = extract_patches_64(input_img, multi_patch=use_multi)
        patches = [apply_jpeg_simulation(p, jpeg_q) for p in raw_patches]
        fig_forensic = render_forensic_panel(patches[0])

        processed = [preprocess_patch_and_fft(p) for p in patches]
        rgb_batch = torch.stack([item[0] for item in processed]).to(DEVICE)
        fft_batch = torch.stack([item[1] for item in processed]).to(DEVICE)
        raw_batch = torch.stack([item[2] for item in processed]).to(DEVICE)

        if ckpt_label == AUTO_LABEL:
            prob_ai, attributed_source, gates_np, breakdown = run_auto_ensemble(rgb_batch, fft_batch, raw_batch)
            verdict_html = build_verdict_html(
                prob_ai=prob_ai,
                threshold=threshold,
                gates=gates_np,
                jpeg_q=jpeg_q,
                multi_patch=use_multi,
                n_patches=len(patches),
                orig_size=orig_size,
                attributed_source=attributed_source,
                breakdown=breakdown,
            )
            return verdict_html, fig_forensic

        model = load_forensic_model(ckpt_label)
        with torch.no_grad():
            out = run_forward(model, rgb_batch, fft_batch, raw_batch)
            logits, gates = extract_logits_and_gates(out)
            prob_ai = float(torch.sigmoid(logits.float()).mean().item())
            gates_np = gates.float().mean(dim=0).detach().cpu().numpy() if gates is not None else None

        verdict_html = build_verdict_html(
            prob_ai=prob_ai,
            threshold=threshold,
            gates=gates_np,
            jpeg_q=jpeg_q,
            multi_patch=use_multi,
            n_patches=len(patches),
            orig_size=orig_size,
        )
        return verdict_html, fig_forensic

    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        err_html = f"""
        <div style="background:#111827; border:1px solid #ef4444; border-radius:12px; padding:16px; color:#fca5a5; font-size:13px;">
            <strong>Error al ejecutar el modelo:</strong> <code>{type(exc).__name__}: {exc}</code>
        </div>
        """
        return err_html, fig_forensic


def collect_curated_examples():
    ckpt_keys = list(CHECKPOINTS.keys())
    specs = [
        ("demo_samples", AUTO_LABEL, 0.50, 100),
        ("data/genimage_sd14_stratified/test/ai", AUTO_LABEL, 0.50, 100),
        ("data/genimage_sd14_stratified/test/real", AUTO_LABEL, 0.50, 100),
        ("data/cross_generator_p2/fake_pix2pix", AUTO_LABEL, 0.50, 100),
        ("data/cross_generator_p2/fake_diffusion", AUTO_LABEL, 0.50, 100),
        ("data/exp2/exp2_datos/exp2_pix2pix/test/ai", AUTO_LABEL, 0.50, 100),
    ]
    examples = []
    for folder, ckpt, thr, jq in specs:
        p = ROOT_DIR / folder
        if p.exists():
            imgs = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")))
            # demo_samples: todas las imágenes; en el resto de carpetas, solo la primera
            for img_path in (imgs if folder == "demo_samples" else imgs[:1]):
                examples.append([str(img_path), ckpt, thr, jq])
    return examples


CUSTOM_CSS = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
#hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
#hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 21px;
    font-weight: 700;
    color: #f8fafc;
}
#hero-banner p {
    margin: 0;
    font-size: 13px;
    color: #94a3b8;
    line-height: 1.45;
}
.pill-tag {
    display: inline-block;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #38bdf8;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 11.5px;
    font-weight: 600;
    margin-right: 6px;
    margin-top: 8px;
}
"""

theme = gr.themes.Base(
    primary_hue="sky",
    neutral_hue="slate",
).set(
    body_background_fill="#0b1120",
    body_text_color="#e2e8f0",
    block_background_fill="#111827",
    block_border_color="#1e293b",
    block_label_text_color="#cbd5e1",
    input_background_fill="#0f172a",
)

with gr.Blocks(title="Detector Forense IA · ETSISI-UPM") as demo:
    gr.HTML("""
    <div id="hero-banner">
        <h1>Detector Forense Multimodal de Imágenes Generadas por IA</h1>
        <p>
            Proyecto Final · Métodos Generativos (ETSISI — Universidad Politécnica de Madrid) ·
            Arquitectura entrenada 100% desde cero sobre parches nativos 64×64 sin interpolación.
        </p>
        <div>
            <span class="pill-tag">RGB Stem stride=1</span>
            <span class="pill-tag">30 Filtros Paso Alto SRM + TLU</span>
            <span class="pill-tag">FFT 2D + Perfil Radial 1D</span>
            <span class="pill-tag">Gated Attention Fusion</span>
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            in_image = gr.Image(
                type="pil",
                label="Imagen de entrada (cualquier resolución)",
                height=250,
            )
            in_model = gr.Dropdown(
                choices=list(CHECKPOINTS.keys()),
                value=AUTO_LABEL,
                label="Modelo / Checkpoint Forense",
            )
            with gr.Row():
                in_thresh = gr.Slider(
                    minimum=0.05, maximum=0.95, value=0.50, step=0.01,
                    label="Umbral τ (0.50 estándar · 0.20 OOD DDIM)",
                )
                in_jpeg = gr.Slider(
                    minimum=50, maximum=100, value=100, step=5,
                    label="Calidad JPEG (100 = sin pérdida)",
                )
            in_multi = gr.Checkbox(
                value=True,
                label="Modo Multi-Parche automático (4 cuadrantes 64×64 si la imagen ≥ 128 px)",
            )
            btn_run = gr.Button("Analizar Huella Forense", variant="primary", size="lg")

        with gr.Column(scale=7):
            out_verdict = gr.HTML(
                value="""
                <div style="background:#111827; border:1px dashed #334155; border-radius:12px; padding:22px; text-align:center; color:#94a3b8;">
                    Carga una imagen o haz clic en cualquiera de los casos de demostración inferiores.
                </div>
                """
            )
            out_plot = gr.Plot(label="Inspección Física: Espacio Nativo, Residuo SRM y Espectro FFT 2D")

    examples = collect_curated_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[in_image, in_model, in_thresh, in_jpeg],
            label="Casos de demostración (clic para rellenar, después pulsa Analizar Huella Forense)",
        )

    btn_run.click(
        fn=analyze_image,
        inputs=[in_image, in_model, in_thresh, in_jpeg, in_multi],
        outputs=[out_verdict, out_plot],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=theme, css=CUSTOM_CSS)