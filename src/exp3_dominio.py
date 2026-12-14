"""
Experimento 3: mismo generador (Stable Diffusion v1.4), distinto dominio (caras).

Usa los 4 modelos del Experimento 1 SIN reentrenarlos. Solo cambia el contenido:
  - Exp. 1:      objetos de ImageNet  vs. objetos generados con SD v1.4
  - Exp. 3:      caras reales (WIDER) vs. caras generadas con SD v1.4

Uso (desde la raíz del repositorio):
  python -m src.exp3_dominio generar  --n 500   # caras falsas con SD v1.4 (necesita GPU)
  python -m src.exp3_dominio reales   --n 500   # caras reales de WIDER FACE
  python -m src.exp3_dominio evaluar            # AUC, EER y pesos de la compuerta

Ninguna imagen se reescala: se recorta el parche central de 64x64, igual que en el Exp. 1.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DATOS = Path("data/exp3_sd14_caras")
SALIDA = Path("outputs/exp3_dominio")
MODELOS = ["rgb_only", "srm_only", "fft_only", "forensic_fusion"]
LADO_REAL = 128  # recorte guardado de cada cara real (el test usa los 64x64 centrales)
CARA_MINIMA, CARA_MAXIMA = 120, 400  # tamaño de la cara real en píxeles, parecido al de SD

# Plantilla "photo of ..." como en GenImage, con personas variadas.
PERSONAS = [
    "a young woman", "a young man", "a middle-aged woman", "a middle-aged man",
    "an elderly woman", "an elderly man", "an Asian woman", "an Asian man",
    "a Black woman", "a Black man", "a Latina woman", "a Latino man",
    "a woman with glasses", "a man with a beard", "a smiling woman", "a smiling man",
]


def lamina(carpeta: Path, destino: Path, n: int = 48) -> None:
    """Lámina con los parches 64x64 que ve el modelo, para revisarlos a ojo."""
    from src.data.forensics import ForensicCropOrResize

    recorte = ForensicCropOrResize(size=64, train=False, allow_random_crop=False)
    rutas = sorted(carpeta.glob("*.png"))[:n]
    hoja = Image.new("RGB", (12 * 66, ((len(rutas) + 11) // 12) * 66), "white")
    for i, r in enumerate(rutas):
        with Image.open(r) as im:
            hoja.paste(recorte(im.convert("RGB")), ((i % 12) * 66, (i // 12) * 66))
    destino.parent.mkdir(parents=True, exist_ok=True)
    hoja.save(destino)
    print(f"Revisa a ojo: {destino}")


def generar(n: int, semilla: int) -> None:
    import torch
    from diffusers import StableDiffusionPipeline

    if not torch.cuda.is_available():
        raise SystemExit("No se detecta la GPU: con CPU tardaría demasiado.")
    destino = DATOS / "ai"
    destino.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4", variant="fp16", torch_dtype=torch.float16
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    for i in range(n):
        ruta = destino / f"ai_{i:04d}.png"
        if ruta.exists():  # permite parar y continuar
            continue
        prompt = f"photo of the face of {PERSONAS[i % len(PERSONAS)]}"
        for intento in range(5):
            g = torch.Generator("cuda").manual_seed(semilla + i + 100_000 * intento)
            r = pipe(prompt, height=512, width=512, num_inference_steps=50,
                     guidance_scale=7.5, generator=g)
            # El filtro de seguridad devuelve una imagen negra: se prueba otra semilla.
            if not (r.nsfw_content_detected and r.nsfw_content_detected[0]):
                r.images[0].save(ruta)  # PNG sin pérdida, como en GenImage
                break
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{n} caras generadas")
    lamina(destino, SALIDA / "revisar_ai.png")


def leer_anotaciones(texto: str) -> list[tuple[int, str, tuple[int, int, int, int]]]:
    """Cara nítida más grande de cada foto de WIDER FACE: (tamaño, ruta, caja)."""
    lineas = texto.splitlines()
    caras, i = [], 0
    while i < len(lineas):
        nombre = lineas[i].strip()
        if not nombre:
            i += 1
            continue
        total = int(lineas[i + 1])
        filas = max(total, 1)  # con 0 caras hay una línea de relleno
        mejor = None
        for fila in lineas[i + 2 : i + 2 + filas]:
            x, y, w, h, borrosa, _, _, invalida, tapada, _ = map(int, fila.split()[:10])
            nitida = total and not (borrosa or invalida or tapada)
            if nitida and min(w, h) >= CARA_MINIMA and max(w, h) <= CARA_MAXIMA:
                if mejor is None or min(w, h) > mejor[0]:
                    mejor = (min(w, h), nombre, (x, y, w, h))
        if mejor:
            caras.append(mejor)
        i += 2 + filas
    return caras


def reales(n: int, semilla: int) -> None:
    from huggingface_hub import hf_hub_download

    repo = dict(repo_id="CUHK-CSE/wider_face", repo_type="dataset")
    with zipfile.ZipFile(hf_hub_download(filename="data/wider_face_split.zip", **repo)) as z:
        texto = z.read("wider_face_split/wider_face_val_bbx_gt.txt").decode()
    caras = leer_anotaciones(texto)
    np.random.default_rng(semilla).shuffle(caras)

    destino = DATOS / "real"
    destino.mkdir(parents=True, exist_ok=True)
    for vieja in destino.glob("*.png"):
        vieja.unlink()
    usadas = []
    with zipfile.ZipFile(hf_hub_download(filename="data/WIDER_val.zip", **repo)) as z:
        for tam, nombre, (x, y, w, h) in caras:
            if len(usadas) == n:
                break
            with Image.open(io.BytesIO(z.read(f"WIDER_val/images/{nombre}"))) as im:
                im = im.convert("RGB")
            izq, arr = x + w // 2 - LADO_REAL // 2, y + h // 2 - LADO_REAL // 2
            if izq < 0 or arr < 0 or izq + LADO_REAL > im.width or arr + LADO_REAL > im.height:
                continue
            # Recorte 1:1, sin interpolar. PNG para no añadir otra compresión.
            im.crop((izq, arr, izq + LADO_REAL, arr + LADO_REAL)).save(
                destino / f"real_{len(usadas):04d}.png")
            usadas.append({"imagen": nombre, "caja": [x, y, w, h]})
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "caras_reales_usadas.json").write_text(json.dumps(usadas, indent=1), encoding="utf-8")
    print(f"{len(usadas)} caras reales guardadas (pedidas: {n})")
    lamina(destino, SALIDA / "revisar_real.png")


def intervalo_auc(y: np.ndarray, p: np.ndarray, semilla: int, b: int = 2000) -> list[float]:
    """Intervalo de confianza del 95 % con bootstrap por clase."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(semilla)
    r, f = p[y == 0], p[y == 1]
    etiquetas = np.r_[np.zeros(len(r)), np.ones(len(f))]
    aucs = [roc_auc_score(etiquetas, np.r_[rng.choice(r, len(r)), rng.choice(f, len(f))])
            for _ in range(b)]
    return [float(v) for v in np.percentile(aucs, [2.5, 97.5])]


def evaluar(semilla: int) -> None:
    import torch
    from torch.utils.data import DataLoader

    from src.data.dataset import ForensicImageDataset, build_eval_pil_transform
    from src.data.forensics import FixedJPEGCompression
    from src.evaluate import predict_loader
    from src.metrics import compute_forensic_metrics
    from src.models import build_model
    from src.utils import get_device, set_seed

    set_seed(42)
    n = {c: len(list((DATOS / c).glob("*.png"))) for c in ("real", "ai")}
    if not all(n.values()):
        raise SystemExit(f"Faltan imágenes: {n}. Ejecuta antes 'generar' y 'reales'.")
    print(f"Imágenes: {n}")
    exp1 = json.loads(Path("outputs/resultados_consolidados.json").read_text(encoding="utf-8"))
    device = get_device("auto")
    condiciones = {"Limpio": (None, "Clean Test"), "JPEG 90": (FixedJPEGCompression(90), "JPEG Q=90")}

    filas, puntuaciones = [], []
    for nombre in MODELOS:
        ck = torch.load(f"outputs/{nombre}/best_model.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        modelo = build_model(cfg).to(device)
        modelo.load_state_dict(ck["model_state_dict"])
        d = cfg["data"]
        for cond, (degradacion, clave) in condiciones.items():
            ds = ForensicImageDataset(
                DATOS, image_size=int(d["image_size"]),
                normalize_mean=tuple(d["normalize_mean"]), normalize_std=tuple(d["normalize_std"]),
                pil_transform=build_eval_pil_transform(cfg, degradation=degradacion),
                fft_eps=float(d["forensics"]["fft_log_eps"]),
                fft_normalize=bool(d["forensics"]["fft_normalize"]),
                allowed_subdirs=["real", "ai"],
            )
            y, p, pesos = predict_loader(modelo, DataLoader(ds, batch_size=64), device,
                                         use_amp=device.type == "cuda")
            m = compute_forensic_metrics(y, p, threshold=0.5)
            bajo, alto = intervalo_auc(y, p, semilla)
            filas.append({
                "modelo": nombre, "condicion": cond, "n_real": n["real"], "n_ai": n["ai"],
                "auc_exp1_objetos": exp1["models"][nombre]["conditions"][clave]["auc_roc"],
                "auc_exp3_caras": m["auc_roc"], "ic95_bajo": bajo, "ic95_alto": alto,
                "eer": m["eer"],
                "reales_bien": float((p[y == 0] < 0.5).mean()),
                "falsas_bien": float((p[y == 1] >= 0.5).mean()),
                **{f"peso_{k}": v for k, v in pesos.items()},
            })
            puntuaciones += [{"modelo": nombre, "condicion": cond, "imagen": Path(s[0]).name,
                              "etiqueta": int(a), "prob_ia": float(b)}
                             for s, a, b in zip(ds.samples, y, p)]
            f = filas[-1]
            print(f"{nombre:16s} {cond:8s} objetos={f['auc_exp1_objetos']:.4f}  "
                  f"caras={f['auc_exp3_caras']:.4f} [{bajo:.3f}, {alto:.3f}]  EER={f['eer']:.4f}  "
                  f"reales bien={f['reales_bien']:.1%}  falsas bien={f['falsas_bien']:.1%}")

    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "resultados_exp3.json").write_text(json.dumps(filas, indent=2), encoding="utf-8")
    with open(SALIDA / "puntuaciones_exp3.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(puntuaciones[0]))
        w.writeheader()
        w.writerows(puntuaciones)
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paso", choices=["generar", "reales", "evaluar"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--semilla", type=int, default=2026)
    a = ap.parse_args()
    if a.paso == "evaluar":
        evaluar(a.semilla)
    else:
        {"generar": generar, "reales": reales}[a.paso](a.n, a.semilla)
