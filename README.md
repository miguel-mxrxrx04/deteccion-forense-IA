# Detección Forense de Imágenes Generadas por IA

Proyecto Final de **Métodos Generativos** (ETSISI — Universidad Politécnica de Madrid)  
**Tema de referencia (`enunciado.pdf`):** *Detección forense de uso de IA* — Corvi et al., ICASSP 2023 `[8]`.

---

## ¿Qué hace este proyecto?

Entrenamos **100 % desde cero** (`seed=42`, sin *backbones* preentrenados) un detector forense multimodal que estima la probabilidad de que una imagen haya sido sintetizada por un modelo generativo (**GAN** o **Difusión**) frente a una fotografía real, armonizando todo el pipeline a **parches nativos 1:1 de $64\times 64$ píxeles sin interpolación** para evaluar sin sesgos de remuestreo tanto el benchmark **GenImage (Stable Diffusion v1.4)** como nuestros propios generadores entrenados desde cero en la **Práctica 2** (cGAN SPADE-Pix2Pix y Difusión DDIM *v-prediction* sobre CelebAMask-HQ).

El estudio responde experimentalmente a tres preguntas científicas:

1. **¿Qué dominio físico aporta mayor evidencia forense?** Comparamos mediante un estudio de ablación controlado píxeles espaciales (`rgb_only`), residuos de ruido paso alto con 30 filtros SRM (`srm_only`), análisis frecuencial 2D + perfil azimutal 1D (`fft_only`) y nuestra fusión adaptativa por compuertas (`forensic_fusion`).
2. **¿Cómo responde cada rama ante degradaciones post-procesado?** Evaluamos compresión **JPEG ($Q=90, 75, 50$)**, **reescalado ($0,5\times \to 1,0\times$)** y desenfoque gaussiano, analizando cómo las compuertas de atención reequilibran dinámicamente las ramas cuando desaparecen las altas frecuencias.
3. **¿Generaliza *zero-shot* a generadores y dominios semánticos no vistos?** Evaluamos sin reentrenar sobre nuestras propias imágenes $64\times 64$ de la Práctica 2 (`real_celeba` vs. `fake_pix2pix` y `real_celeba` vs. `fake_diffusion`).

---

## Arquitectura Multimodal y Estudio de Ablación

| ID | Modelo (`configs/config.yaml`) | Parámetros | Entrada ($64\times 64$ nativo) | Qué captura |
| :--- | :--- | ---: | :--- | :--- |
| **M1** | `rgb_only` | 2,97 M | Parche RGB (*stem* `stride=1` + SE-ResNet) | Textura y color espacial sin submuestreo temprano |
| **M2** | `srm_only` | 2,98 M | **30 filtros paso alto SRM $5\times 5$** + TLU + SE-ResNet | Micro-residuos de ruido (PRNU vs. generador) anulando contenido semántico |
| **M3** | `fft_only` | 1,53 M | **FFT 2D (`fftshift`)** + CoordConv + **Perfil Azimutal 1D** ($R=32$) | Picos periódicos de *upsampling* y caída radial de potencia $1/f^\alpha$ |
| **M4** | `forensic_fusion` | 7,88 M | **RGB + 30-SRM + FFT (2D+1D)** con `GatedAttentionFusion` | Fusión adaptativa por imagen con pesos interpretables $[g_{\text{RGB}}, g_{\text{SRM}}, g_{\text{FFT}}]$ |

---

## Datos y Armonización a Escala Nativa ($64\times 64$)

### 1. Conjunto Principal: GenImage — Stable Diffusion v1.4 (`data/genimage_sd14_stratified/`)
- **Origen:** [`nebula/GenImage-arrow`](https://huggingface.co/datasets/nebula/GenImage-arrow) (`sd14`, Zhu et al., NeurIPS 2023), descargado en `streaming=True` y deduplicado globalmente por hash MD5:
  - **Train:** `8.000` imágenes (`4.000 real` / `4.000 ai`) $\to$ `RandomCrop(64, 64)` nativo 1:1 + aumentos JPEG ($Q\in[50,95]$) y desenfoque.
  - **Validation:** `1.500` imágenes (`750 real` / `750 ai`) $\to$ `CenterCrop(64, 64)` nativo 1:1.
  - **Test In-Domain:** `1.500` imágenes (`750 real` / `750 ai`) $\to$ `CenterCrop(64, 64)` nativo 1:1 y evaluación multi-parche de **4 cuadrantes** ($4\times 64\times 64$ sin interpolación).

### 2. Conjunto *Cross-Generator* Propio: Práctica 2 (`data/cross_generator_p2/`)
Extraído a resolución nativa **$64\times 64$** mediante muestreo exacto de centros de celda (`extract_practica2.py --native-64`, sin filtrado paso bajo de interpolación) a partir de las salidas finales de los cuadernos en `practica2_ref/`:
- `real_celeba/`: **28** rostros reales de CelebAMask-HQ ($64\times 64$).
- `fake_pix2pix/`: **18** rostros generados por nuestra **cGAN SPADE-Pix2Pix** ($64\times 64$).
- `fake_diffusion/`: **62** rostros generados por nuestra **Difusión DDIM *v-prediction* (50 pasos)** ($64\times 64$).

---

## Resumen de Resultados Experimentales (`outputs/resultados_consolidados.json`)

### 1. Ablación *In-Domain* (Test GenImage SD v1.4, $64\times 64$ nativo, $N=1\,500$)

| Modelo | AUC-ROC (1-Parche) $\uparrow$ | Bal. Acc. $\uparrow$ | F1-Score $\uparrow$ | EER $\downarrow$ | AUC-ROC (4-Quad) $\uparrow$ | EER (4-Quad) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: `rgb_only`** | 0,9603 | 0,8900 | 0,8893 | 0,1107 | 0,9772 | 0,0700 |
| **M2: `srm_only` (30 HPF)** | 0,9977 | **0,9880** | **0,9880** | 0,0100 | 0,9983 | 0,0053 |
| **M3: `fft_only` (2D+1D)** | 0,9867 | 0,9433 | 0,9430 | 0,0547 | 0,9988 | 0,0153 |
| **M4: `forensic_fusion`** | **0,9997** | 0,9833 | 0,9836 | **0,0087** | **0,9997** | **0,0040** |

> En test limpio, `forensic_fusion` asigna espontáneamente **`g_SRM = 0,48`, `g_FFT = 0,44` y `g_RGB = 0,08`** (92,3 % del peso en las ramas forenses físicas).

### 2. Robustez ante Post-Procesado (AUC-ROC $\uparrow$) y Adaptación de Compuertas

| Modelo | Limpio | JPEG $Q=90$ | JPEG $Q=75$ | JPEG $Q=50$ | Reescalado $0,5\times$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1: `rgb_only`** | 0,9603 | 0,9415 | **0,9255** | **0,9117** | **0,7981** |
| **M2: `srm_only`** | 0,9977 | 0,9493 | 0,9081 | 0,8512 | 0,6091 |
| **M3: `fft_only`** | 0,9867 | 0,8634 | 0,8190 | 0,7706 | 0,5385 |
| **M4: `forensic_fusion`** | **0,9997** | **0,9529** | 0,9227 | 0,8885 | 0,7745 |

> Cuando JPEG $Q=50$ o el reescalado $0,5\times$ destruyen las altas frecuencias, `forensic_fusion` reajusta dinámicamente `g_RGB` de **`0,08` $\to$ `0,54–0,57`**, evitando el colapso de las ramas puramente frecuenciales/residuales.

### 3. Generalización *Zero-Shot Cross-Generator* sobre Práctica 2 ($64\times 64$ nativo)

| Subconjunto OOD | `M1: rgb_only` AUC | `M2: srm_only` AUC | `M3: fft_only` AUC | `M4: forensic_fusion` AUC |
| :--- | :---: | :---: | :---: | :---: |
| **`real_celeba` vs. `fake_pix2pix` (cGAN)** | 0,3849 | **0,8056** | 0,5298 | 0,7738 |
| **`real_celeba` vs. `fake_diffusion` (DDIM)** | 0,3762 | **0,7016** | 0,4574 | 0,5662 |
| **Práctica 2 Global ($N=108$)** | 0,3781 | **0,7248** | 0,4737 | 0,6129 |

---

## Reproducción Completa (Paso a Paso)

```bash
# 1. Crear y activar el entorno Conda
conda create -n forense-ia python=3.11 -y
conda activate forense-ia
pip install -r requirements.txt

# 2. Descargar dataset principal estratificado GenImage (SD v1.4) en streaming y extraer Práctica 2 (64x64 nativo)
python -m src.data.download --config configs/config.yaml
python -m src.data.extract_practica2 --native-64

# 3. Entrenar desde cero los 4 modelos del estudio de ablación (seed=42, AMP, parches nativos 64x64)
python -m src.train --config configs/config.yaml --architecture rgb_only --exp-name rgb_only --num-workers 2
python -m src.train --config configs/config.yaml --architecture srm_only --exp-name srm_only --num-workers 2
python -m src.train --config configs/config.yaml --architecture fft_only --exp-name fft_only --num-workers 2
python -m src.train --config configs/config.yaml --architecture forensic_fusion --exp-name forensic_fusion --num-workers 2

# 4. Ejecutar batería consolidada de evaluación y generar tablas booktabs para Overleaf
python -m src.evaluate --consolidate --num-workers 2

# 5. Generar figuras científicas a 300 DPI en outputs/figuras_paper/
python -m src.explainability --checkpoint outputs/forensic_fusion/best_model.pt --num-workers 2
```

---

## Artefactos Listos para el Informe en $\text{\LaTeX}$ (Overleaf)

- **Tablas LaTeX (`booktabs`):** `outputs/tabla_latex_resultados.tex`
- **Métricas consolidadas:** `outputs/resultados_consolidados.json`
- **Figuras científicas a 300 DPI (`outputs/figuras_paper/`):**
  - `fig1_espectro_fft2d_promedio.png` — Espectros FFT 2D medios y diferencia espectral (GenImage SD v1.4 + Práctica 2).
  - `fig2_caida_radial_azimutal_1d.png` — Caída radial azimutal 1D y huella diferencial $\Delta S(r)$ (Real vs. SD v1.4 vs. DDIM vs. Pix2Pix).
  - `fig3_mapas_residuos_srm.png` y `fig3b_atlas_30_filtros_srm.png` — Mapas visuales de residuos paso alto SRM y banco de 30 filtros $5\times 5$.
  - `fig4_gradcam_espacial_espectral_aciertos_fallos.png` — Mapas Grad-CAM espaciales y espectrales sobre aciertos (`TN`, `TP`) y fallos (`FP`, `FN`).
  - `fig5_comparativa_ablacion_robustez.png` y `fig6_adaptacion_compuertas_gates.png` — Curvas comparativas de ablación, robustez JPEG/reescalado y adaptación dinámica de compuertas.
- **Documentación matemática y guía del paper:** `EXPLICACION_TECNICA.md`

---

## Referencias Principales

- R. Corvi et al., *"On the detection of synthetic images generated by diffusion models,"* IEEE ICASSP 2023.
- J. Fridrich & J. Kodovský, *"Rich models for steganalysis of digital images,"* IEEE TIFS 2012.
- R. Durall et al., *"Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions,"* CVPR 2020.
- S.-Y. Wang et al., *"CNN-generated images are surprisingly easy to spot... for now,"* CVPR 2020.
- D. Gragnaniello et al., *"Are GAN generated images easy to detect? A critical analysis of the state-of-the-art,"* ICME 2021.
- M. Zhu et al., *"GenImage: A million-scale benchmark for detecting AI-generated image,"* NeurIPS 2023.
- J. Hu et al., *"Squeeze-and-excitation networks,"* CVPR 2018.
