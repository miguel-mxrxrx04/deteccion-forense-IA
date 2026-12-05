# Documentación Técnica y Fundamentación Matemática — Detección Forense de Imágenes Generadas por IA

**Asignatura:** Métodos Generativos (ETSISI — Universidad Politécnica de Madrid)  
**Tema de Referencia (`enunciado.pdf`):** *Detección forense de uso de IA* — Corvi et al., ICASSP 2023 `[8]`  
**Entorno Reproducible:** Conda `forense-ia` (Python 3.11, PyTorch 2.15 + CUDA, `seed=42`, 100 % entrenado desde cero sin *backbones* preentrenados)

---

## 1. Alineación con `enunciado.pdf` y Estructura Recomendada del Informe en $\text{\LaTeX}$

De acuerdo con las directrices normativas y académicas de `enunciado.pdf`, el entregable escrito (~3–5 páginas en formato $\text{\LaTeX}$ UPM) y la defensa oral de 10 minutos (15–16 de diciembre) exigen **dos secciones claramente diferenciadas** conectadas con los modelos generativos estudiados durante la asignatura (**AE / VAE, GAN y Modelos de Difusión**):

| Sección exigida en `enunciado.pdf` | Contenido científico y conexión con la asignatura | Módulos y artefactos de respaldo en este repositorio |
| :--- | :--- | :--- |
| **1. Estudio del Estado del Arte (SoA)** | Evolución desde detectores espaciales sobre GANs (*CNNSpot*, Wang et al., 2020) y filtros esteganográficos de residuos (*SRM*, Fridrich & Kodovský, 2012) hacia el análisis espectral 2D/azimutal (Durall et al., 2020; Dzanic et al., 2020) y la detección de **Modelos de Difusión** (**Corvi et al., ICASSP 2023 `[8]`**; *GenImage*, Zhu et al., 2023; sesgo de compresión JPEG de Grommelt et al., 2024). | `src/data/forensics.py`, `src/explainability.py` (`average_2d_fft_spectra.png`, `azimuthal_frequency_profile.png`, `cross_generator_p2_spectra.png`) |
| **2. Metodología, Experimentos y Conclusiones** | Por qué cada familia generativa deja huellas físicas distintas (convolución transpuesta / *upsampling* en **cGAN Pix2Pix** y decodificador **VAE** de **Stable Diffusion v1.4**; proceso iterativo de eliminación de ruido con *v-prediction* en **DDIM**), diseño del detector **100 % desde cero** (`ForensicFusionNet`), estudio de **ablación de 4 ramas**, test de **robustez JPEG/reescalado** y **generalización *zero-shot* sobre la Práctica 2**. | `src/models/forensic_layers.py`, `src/models/architectures.py`, `src/train.py`, `src/evaluate.py` (`results_table.tex`, `modality_gates_shift.png`, `forensic_gradcam_gallery.png`) |

### Justificación del Entrenamiento 100 % Desde Cero (`pretrained: false`, `seed: 42`)
1. **Coherencia metodológica con la Práctica 2:** Tanto la cGAN SPADE-Pix2Pix (`practica2_ref/pix2pix_v4.ipynb`) como el modelo de difusión condicional DDIM (`practica2_ref/modelo-difusion-completo_2.ipynb`) se entrenaron desde pesos aleatorios sin *transfer learning*.
2. **Aislamiento de huellas físicas frente a atajos semánticos:** Los *backbones* preentrenados en ImageNet (ResNet/ConvNeXt estándar) aplican en su primera capa una convolución `7x7` con `stride=2` seguida de `MaxPool 3x3` (`stride=2`), destruyendo el **75 % de las frecuencias espaciales** antes del primer bloque residual y sesgando el clasificador hacia texturas semánticas de objetos de ImageNet. Al entrenar **100 % desde cero** con un *stem* sin submuestreo (`stride=1`) y filtros fijos de paso alto SRM, garantizamos que la frontera de decisión dependa exclusivamente de artefactos forenses de generación.

---

## 2. Origen Físico de las Huellas Generativas (Conexión con los Modelos de Clase)

### 2.1 Artefactos Periódicos de Sobremuestreo en GANs y Decodificadores VAE
En generadores basados en **GAN** (como el generador U-Net + SPADE de `pix2pix_v4.ipynb`) y en el **decodificador VAE** $D_\phi(z_0)$ de modelos de **Difusión Latente** (como **Stable Diffusion v1.4**, que decodifica un latente $64\times 64\times 4$ a $512\times 512\times 3$ mediante factores $\times 2$), el aumento de resolución espacial equivale matemáticamente a insertar ceros (*zero-insertion*) entre muestras seguido de un filtro convolucional $g[x, y]$:

$$u_{\uparrow 2}[2x, 2y] = u[x, y], \qquad u_{\uparrow 2}[x', y'] = 0 \text{ en otro caso.}$$

En el dominio de Fourier 2D, insertar ceros duplica y desplaza réplicas espectrales hacia los múltiplos de $\pi$ (mitad de la banda de Nyquist):

$$\mathcal{F}\{u_{\uparrow 2}\}(\omega_x, \omega_y) = U(2\omega_x, 2\omega_y) \implies Y(\omega_x, \omega_y) = G(\omega_x, \omega_y)\,U(2\omega_x, 2\omega_y).$$

Como un kernel aprendido $g$ de soporte finito ($3\times 3$ o $4\times 4$) no es un filtro paso bajo ideal sinc, sobreviven **armónicos periódicos (*checkerboard artifacts*)** visibles como picos localizados en los ejes y esquinas de $|\mathcal{F}\{I\}|$ (Corvi et al., 2023 `[8]`; Durall et al., 2020).

### 2.2 Discrepancia de Caída Espectral en Modelos de Difusión (DDPM / DDIM *v-prediction*)
Las fotografías reales capturadas por sensores ópticos obedecen estadísticamente una ley de potencias isotrópica sobre las frecuencias espaciales $f = \sqrt{u^2 + v^2}$, sumada al ruido físico del sensor (PRNU y ruido *shot* de Poisson-Gauss):

$$P_{\text{real}}(f) \propto \frac{1}{f^\alpha} + \sigma_{\text{PRNU}}^2, \qquad \alpha \approx 1.8 - 2.2.$$

Por el contrario, en un modelo de difusión (p. ej., el muestreador determinista **DDIM de 50 pasos con parametrización $\mathbf{v}$** de `modelo-difusion-completo_2.ipynb`):

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \hat{\mathbf{x}}_0 = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\mathbf{v}}_\theta(\mathbf{x}_t, \mathbf{c}, t),$$

la minimización del error cuadrático medio $\mathbb{E}[\|\mathbf{v} - \hat{\mathbf{v}}_\theta\|_2^2]$ actúa como un estimador MMSE condicional que atenúa o sobresuaviza la varianza estocástica de alta frecuencia no correlacionada (o bien introduce una envolvente espectral propia del decodificador VAE en difusión latente). Esto produce una brecha sistemática $\Delta S(r) = \bar{S}_{\text{IA}}(r) - \bar{S}_{\text{real}}(r)$ en la banda radial $r \in [0.6, 1.0]\,f_{\text{Nyquist}}$.

---

## 3. Correspondencia Exacta entre Formulación Matemática y Código Fuente

### 3.1 Banco de 30 Filtros Paso Alto SRM y Unidad Lineal Truncada (TLU)
- **Archivo:** `src/models/forensic_layers.py` (`build_30_srm_kernels`, `SRMFilterLayer`)
- **Formulación:** Aplicamos los **30 filtros canónicos $5\times 5$ de suma nula** de *Spatial Rich Models* (Fridrich & Kodovský, *IEEE TIFS* 2012):
  1. **8 filtros de 1.er orden direccionales** ($q=1$): diferencias finitas $[-1, +1]$ en las 8 direcciones cardinales/diagonales.
  2. **4 filtros de 2.º orden lineales** ($q=2$): $[-1, +2, -1]/2$ en $0^\circ, 90^\circ, 45^\circ, 135^\circ$.
  3. **8 filtros de 3.er orden asimétricos** ($q=3$): $[+1, -3, +3, -1]/3$ en 8 orientaciones.
  4. **2 filtros isotrópicos `SQUARE`** ($3\times 3$ con $q=4$ y $5\times 5$ con $q=12$).
  5. **4 filtros orientados `EDGE 3x3`** ($q=4$, rotaciones $0^\circ, 90^\circ, 180^\circ, 270^\circ$).
  6. **4 filtros orientados `EDGE 5x5`** ($q=12$, rotaciones $0^\circ, 90^\circ, 180^\circ, 270^\circ$).

  Todos verifican estrictamente la condición de paso alto $\sum_{i=-2}^{2}\sum_{j=-2}^{2} K^{(m)}_{i,j} = 0\;\;(\forall m \in \{1,\dots,30\})$, anulando regiones de luminancia constante o rampa suave y aislando el residuo de ruido $R^{(m)}(x, y)$:

  $$R^{(m)}(x, y) = \operatorname{TLU}_\tau\!\left(\sum_{c \in \{R,G,B\}} w_c \,(255 \cdot I_c * K^{(m)})(x, y)\right), \qquad \operatorname{TLU}_\tau(z) = \frac{\operatorname{clamp}(z, -\tau, +\tau)}{\tau},$$

  con pesos de luminancia ITU-R BT.601 $\mathbf{w} = [0.299, 0.587, 0.114]$ y umbral de truncamiento $\tau = 3.0$ (`requires_grad = False`, $30 \times 3 \times 5 \times 5 = 2\,250$ parámetros congelados). La truncación $\operatorname{TLU}_\tau$ impide que los bordes semánticos de alto contraste dominen numéricamente sobre las trazas débiles del generador.

### 3.2 Bloques Residuales con *Squeeze-and-Excitation* (SE) y *Stem* `stride=1`
- **Archivo:** `src/models/forensic_layers.py` (`SqueezeExcitation2d`, `SEResidualBlock`, `ForensicSEResNet`)
- **Formulación:**
  - **Stem preservador de altas frecuencias:** Convolución $3\times 3$ con `stride=1` sin `MaxPool` inicial (Gragnaniello et al., 2021; Corvi et al., 2023 `[8]`), manteniendo el tensor latente inicial a resolución nativa $256\times 256$.
  - **Atención de canal *Squeeze-and-Excitation* (Hu et al., 2018):** Dado un mapa de activaciones $\mathbf{U} \in \mathbb{R}^{C \times H' \times W'}$:

    $$z_c = \frac{1}{H'W'}\sum_{x=1}^{H'}\sum_{y=1}^{W'} U_c(x, y), \qquad \mathbf{s} = \sigma\!\big(\mathbf{W}_2\,\operatorname{SiLU}(\mathbf{W}_1 \mathbf{z})\big) \in (0,1)^C, \qquad \tilde{U}_c(x,y) = s_c \cdot U_c(x,y).$$

    Esto permite que la red pondere dinámicamente qué subconjunto de los 30 residuos SRM es informativo para cada imagen (p. ej., filtros `SQUARE 5x5` ante suavizado por difusión frente a filtros direccionales de 2.º orden ante grillas cGAN).
  - **Pooling global de doble momento ($\mu \oplus \sigma$):** Antes de la proyección densa concatenamos la media espacial y la desviación típica espacial por canal:

    $$\mathbf{p}(\mathbf{F}) = \big[\,\boldsymbol{\mu}(\mathbf{F}) \;;\; \boldsymbol{\sigma}(\mathbf{F})\,\big] \in \mathbb{R}^{2C_4}, \qquad \sigma_c(\mathbf{F}) = \sqrt{\operatorname{Var}_{x,y}(F_c) + \epsilon},$$

    capturando simultáneamente intensidad media de artefactos y homogeneidad de varianza del ruido.

### 3.3 Rama Espectral Híbrida: FFT 2D (`fftshift`) + Descriptor Azimutal 1D Diferenciable
- **Archivos:** `src/data/forensics.py` (`compute_fft_log_spectrum`, `compute_azimuthal_average`) y `src/models/forensic_layers.py` (`AzimuthalRadialDescriptor`, `FrequencySpectrumCNN`)
- **Formulación:**
  1. **Espectro 2D enventanado y centrado (`fftshift`):** Para suprimir fugas espectrales (*spectral leakage*) debidas a discontinuidades en los bordes del recorte $H\times W$, restamos la componente continua (DC) por canal y multiplicamos por una ventana de Hann 2D separable $W_{\text{Hann}}(x, y) = w_H(x)\,w_W(y)$ antes de aplicar la DFT ortonormal 2D:

     $$F_c(u, v) = \operatorname{fftshift}\!\left(\frac{1}{\sqrt{HW}}\sum_{x=0}^{H-1}\sum_{y=0}^{W-1} \big(I_c(x,y) - \bar{I}_c\big)\,W_{\text{Hann}}(x,y)\,e^{-j2\pi\left(\frac{ux}{H} + \frac{vy}{W}\right)}\right),$$

     $$S_c(u, v) = \frac{\log\big(|F_c(u,v)| + \epsilon\big) - \mu_{S_c}}{\sigma_{S_c} + \epsilon}, \qquad \epsilon = 10^{-6}.$$

  2. **CoordConv Radial 2D:** Dado que el plano frecuencial $(u, v)$ **no es invariante a traslaciones** (el centro $(H/2, W/2)$ es baja frecuencia y las esquinas son alta frecuencia), concatenamos un cuarto canal explícito $r(u,v) = \frac{1}{\sqrt{2}}\sqrt{\tilde{u}^2 + \tilde{v}^2} \in [0, 1]$ a $S(u,v)$ antes de los 4 bloques `SEResidualBlock`.
  3. **Descriptor de Caída Radial Azimutal 1D Vectorizado en GPU (`AzimuthalRadialDescriptor`):** Particionamos el plano $(u,v)$ en $R = 128$ anillos concéntricos $\Omega_r = \{(u,v) : \lfloor \tilde{r}(u,v)(R-1)\rfloor = r\}$ mediante una matriz precalculada $\mathbf{M} \in \mathbb{R}^{(HW)\times R}$ y extraemos en paralelo tanto el **decaimiento isotrópico medio** $\mu_c(r)$ como la **anisotropía azimutal** $\sigma_c(r)$:

     $$\mu_c(r) = \frac{1}{|\Omega_r|}\sum_{(u,v)\in\Omega_r} S_c(u,v), \qquad \sigma_c(r) = \sqrt{\frac{1}{|\Omega_r|}\sum_{(u,v)\in\Omega_r}\big(S_c(u,v)-\mu_c(r)\big)^2 + \epsilon}.$$

     Una red convolucional 1D procesa $[\boldsymbol{\mu}(r); \boldsymbol{\sigma}(r); r/R] \in \mathbb{R}^{(2C+1)\times R}$ hacia $\mathbf{h}_{\text{1D}} \in \mathbb{R}^{128}$, que se concatena con el *Average Pooling* y *Max Pooling* 2D ($\mathbb{R}^{512}$) para formar el *embedding* espectral $\mathbf{h}_{\text{FFT}} \in \mathbb{R}^{256}$.

### 3.4 Fusión Multimodal con Compuertas de Atención (`GatedAttentionFusion`) y Función de Pérdida
- **Archivos:** `src/models/forensic_layers.py` (`GatedAttentionFusion`), `src/models/architectures.py` (`ForensicFusionNet`, `FocalBCEWithLogitsLoss`)
- **Formulación:** Dados los $K=3$ *embeddings* de rama $\{\mathbf{h}_{\text{RGB}}, \mathbf{h}_{\text{SRM}}, \mathbf{h}_{\text{FFT}}\} \subset \mathbb{R}^{D}$ ($D=256$):

  $$\mathbf{g} = \operatorname{Softmax}\!\Big(\mathbf{W}_{g,2}\,\operatorname{GELU}\big(\mathbf{W}_{g,1}[\mathbf{h}_{\text{RGB}};\mathbf{h}_{\text{SRM}};\mathbf{h}_{\text{FFT}}]\big)\Big) \in \Delta^{K-1},$$

  $$\mathbf{h}_{\text{fused}} = \operatorname{Proj}\!\left(\left[\sum_{k=1}^{K} g_k \mathbf{h}_k \;;\; \mathbf{h}_{\text{RGB}} \;;\; \mathbf{h}_{\text{SRM}} \;;\; \mathbf{h}_{\text{FFT}}\right]\right) \in \mathbb{R}^{D}, \qquad \hat{y} = \sigma(\operatorname{MLP}(\mathbf{h}_{\text{fused}})).$$

  Las compuertas $\mathbf{g} = [g_{\text{RGB}}, g_{\text{SRM}}, g_{\text{FFT}}]$ suman 1 por imagen y aportan **explicabilidad intrínseca**, permitiendo medir cómo el detector reequilibra su confianza entre espacio, residuos y espectro cuando una compresión agresiva **JPEG ($Q=50$)** destruye las altas frecuencias (`modality_gates_shift.png`).
- **Regularización mediante *Label Smoothing* ($\varepsilon_{\text{ls}} = 0.05$):**

  $$y_{\text{smooth}} = y(1 - \varepsilon_{\text{ls}}) + \frac{\varepsilon_{\text{ls}}}{2}, \qquad \mathcal{L}_{\text{BCE}}(z, y) = -\Big(y_{\text{smooth}}\log\sigma(z) + (1-y_{\text{smooth}})\log(1-\sigma(z))\Big),$$

  evitando *logits* saturados sobre artefactos exclusivos de Stable Diffusion v1.4 y mejorando la calibración *zero-shot* sobre generadores no vistos (`fake_pix2pix`, `fake_diffusion`).

---

## 4. Datasets, Mitigación de Sesgos Forenses y Estudio de Ablación

### 4.1 Dataset Principal Estratificado (`data/genimage_sd14_stratified/`)
- **Fuente:** `nebula/GenImage-arrow` (configuración `sd14` — *GenImage*, Zhu et al., NeurIPS 2023), descargado en modo `streaming=True` sin autenticación (`src/data/download.py`).
- **Partición estratificada y libre de fugas (`seed=42`, deduplicación global por hash MD5 sobre los 11.000 archivos):**
  - **Train:** $8\,000$ imágenes ($4\,000$ `real` ImageNet + $4\,000$ `ai` Stable Diffusion v1.4).
  - **Validation:** $1\,500$ imágenes ($750$ `real` + $750$ `ai`).
  - **Test In-Domain:** $1\,500$ imágenes ($750$ `real` + $750$ `ai`), estrictamente disjuntas de `train` y `val`.
- **Persistencia sin pérdidas adicionales y mitigación del sesgo JPEG (Corvi et al. `[8]`; Grommelt et al., 2024):** Todas las muestras se persisten en formato `.png` sin pérdidas adicionales. Dado que en *GenImage* las fotografías originales provienen de ImageNet (históricamente codificadas en JPEG) mientras que las muestras de SD v1.4 se generaron en PNG, un detector ingenuo podría aprender a detectar rejillas DCT $8\times 8$ de JPEG en lugar de artefactos de difusión. Siguiendo estrictamente a **Corvi et al. (ICASSP 2023 `[8]`)**, aplicamos durante el entrenamiento aumentos aleatorios equiprobables a **ambas clases**:
  - `ForensicCropOrResize`: recorte a resolución nativa $256\times 256$ sin interpolación cuando $\min(H, W) \ge 256$.
  - `RandomJPEGCompression`: recompresión JPEG en memoria con $Q \sim \mathcal{U}(50, 95)$ y $p = 0.5$.
  - `RandomGaussianBlur`: desenfoque gaussiano $\sigma \sim \mathcal{U}(0.1, 1.5)$ con $p = 0.2$.

### 4.2 Conjunto *Cross-Generator* Propio de la Práctica 2 (`data/cross_generator_p2/`)
Extraído automáticamente y deduplicado mediante `src/data/extract_practica2.py` a partir de los cuadernos ejecutados en `practica2_ref/`:
- `real_celeba/`: **28** rostros reales de CelebAMask-HQ (etiqueta `0`).
- `fake_pix2pix/`: **18** rostros sintéticos generados por la **cGAN SPADE-U-Net + PatchGAN multiescala** de `pix2pix_v4.ipynb` (etiqueta `1`).
- `fake_diffusion/`: **62** rostros sintéticos generados por el **Modelo de Difusión Condicional DDIM (50 pasos, *v-prediction*)** de `modelo-difusion-completo_2.ipynb` (etiqueta `1`).

`src/evaluate.py` evalúa de forma *zero-shot* tanto el conjunto agregado (`OOD Cross-Gen (P2)`, $N=108$) como cada generador por separado (`OOD Pix2Pix (cGAN)` y `OOD DDIM (Diff)`).

### 4.3 Tabla de Arquitecturas del Estudio de Ablación (`configs/config.yaml`)

| ID | Valor en `model.architecture` | Dominios de entrada | Parámetros Totales | Entrenables | Congelados (SRM) | Propósito científico en la ablación |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **M1** | `rgb_only` | RGB normalizado (*stem* `stride=1` + SE-ResNet) | 2.972.257 | 2.972.257 | 0 | Línea base espacial pura entrenada desde cero. |
| **M2** | `srm_only` | 30 filtros SRM $5\times 5$ + TLU + SE-ResNet | 2.982.283 | 2.980.033 | 2.250 | Aísla la contribución del ruido residual de alta frecuencia suprimiendo contenido semántico. |
| **M3** | `fft_only` | FFT 2D (`fftshift`) + CoordConv + Perfil Azimutal 1D | 1.531.169 | 1.531.169 | 0 | Evalúa la detectabilidad puramente espectral (picos periódicos 2D + caída radial 1D). |
| **M4** | `forensic_fusion` | **RGB + 30-SRM + FFT (2D+1D)** con `GatedAttentionFusion` | 7.879.694 | 7.877.444 | 2.250 | Arquitectura propuesta: complementariedad espacial-residual-espectral y robustez ante JPEG/reescalado. |

---

## 5. Métricas Forenses, Robustez y Figuras Científicas (300 DPI)

### 5.1 Definición Matemática de las Métricas (`src/metrics.py`)
Sea $y_i \in \{0, 1\}$ la etiqueta real ($0=\text{Real}, 1=\text{IA}$) y $s_i = P(\text{IA}\mid \mathbf{x}_i) \in [0, 1]$:
- **AUC-ROC:** probabilidad de que una imagen generada por IA elegida al azar reciba mayor puntuación forense que una fotografía real, independiente del umbral:
  $$\operatorname{AUC-ROC} = \int_0^1 \operatorname{TPR}(\operatorname{FPR})\,d(\operatorname{FPR}).$$
- **Balanced Accuracy y F1-Score** (en umbral $\tau = 0.5$):
  $$\operatorname{BalAcc} = \frac{1}{2}\left(\frac{\text{TP}}{\text{TP}+\text{FN}} + \frac{\text{TN}}{\text{TN}+\text{FP}}\right), \qquad \operatorname{F1} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}.$$
- **Equal Error Rate (EER):** punto operativo forense $\tau^*$ donde la tasa de falsos positivos iguala a la tasa de falsos negativos ($\operatorname{FPR}(\tau^*) = \operatorname{FNR}(\tau^*) = 1 - \operatorname{TPR}(\tau^*)$). Menor EER indica mayor capacidad discriminativa simétrica.

### 5.2 Catálogo de Figuras Científicas Generadas a 300 DPI
Cada experimento guarda en `outputs/<exp_name>/`:
1. `training_curves.png` (300 DPI): evolución por época de pérdida BCE, AUC-ROC, Balanced Accuracy y EER.
2. `evaluation/roc_curves.png` (300 DPI): curvas ROC superpuestas en limpio, compresión **JPEG ($Q=90, 75, 50$)**, reescalado ($0.75\times, 0.50\times$), desenfoque ($\sigma=1.0, 2.0$) y *zero-shot* Práctica 2.
3. `evaluation/confusion_matrix_clean.png` y `confusion_matrix_ood_p2.png` (300 DPI): matrices de confusión en dominio y *cross-generator*.
4. `evaluation/robustness_comparison.png` y `modality_gates_shift.png` (300 DPI): degradación controlada y reajuste adaptativo de las compuertas $[g_{\text{RGB}}, g_{\text{SRM}}, g_{\text{FFT}}]$.
5. `evaluation/results_table.tex`: tabla lista para pegar con `\input{...}` en el documento $\text{\LaTeX}$ de Overleaf UPM.
6. `explainability/srm_30_filter_bank.png` (300 DPI): atlas completo $5\times 6$ de los 30 filtros paso alto SRM.
7. `explainability/average_2d_fft_spectra.png` y `azimuthal_frequency_profile.png` (300 DPI): espectros medios 2D, mapa diferencial $(\text{IA} - \text{Real})$ y perfil radial 1D con bandas $\pm 1\sigma$.
8. `explainability/cross_generator_p2_spectra.png` (300 DPI): comparativa espectral a resolución nativa $64\times 64$ entre `real_celeba`, `fake_pix2pix` y `fake_diffusion`.
9. `explainability/forensic_gradcam_gallery.png` (300 DPI): galería diagnóstica en 4 columnas (`RGB | FFT 2D | Energía 30-SRM | Grad-CAM + Gates`).

---

## 6. Guía de Ejecución Completa para el Estudio de Ablación Final

Con el entorno `forense-ia` activado (`conda activate forense-ia`), los 4 modelos de ablación completos sobre las **11.000 imágenes** de `data/genimage_sd14_stratified/` se entrenan, evalúan y explican con los siguientes comandos reproducibles (`num_workers=2`):

```bash
# 1. Modelo propuesto: Fusión Forense Multimodal (RGB + 30-SRM + FFT 2D/1D)
python -m src.train --config configs/config.yaml --architecture forensic_fusion --exp-name m4_forensic_fusion --num-workers 2
python -m src.evaluate --checkpoint outputs/m4_forensic_fusion/best_model.pt --num-workers 2
python -m src.explainability --checkpoint outputs/m4_forensic_fusion/best_model.pt --num-workers 2

# 2. Ablación M1: Solo Rama Espacial RGB (desde cero, stem stride=1 + SE-ResNet)
python -m src.train --config configs/config.yaml --architecture rgb_only --exp-name m1_rgb_only --num-workers 2
python -m src.evaluate --checkpoint outputs/m1_rgb_only/best_model.pt --num-workers 2

# 3. Ablación M2: Solo Residuos de Alta Frecuencia (30 filtros SRM + SE-ResNet)
python -m src.train --config configs/config.yaml --architecture srm_only --exp-name m2_srm_only --num-workers 2
python -m src.evaluate --checkpoint outputs/m2_srm_only/best_model.pt --num-workers 2

# 4. Ablación M3: Solo Rama Espectral (FFT 2D fftshift + Perfil Azimutal 1D)
python -m src.train --config configs/config.yaml --architecture fft_only --exp-name m3_fft_only --num-workers 2
python -m src.evaluate --checkpoint outputs/m3_fft_only/best_model.pt --num-workers 2
```

---

## 7. Bibliografía Clave para el Artículo en $\text{\LaTeX}$ (UPM)

1. **Corvi, R., Cozzolino, D., Zingarini, G., Poggi, G., Nagano, K., & Verdoliva, L. (2023).** *On the detection of synthetic images generated by diffusion models.* IEEE ICASSP 2023, pp. 1–5. *(Referencia `[8]` de `enunciado.pdf`)*.
2. **Fridrich, J., & Kodovský, J. (2012).** *Rich models for steganalysis of digital images.* IEEE Transactions on Information Forensics and Security (TIFS), 7(3), 868–882.
3. **Durall, R., Keuper, M., & Keuper, J. (2020).** *Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions.* IEEE/CVF CVPR 2020, pp. 7890–7899.
4. **Wang, S.-Y., Wang, O., Zhang, R., Owens, A., & Efros, A. A. (2020).** *CNN-generated images are surprisingly easy to spot... for now.* IEEE/CVF CVPR 2020, pp. 8695–8704.
5. **Gragnaniello, D., Cozzolino, D., Marra, F., Poggi, G., & Verdoliva, L. (2021).** *Are GAN generated images easy to detect? A critical analysis of the state-of-the-art.* IEEE ICME 2021, pp. 1–6.
6. **Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., & Wang, Y. (2023).** *GenImage: A million-scale benchmark for detecting AI-generated image.* NeurIPS 2023 Datasets and Benchmarks.
7. **Hu, J., Shen, L., & Sun, G. (2018).** *Squeeze-and-excitation networks.* IEEE/CVF CVPR 2018, pp. 7132–7141.
8. **Grommelt, P., Weiss, L., Pfreundt, F.-J., & Keuper, J. (2024).** *Fake or JPEG? Revealing common biases in generated image detection datasets.* ECCV Workshops 2024.
