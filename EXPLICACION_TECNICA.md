# Documentación Técnica y Fundamentación Matemática — Detección Forense de Imágenes Generadas por IA

**Asignatura:** Métodos Generativos (ETSISI — Universidad Politécnica de Madrid)  
**Tema de Referencia (`enunciado.pdf`):** *Detección forense de uso de IA* — Corvi et al., ICASSP 2023 `[8]`  
**Entorno Reproducible:** Conda `forense-ia` (Python 3.11, PyTorch 2.15 + CUDA, `seed=42`, parches nativos 1:1 $64\times 64$, 100 % entrenado desde cero sin *backbones* preentrenados)

---

## 1. Alineación con `enunciado.pdf` y Estructura Recomendada del Informe en $\text{\LaTeX}$

De acuerdo con las directrices normativas y académicas de `enunciado.pdf`, el entregable escrito (~3–5 páginas en formato $\text{\LaTeX}$ UPM) y la defensa oral de 10 minutos (15–16 de diciembre) exigen **dos secciones claramente diferenciadas** conectadas con los modelos generativos estudiados durante la asignatura (**AE / VAE, GAN y Modelos de Difusión**):

| Sección exigida en `enunciado.pdf` | Contenido científico y conexión con la asignatura | Módulos y artefactos de respaldo en este repositorio |
| :--- | :--- | :--- |
| **1. Estudio del Estado del Arte (SoA)** | Evolución desde detectores espaciales sobre GANs (*CNNSpot*, Wang et al., 2020) y filtros esteganográficos de residuos (*SRM*, Fridrich & Kodovský, 2012) hacia el análisis espectral 2D/azimutal (Durall et al., 2020; Dzanic et al., 2020) y la detección de **Modelos de Difusión** (**Corvi et al., ICASSP 2023 `[8]`**; *GenImage*, Zhu et al., 2023; sesgo de compresión JPEG de Grommelt et al., 2024). | `src/data/forensics.py`, `src/explainability.py`, `outputs/figuras_paper/fig1_espectro_fft2d_promedio.png`, `outputs/figuras_paper/fig2_caida_radial_azimutal_1d.png` |
| **2. Metodología, Experimentos y Conclusiones** | Por qué cada familia generativa deja huellas físicas distintas (convolución transpuesta / *upsampling* en **cGAN Pix2Pix** y decodificador **VAE** de **Stable Diffusion v1.4**; proceso iterativo de eliminación de ruido con *v-prediction* en **DDIM**), armonización a parches nativos $64\times 64$ sin interpolación, detector **100 % desde cero** (`ForensicFusionNet`), **ablación de 4 ramas**, test de **robustez JPEG/reescalado** y **generalización *zero-shot* sobre la Práctica 2**. | `src/models/forensic_layers.py`, `src/models/architectures.py`, `src/train.py`, `src/evaluate.py`, `outputs/resultados_consolidados.json`, `outputs/tabla_latex_resultados.tex` |

### Justificación del Entrenamiento 100 % Desde Cero (`pretrained: false`, `seed: 42`)
1. **Coherencia metodológica con la Práctica 2:** Tanto la cGAN SPADE-Pix2Pix (`practica2_ref/pix2pix_v4.ipynb`) como el modelo de difusión condicional DDIM (`practica2_ref/modelo-difusion-completo_2.ipynb`) se entrenaron desde pesos aleatorios sin *transfer learning*.
2. **Aislamiento de huellas físicas frente a atajos semánticos:** Los *backbones* preentrenados en ImageNet (ResNet/ConvNeXt estándar) aplican en su primera capa una convolución `7x7` con `stride=2` seguida de `MaxPool 3x3` (`stride=2`), destruyendo el **75 % de las frecuencias espaciales** antes del primer bloque residual y sesgando el clasificador hacia texturas semánticas de objetos de ImageNet. Al entrenar **100 % desde cero** con un *stem* sin submuestreo (`stride=1`) y filtros fijos de paso alto SRM sobre parches nativos $64\times 64$, garantizamos que la frontera de decisión dependa exclusivamente de artefactos forenses de generación.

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

la minimización del error cuadrático medio $\mathbb{E}[\|\mathbf{v} - \hat{\mathbf{v}}_\theta\|_2^2]$ actúa como un estimador MMSE condicional que, en teoría, podría atenuar o sobresuavizar la varianza estocástica de alta frecuencia no correlacionada (o bien introducir una envolvente espectral propia del decodificador VAE en difusión latente). Para comprobarlo medimos la brecha $\Delta S(r) = \bar{S}_{\text{IA}}(r) - \bar{S}_{\text{real}}(r)$ en la banda radial $r \in [0.6, 1.0]\,f_{\text{Nyquist}}$. En nuestra DDIM es casi nula ($-0,0015$), es decir, **no observamos ese suavizado**; en Pix2Pix es $-0,0352$ y en Stable Diffusion v1.4, $-0,0556$.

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

  Todos verifican estrictamente la condición de paso alto $\sum_{i=-2}^{2}\sum_{j=-2}^{2} K^{(m)}_{i,j} = 0\;\;(\forall m \in \{1,\dots,30\})$, anulando las regiones de luminancia constante, atenuando el contenido suave y aislando el residuo de ruido $R^{(m)}(x, y)$:

  $$R^{(m)}(x, y) = \operatorname{TLU}_\tau\!\left(\sum_{c \in \{R,G,B\}} w_c \,(255 \cdot I_c * K^{(m)})(x, y)\right), \qquad \operatorname{TLU}_\tau(z) = \frac{\operatorname{clamp}(z, -\tau, +\tau)}{\tau},$$

  con pesos de luminancia ITU-R BT.601 $\mathbf{w} = [0.299, 0.587, 0.114]$ y umbral de truncamiento $\tau = 3.0$ (`requires_grad = False`, $30 \times 3 \times 5 \times 5 = 2\,250$ parámetros congelados). La truncación $\operatorname{TLU}_\tau$ impide que los bordes semánticos de alto contraste dominen numéricamente sobre las trazas débiles del generador.

### 3.2 Bloques Residuales con *Squeeze-and-Excitation* (SE) y *Stem* `stride=1`
- **Archivo:** `src/models/forensic_layers.py` (`SqueezeExcitation2d`, `SEResidualBlock`, `ForensicSEResNet`)
- **Formulación:**
  - **Stem preservador de altas frecuencias:** Convolución $3\times 3$ con `stride=1` sin `MaxPool` inicial (Gragnaniello et al., 2021; Corvi et al., 2023 `[8]`), manteniendo el tensor latente inicial a resolución nativa $64\times 64$ (lo que preserva una rejilla espacial final $8\times 8$ en `stage4` para Grad-CAM nítidos, en lugar del colapso $2\times 2$ de una ResNet convencional).
  - **Atención de canal *Squeeze-and-Excitation* (Hu et al., 2018):** Dado un mapa de activaciones $\mathbf{U} \in \mathbb{R}^{C \times H' \times W'}$:

    $$z_c = \frac{1}{H'W'}\sum_{x=1}^{H'}\sum_{y=1}^{W'} U_c(x, y), \qquad \mathbf{s} = \sigma\!\big(\mathbf{W}_2\,\operatorname{SiLU}(\mathbf{W}_1 \mathbf{z})\big) \in (0,1)^C, \qquad \tilde{U}_c(x,y) = s_c \cdot U_c(x,y).$$

    Esto permite que la red pondere dinámicamente qué subconjunto de los 30 residuos SRM es informativo para cada imagen (p. ej., filtros `SQUARE 5x5` ante suavizado por difusión frente a filtros direccionales de 2.º orden ante grillas cGAN).
  - **Pooling global de doble momento ($\mu \oplus \sigma$):** Antes de la proyección densa concatenamos la media espacial y la desviación típica espacial por canal:

    $$\mathbf{p}(\mathbf{F}) = \big[\,\boldsymbol{\mu}(\mathbf{F}) \;;\; \boldsymbol{\sigma}(\mathbf{F})\,\big] \in \mathbb{R}^{2C_4}, \qquad \sigma_c(\mathbf{F}) = \sqrt{\operatorname{Var}_{x,y}(F_c) + \epsilon}.$$

### 3.3 Rama Espectral Híbrida: FFT 2D (`fftshift`) + Descriptor Azimutal 1D Diferenciable
- **Archivos:** `src/data/forensics.py` (`compute_fft_log_spectrum`, `compute_azimuthal_average`) y `src/models/forensic_layers.py` (`AzimuthalRadialDescriptor`, `FrequencySpectrumCNN`)
- **Formulación:**
  1. **Espectro 2D enventanado y centrado (`fftshift`):** Para suprimir fugas espectrales (*spectral leakage*) debidas a discontinuidades en los bordes del recorte $64\times 64$, restamos la componente continua (DC) por canal y multiplicamos por una ventana de Hann 2D separable $W_{\text{Hann}}(x, y) = w_H(x)\,w_W(y)$ antes de aplicar la DFT ortonormal 2D:

     $$F_c(u, v) = \operatorname{fftshift}\!\left(\frac{1}{\sqrt{HW}}\sum_{x=0}^{H-1}\sum_{y=0}^{W-1} \big(I_c(x,y) - \bar{I}_c\big)\,W_{\text{Hann}}(x,y)\,e^{-j2\pi\left(\frac{ux}{H} + \frac{vy}{W}\right)}\right),$$

     $$S_c(u, v) = \frac{\log\big(|F_c(u,v)| + \epsilon\big) - \mu_{S_c}}{\sigma_{S_c} + \epsilon}, \qquad \epsilon = 10^{-6}.$$

  2. **CoordConv Radial 2D con `stage1` `stride=1`:** Concatenamos un cuarto canal explícito $r(u,v) = \frac{1}{\sqrt{2}}\sqrt{\tilde{u}^2 + \tilde{v}^2} \in [0, 1]$ a $S(u,v)$ y procesamos la primera etapa con `stride=1` para no perder picos armónicos de anchura de un único *bin* frecuencial en espectros $64\times 64$.
  3. **Descriptor de Caída Radial Azimutal 1D Vectorizado en GPU (`AzimuthalRadialDescriptor`):** Particionamos el plano $(u,v)$ de $64\times 64$ en $R = 32$ anillos concéntricos exactos ($H/2 = 32$, cero *bins* vacíos) $\Omega_r = \{(u,v) : \lfloor \tilde{r}(u,v)(R-1)\rfloor = r\}$ mediante $\mathbf{M} \in \mathbb{R}^{4096\times 32}$ y extraemos en paralelo el **decaimiento isotrópico medio** $\mu_c(r)$ y la **anisotropía azimutal** $\sigma_c(r)$:

     $$\mu_c(r) = \frac{1}{|\Omega_r|}\sum_{(u,v)\in\Omega_r} S_c(u,v), \qquad \sigma_c(r) = \sqrt{\frac{1}{|\Omega_r|}\sum_{(u,v)\in\Omega_r}\big(S_c(u,v)-\mu_c(r)\big)^2 + \epsilon}.$$

### 3.4 Fusión Multimodal con Compuertas de Atención (`GatedAttentionFusion`) y Función de Pérdida
- **Archivos:** `src/models/forensic_layers.py` (`GatedAttentionFusion`), `src/models/architectures.py` (`ForensicFusionNet`, `FocalBCEWithLogitsLoss`)
- **Formulación:** Dados los $K=3$ *embeddings* $\{\mathbf{h}_{\text{RGB}}, \mathbf{h}_{\text{SRM}}, \mathbf{h}_{\text{FFT}}\} \subset \mathbb{R}^{256}$:

  $$\mathbf{g} = \operatorname{Softmax}\!\Big(\mathbf{W}_{g,2}\,\operatorname{GELU}\big(\mathbf{W}_{g,1}[\mathbf{h}_{\text{RGB}};\mathbf{h}_{\text{SRM}};\mathbf{h}_{\text{FFT}}]\big)\Big) \in \Delta^{2},$$

  $$\mathbf{h}_{\text{fused}} = \operatorname{Proj}\!\left(\left[\sum_{k=1}^{K} g_k \mathbf{h}_k \;;\; \mathbf{h}_{\text{RGB}} \;;\; \mathbf{h}_{\text{SRM}} \;;\; \mathbf{h}_{\text{FFT}}\right]\right) \in \mathbb{R}^{256}, \qquad \hat{y} = \sigma(\operatorname{MLP}(\mathbf{h}_{\text{fused}})).$$

  Optimizamos con entropía cruzada binaria suavizada (*label smoothing* $\varepsilon_{\text{ls}} = 0.05$), `AdamW` ($\eta_0 = 3\cdot 10^{-4}$, $\lambda = 10^{-2}$), calentamiento lineal de 2 épocas y `CosineAnnealingLR` durante 30 épocas.

---

## 4. Armonización a Escala Nativa $64\times 64$, Datasets y Ablación

### 4.1 Por Qué el Parche Nativo 1:1 ($64\times 64$) Evita Artefactos de Remuestreo
Nuestros generadores propios de la Práctica 2 sintetizan rostros directamente a $64\times 64$ píxeles, mientras que *GenImage (SD v1.4)* contiene imágenes entre $256\times 256$ y $512\times 512$. Si reescalásemos las imágenes de la Práctica 2 hacia arriba ($64 \to 256$) o las de *GenImage* hacia abajo ($512 \to 64$) mediante interpolación bilineal/bicúbica:
- El **sobremuestreo ($64 \to 256$)** convoluciona la señal discreta con un núcleo polinómico por tramos cuya transformada de Fourier introduce lóbulos laterales $\operatorname{sinc}^k$ y anula artificialmente la energía por encima de $0.25\,f_{\text{Nyquist}}$, creando una firma espectral falsa que delata la resolución de origen en vez del generador.
- El **submuestreo ($512 \to 64$)** aplica un filtro paso bajo antialiasing que destruye los residuos de ruido PRNU y las trazas de alta frecuencia del decodificador VAE de SD v1.4.

Con `ForensicCropOrResize(size=64)` (`src/data/forensics.py`):
- **Entrenamiento (`genimage_sd14_stratified/train`, $N=8\,000$):** `RandomCrop(64, 64)` en retícula de píxeles **1:1 nativa** (con `reflect_pad_if_needed` únicamente para las 8 miniaturas de ImageNet con alguna dimensión $<64$ px, evitando toda interpolación), seguido de `RandomJPEGCompression` ($Q \in [50, 95], p=0.4$) y `RandomGaussianBlur` ($\sigma \in [0.1, 1.2], p=0.15$).
- **Validación y Test In-Domain ($N=1\,500$ cada uno):** `CenterCrop(64, 64)` determinista (comparación estricta 1:1 con un rostro $64\times 64$ de Práctica 2) **más evaluación multi-parche de 4 cuadrantes** (`ForensicMultiPatchDataset`, promediando 4 cuadrantes nativos disjuntos $64\times 64$ del bloque central $128\times 128$ sin interpolar un solo píxel).
- **Conjunto *Cross-Generator* Práctica 2 (`data/cross_generator_p2/`, $N=108$ a $64\times 64$ nativo):** Dado que los entrenamientos de la Práctica 2 se ejecutaron en Kaggle (`/kaggle/working/`) y no existen ficheros `.keras`/`.h5` locales, `extract_practica2.py --native-64` extrae todos los mosaicos finales únicos de `modelo-difusion-completo_2.ipynb` y `pix2pix_v4.ipynb` muestreando los centros exactos de celda $\lfloor (i + 0.5) H / 64 \rfloor$ (error medio de paleta $< 0.4\,\%$ sin filtro de caja): **28** `real_celeba`, **18** `fake_pix2pix` y **62** `fake_diffusion`.

### 4.2 Arquitecturas del Estudio de Ablación (`configs/config.yaml`)

| ID | `model.architecture` | Dominios de entrada ($64\times 64$) | Parámetros Totales | Entrenables | Congelados (SRM) | Tiempo Entrenamiento (30 ép., RTX 5060 Ti) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **M1** | `rgb_only` | RGB normalizado (*stem* `stride=1` + SE-ResNet) | 2.972.257 | 2.972.257 | 0 | 17,25 min |
| **M2** | `srm_only` | 30 filtros SRM $5\times 5$ + TLU + SE-ResNet | 2.982.283 | 2.980.033 | 2.250 | 17,08 min |
| **M3** | `fft_only` | FFT 2D (`fftshift`) + CoordConv + Perfil Azimutal 1D ($R=32$) | 1.531.169 | 1.531.169 | 0 | 16,84 min |
| **M4** | `forensic_fusion` | **RGB + 30-SRM + FFT (2D+1D)** con `GatedAttentionFusion` | 7.879.694 | 7.877.444 | 2.250 | 17,13 min |

---

## 5. Interpretación de Resultados Experimentales y Guía para el Paper en LaTeX

Todos los valores numéricos siguientes proceden directamente de `outputs/resultados_consolidados.json` y están formateados en `booktabs` dentro de `outputs/tabla_latex_resultados.tex`.

### 5.1 Resultados del Estudio de Ablación *In-Domain* (Test GenImage SD v1.4, $N=1\,500$)

| Modelo | AUC-ROC (1-Parche) $\uparrow$ | Bal. Acc. $\uparrow$ | F1-Score $\uparrow$ | EER $\downarrow$ | Matriz Confusión (`TN / FP / FN / TP`) | AUC-ROC (4-Quad) $\uparrow$ | EER (4-Quad) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: `rgb_only`** | 0,9603 | 0,8900 | 0,8893 | 0,1107 | `672 / 78 / 87 / 663` | 0,9772 | 0,0700 |
| **M2: `srm_only`** | 0,9977 | **0,9880** | **0,9880** | 0,0100 | `739 / 11 / 7 / 743` | 0,9983 | 0,0053 |
| **M3: `fft_only`** | 0,9867 | 0,9433 | 0,9430 | 0,0547 | `712 / 38 / 47 / 703` | 0,9988 | 0,0153 |
| **M4: `forensic_fusion`** | **0,9997** | 0,9833 *(0,9913 @ EER)* | 0,9836 | **0,0087** | `727 / 23 / 2 / 748` | **0,9997** | **0,0040** |

**Hallazgos clave para el artículo:**
1. **Superioridad de los dominios físicos frente al RGB puro:** Sobre un único parche minúsculo de $64\times 64$ píxeles, sustituir los píxeles RGB (`M1`, `EER = 11,07 %`) por los 30 residuos paso alto SRM (`M2`, `EER = 1,00 %`) reduce la tasa de error equitativo más de **11 veces** con idéntica capacidad paramétrica (~2,98 M). Asimismo, la rama puramente espectral `M3` alcanza `AUC = 0,9867` con apenas **1,53 M** de parámetros (la mitad que `M1`), subiendo a **`AUC = 0,9988`** al agregar 4 cuadrantes nativos.
2. **Sinergia multimodal y descubrimiento autónomo de compuertas:** `M4 (forensic_fusion)` logra **`AUC-ROC = 0,9997`** y **`EER = 0,87 %`** en parche único (**`EER = 0,40 %` y `BalAcc = 99,33 %` en 4 cuadrantes**, cometiendo solo 10 errores sobre 1.500 imágenes de test). Sin imponer ninguna supervisión sobre el mecanismo de atención, las compuertas aprendidas en test limpio convergen a **`g_SRM = 0,48`, `g_FFT = 0,44` y `g_RGB = 0,08`**: la red descubre por sí sola que el **92,3 %** de la evidencia discriminativa reside en los residuos de alta frecuencia y en el espectro de Fourier.

### 5.2 Análisis de Robustez Forense y Adaptación Dinámica de Compuertas

| Condición sobre Test ($N=1\,500$) | `M1: rgb_only` AUC / EER | `M2: srm_only` AUC / EER | `M3: fft_only` AUC / EER | `M4: forensic_fusion` AUC / EER | Compuertas Medias de `M4` (`RGB / SRM / FFT`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Limpio ($64\times 64$)** | 0,9603 / 0,1107 | 0,9977 / 0,0100 | 0,9867 / 0,0547 | **0,9997 / 0,0087** | `0,08 / 0,48 / 0,44` |
| **JPEG $Q = 90$** | 0,9415 / 0,1373 | 0,9493 / **0,1207** | 0,8634 / 0,2147 | **0,9529** / 0,1227 | `0,35 / 0,26 / 0,39` |
| **JPEG $Q = 75$** | **0,9255 / 0,1527** | 0,9081 / 0,1680 | 0,8190 / 0,2553 | 0,9227 / 0,1600 | `0,45 / 0,21 / 0,33` |
| **JPEG $Q = 50$** | **0,9117 / 0,1747** | 0,8512 / 0,2400 | 0,7706 / 0,3000 | 0,8885 / 0,2013 | `0,54 / 0,18 / 0,27` |
| **Reescalado $0,5\times \to 1,0\times$** | **0,7981 / 0,2740** | 0,6091 / 0,4173 | 0,5385 / 0,4733 | 0,7745 / 0,2813 | `0,57 / 0,16 / 0,27` |
| **Desenfoque $\sigma = 1,0$** | 0,8012 / 0,2813 | 0,8349 / 0,2387 | 0,7600 / 0,3147 | **0,8727 / 0,2093** | `0,44 / 0,19 / 0,36` |

**Interpretación física (confirmación empírica de Corvi et al., ICASSP 2023 `[8]`):**
- La cuantización DCT $8\times 8$ de JPEG ($Q \le 75$) y, muy especialmente, el reescalado $0,5\times \to 1,0\times$ ($64\to 32\to 64$, que actúa como un filtro paso bajo eliminando toda energía en $[0.5, 1.0]\,f_{\text{Nyquist}}$) provocan el colapso esperado de la rama espectral pura (`M3` cae a `AUC = 0,5385` en reescalado $0,5\times$) y degradan severamente los residuos SRM (`M2` cae a `0,6091`).
- Aquí se manifiesta el valor crucial de **`GatedAttentionFusion` en `M4`** (`fig6_adaptacion_compuertas_gates.png`): al detectar la desaparición de altas frecuencias bajo JPEG $Q=50$ o reescalado $0,5\times$, la red **incrementa automáticamente el peso de la rama espacial RGB desde `0,08` hasta `0,54–0,57`** y reduce `SRM` de `0,48` a `0,16`, rescatando el rendimiento hasta `AUC = 0,8885` en JPEG $Q=50$ y `AUC = 0,7745` en reescalado (+23,6 puntos sobre `FFT-Only` y +16,5 puntos sobre `SRM-Only`), además de lograr el **mejor resultado global bajo desenfoque gaussiano (`AUC = 0,8727`)**.

### 5.3 Generalización *Zero-Shot Cross-Generator* sobre Nuestra Práctica 2 ($64\times 64$ Nativo)

| Subconjunto Práctica 2 (CelebAMask-HQ $64\times 64$) | `M1: rgb_only` AUC / EER | `M2: srm_only` AUC / EER | `M3: fft_only` AUC / EER | `M4: forensic_fusion` AUC / EER |
| :--- | :---: | :---: | :---: | :---: |
| **`real_celeba` vs. `fake_pix2pix` (cGAN, $N=46$)** | 0,3849 / 0,6270 | **0,8056 / 0,3452** | 0,5298 / 0,4821 | 0,7738 / 0,4008 (`F1 = 0,5714`) |
| **`real_celeba` vs. `fake_diffusion` (DDIM, $N=90$)** | 0,3762 / 0,6100 | **0,7016 / 0,3721** | 0,4574 / 0,5501 | 0,5662 / 0,4579 |
| **Práctica 2 Global ($N=108$)** | 0,3781 / 0,6098 | **0,7248 / 0,3661** | 0,4737 / 0,5429 | 0,6129 / 0,3902 |

**Interpretación forense del comportamiento entre nuestra cGAN y nuestra Difusión DDIM:**
1. **Colapso del baseline RGB ante cambio de dominio semántico (`ImageNet -> CelebA`):** `M1 (rgb_only)` obtiene `AUC = 0,38` (`< 0,50`), demostrando que un clasificador espacial sin prefiltrado paso alto memoriza correlaciones de color/escena de objetos de ImageNet que se invierten al evaluar retratos humanos centrados.
2. **Transferencia *zero-shot* de los residuos SRM (`AUC = 0,8056` en Pix2Pix y `0,7016` en DDIM):** Al anular el contenido semántico facial mediante los 30 filtros de suma nula ($\sum K^{(m)} = 0$), `M2 (srm_only)` transfiere directamente de objetos naturales a rostros humanos sin reentrenar, seguido de `M4 (forensic_fusion)` (`AUC = 0,7738` en Pix2Pix).
3. **¿Por qué nuestra cGAN Pix2Pix (`AUC = 0,8056`) es más detectable *zero-shot* que nuestra Difusión DDIM (`AUC = 0,7016`)?** La razón es arquitectónica y aparece reflejada cuantitativamente en `fig2_caida_radial_azimutal_1d.png` (`spectral_and_gradcam_summary.json`):
   - **Stable Diffusion v1.4** (generador de entrenamiento) es un modelo de **difusión latente** cuya imagen final atraviesa un **decodificador convolucional VAE con capas de *upsampling***, compartiendo artefactos periódicos de rejilla con el decodificador U-Net/SPADE de nuestra **cGAN Pix2Pix** ($\Delta S_{\text{HF}} = -0,0352$ respecto a CelebA, con oscilaciones armónicas marcadas).
   - En cambio, nuestra **Difusión DDIM con *v-prediction*** de la Práctica 2 opera **directamente en el espacio de píxeles $64\times 64$ sin decodificador VAE** (logrando en la Práctica 2 un FID mucho menor de `14,79` frente a `26,38` de Pix2Pix) y reproduce fielmente la caída espectral radial de CelebA ($\Delta S_{\text{HF}} = -0,0015 \approx 0$). Por ello, `fft_only` queda cerca del azar (`AUC = 0,4574`) sobre DDIM y solo los micro-residuos espaciales de 2.º/3.er orden de `SRM` (`AUC = 0,7016`) logran separarla de las fotos reales.
   - Además, se observa el fenómeno clásico de **descalibración de umbral OOD** descrito por Corvi et al. `[8]`: sobre DDIM, `srm_only` mantiene buena ordenación (`AUC = 0,7016`), pero el umbral óptimo desciende de $\tau=0,50$ a $\tau^*_{\text{EER}} = 0,1987$ (donde `BalAcc` sube de `0,4965` a `0,6279` y `F1` de `0,1176` a **`0,6909`**).

### 5.4 Guía Directa para Maquetar el Paper en $\text{\LaTeX}$ (3–5 Páginas UPM) y la Defensa Oral

1. **Tablas listas para Overleaf:** Copiar directamente el contenido de `outputs/tabla_latex_resultados.tex` (Tablas `\ref{tab:ablation_indomain}`, `\ref{tab:robustness}` y `\ref{tab:cross_generator_p2}`) añadiendo `\usepackage{booktabs}` en el preámbulo.
2. **Mapa de Figuras (300 DPI en `outputs/figuras_paper/`):**
   - **Sección 1 / Motivación Física:** Incluir `fig1_espectro_fft2d_promedio.png` (espectros FFT 2D medios y diferencia espectral SD v1.4 vs. Real + Práctica 2) y `fig2_caida_radial_azimutal_1d.png` (comparativa cuádruple de caída radial 1D y huella diferencial $\Delta S(r)$).
   - **Sección 2.1 / Metodología SRM:** Incluir `fig3_mapas_residuos_srm.png` (comparativa visual de residuos SRM sobre Real, SD v1.4, DDIM y Pix2Pix) o `fig3b_atlas_30_filtros_srm.png`.
   - **Sección 2.3 / Resultados de Ablación y Robustez:** Incluir `fig5_comparativa_ablacion_robustez.png` junto con `fig6_adaptacion_compuertas_gates.png` (demostración visual del reequilibrio dinámico `RGB / SRM / FFT`).
   - **Sección 2.4 / Análisis Cualitativo de Aciertos y Fallos:** Incluir `fig4_gradcam_espacial_espectral_aciertos_fallos.png` (atribución simultánea Grad-CAM espacial y espectral sobre `TN`, `TP`, `FP` y `FN`).

---

## 6. Comandos de Reproducción Íntegra

```bash
conda activate forense-ia

# Fase 1: Extracción nativa 64x64 del conjunto Cross-Generator de la Práctica 2
python -m src.data.extract_practica2 --native-64

# Fase 2: Entrenamiento desde cero (seed=42, parches nativos 64x64) de las 4 variantes de ablación
python -m src.train --config configs/config.yaml --architecture rgb_only --exp-name rgb_only --num-workers 2
python -m src.train --config configs/config.yaml --architecture srm_only --exp-name srm_only --num-workers 2
python -m src.train --config configs/config.yaml --architecture fft_only --exp-name fft_only --num-workers 2
python -m src.train --config configs/config.yaml --architecture forensic_fusion --exp-name forensic_fusion --num-workers 2

# Fase 3: Evaluación consolidada (In-Domain, 4-Quadrant, Robustez JPEG/Resize y Zero-Shot Práctica 2)
python -m src.evaluate --consolidate --num-workers 2

# Fase 4: Generación de todas las figuras científicas a 300 DPI en outputs/figuras_paper/
python -m src.explainability --checkpoint outputs/forensic_fusion/best_model.pt --num-workers 2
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
