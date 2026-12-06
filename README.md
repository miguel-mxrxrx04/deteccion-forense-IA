# Detección forense de imágenes generadas por IA

Práctica final de **Métodos Generativos** 

Tema: *Detección forense de uso de IA* (referencia: Corvi et al., ICASSP 2023).

## ¿Qué hace este proyecto?

Entrenamos desde cero un detector que recibe una imagen y estima la probabilidad de que haya sido **generada por un modelo generativo** (GAN o difusión) en lugar de ser una fotografía real.

El estudio se plantea en torno a tres preguntas:

1. **¿Qué información es más útil para detectar imágenes generadas?** Comparamos tres fuentes de información (la imagen RGB, su residuo de ruido y su espectro de frecuencias) y una fusión de las tres.
2. **¿Es robusto el detector?** Lo evaluamos con imágenes degradadas con compresión JPEG, reescalado y desenfoque.
3. **¿Generaliza a generadores que no ha visto?** Lo evaluamos con imágenes generadas por **nuestros propios modelos de la Práctica 2** (una cGAN Pix2Pix y un modelo de difusión DDIM).

## Idea principal

Cada familia de modelos generativos deja huellas propias en la imagen:

- **GANs (y decodificadores de VAE):** las capas de *upsampling* producen patrones periódicos (*checkerboard artifacts*) que aparecen como picos en el espectro de Fourier.
- **Modelos de difusión:** el proceso de eliminación de ruido tiende a suavizar las altas frecuencias, por lo que el espectro de la imagen generada se aleja del de una fotografía real en la banda alta.

Para capturar estas huellas, el detector combina tres ramas:

| Rama | Entrada | Qué capta |
| :--- | :--- | :--- |
| **RGB** | Imagen original | Información espacial general |
| **SRM** | 30 filtros paso alto fijos (*Spatial Rich Models*) | Residuo de ruido, sin el contenido semántico de la imagen |
| **FFT** | Espectro de magnitud 2D y perfil radial 1D | Patrones periódicos y caída de energía por frecuencia |

Las tres ramas se combinan con una **fusión por compuertas de atención**: para cada imagen, la red asigna un peso a cada rama (los tres pesos suman 1). Esto permite ver en qué rama confía más el modelo en cada situación.

## Estudio de ablación

| ID | Nombre en el código | Entrada |
| :--- | :--- | :--- |
| M1 | `rgb_only` | Solo RGB |
| M2 | `srm_only` | Solo residuos SRM |
| M3 | `fft_only` | Solo espectro FFT |
| M4 | `forensic_fusion` | RGB + SRM + FFT (modelo propuesto) |

Todos los modelos se entrenan **desde cero**, sin redes preentrenadas, con `seed=42`.

## Datos

### Conjunto principal: GenImage (subconjunto SD v1.4)

- Origen: benchmark **GenImage** (Zhu et al., NeurIPS 2023), descargado desde la copia pública en Hugging Face [`nebula/GenImage-arrow`](https://huggingface.co/datasets/nebula/GenImage-arrow), configuración `sd14`. Licencia CC BY-NC-SA 4.0.
- **Imágenes reales:** fotografías de ImageNet.
- **Imágenes generadas:** creadas por los autores de GenImage con **Stable Diffusion v1.4** a partir de las clases de ImageNet. Nosotros no ejecutamos Stable Diffusion: usamos las imágenes ya publicadas en el benchmark.
- Subconjunto balanceado y sin duplicados (MD5):

| Partición | Reales | IA | Total |
| :--- | ---: | ---: | ---: |
| Train | 4.000 | 4.000 | 8.000 |
| Validation | 750 | 750 | 1.500 |
| Test | 750 | 750 | 1.500 |

Los datos no se incluyen en el repositorio; se descargan con `src/data/download.py`.

### Conjunto de generalización: Práctica 2 (`data/cross_generator_p2/`)

| Carpeta | Etiqueta | Imágenes | Origen |
| :--- | :---: | ---: | :--- |
| `real_celeba/` | 0 (real) | 28 | Rostros reales de CelebAMask-HQ |
| `fake_pix2pix/` | 1 (IA) | 18 | cGAN Pix2Pix de la Práctica 2 |
| `fake_diffusion/` | 1 (IA) | 62 | Modelo de difusión DDIM de la Práctica 2 |

Estas imágenes se extraen con `src/data/extract_practica2.py` a partir de las figuras guardadas en los cuadernos de `practica2_ref/`.

> **Limitación:** las imágenes se recortan de figuras de Matplotlib, no son la salida directa de los modelos. Los modelos generan imágenes de 64×64, los recortes miden 149×149 y el detector los reescala después a 256×256. Estos reescalados pueden alterar las huellas de alta frecuencia. Además, el conjunto es pequeño (108 imágenes), por lo que los resultados sobre él deben interpretarse con cautela.

## Estructura del repositorio

```
deteccion-forense-IA/
├── configs/
│   └── config.yaml              # Hiperparámetros de datos, modelo, entrenamiento y evaluación
├── data/
│   └── cross_generator_p2/      # Imágenes de la Práctica 2 (evaluación de generalización)
├── practica2_ref/               # Cuadernos y póster de la Práctica 2
├── src/
│   ├── data/
│   │   ├── download.py          # Descarga del subconjunto de GenImage
│   │   ├── extract_practica2.py # Extracción de imágenes de los cuadernos de la Práctica 2
│   │   ├── dataset.py           # Dataset y aumentos de datos (JPEG, desenfoque, recorte)
│   │   └── forensics.py         # Espectro FFT y perfil radial
│   ├── models/
│   │   ├── forensic_layers.py   # Filtros SRM, bloques SE-ResNet, rama FFT, fusión
│   │   └── architectures.py     # Modelos M1–M4 y función de pérdida
│   ├── train.py                 # Entrenamiento
│   ├── evaluate.py              # Evaluación (test, robustez, Práctica 2)
│   ├── explainability.py        # Espectros medios, filtros SRM, Grad-CAM
│   ├── metrics.py               # AUC-ROC, Balanced Accuracy, F1, EER
│   └── utils.py
├── outputs/                     # Resultados de cada experimento
├── EXPLICACION_TECNICA.md       # Documentación técnica detallada
├── kaggle/                      # Notebooks para ejecutar el proyecto en Kaggle
│   ├── 01_prueba_corta.ipynb
│   ├── 02_crear_dataset.ipynb
│   └── 03_entrenar.ipynb
└── requirements.txt
```

## Resultados

Cada experimento guarda en `outputs/<exp-name>/`:

- `best_model.pt`: pesos del mejor modelo (no se sube al repositorio).
- `training_curves.png`: pérdida y métricas por época.
- `evaluation/metrics_summary.csv`: AUC-ROC, Balanced Accuracy, F1 y EER en cada condición (test limpio, JPEG, reescalado, desenfoque y Práctica 2).
- `evaluation/roc_curves.png` y matrices de confusión.
- `evaluation/results_table.tex`: tabla para el informe en LaTeX.
- `explainability/`: espectros medios, filtros SRM y mapas Grad-CAM.

**Estado actual:** solo se ha ejecutado una prueba de funcionamiento (`outputs/smoke_test_fusion/`, 1 época con pocas imágenes). Sus métricas no son representativas. Los resultados de M1–M4 están pendientes del entrenamiento completo.

## Referencias principales

- R. Corvi et al. *On the detection of synthetic images generated by diffusion models.* ICASSP 2023.
- M. Zhu et al. *GenImage: A million-scale benchmark for detecting AI-generated image.* NeurIPS 2023.
- S.-Y. Wang et al. *CNN-generated images are surprisingly easy to spot... for now.* CVPR 2020.
- R. Durall et al. *Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions.* CVPR 2020.
- J. Fridrich and J. Kodovský. *Rich models for steganalysis of digital images.* IEEE TIFS, 2012.
- J. Hu et al. *Squeeze-and-excitation networks.* CVPR 2018.

<!-- Completar con los nombres del grupo -->
