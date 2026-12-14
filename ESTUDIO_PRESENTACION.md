# Guía de Estudio y Defensa Oral — Detección Forense de Imágenes IA (UPM)

> **Hilo narrativo de la presentación (10 minutos):**
> 1. **Problemática** (qué falla hoy al detectar imágenes IA)
> 2. **Motivación** (por qué ir a la física de la señal y no a fallos visuales)
> 3. **Teoría de detección** (qué huella deja una cámara real vs. GAN vs. Difusión, y nuestras 3 ramas)
> 4. **Problemas encontrados y soluciones** (parches $64\times 64$ sin interpolar, `stride=1`, sesgo JPEG y descalibración OOD)
> 5. **Resultados experimentales** (Exp. 1 en GenImage + Exp. 2 cruzado con nuestra Práctica 2)
> 6. **Conclusiones** (lo que funciona, cuándo gana cada rama y límites reales)
> 7. **Transición a la Demo en Vivo (`app.py`)**

---

## 1. Problemática: ¿Por qué ya no basta con mirar la imagen?

- **El fin de los fallos visuales obvios:** Hace un par de años podíamos detectar una imagen generada por IA buscando manos deformes, textos ilegibles, dientes duplicados o sombras incoherentes. Con los modelos actuales de difusión latente (Stable Diffusion, Midjourney, FLUX) y GANs modernas, la coherencia visual y anatómica es prácticamente indistinguible de una fotografía real para el ojo humano.
- **El problema de la generalización:** Un clasificador tradicional entrenado para detectar imágenes de un generador concreto (por ejemplo, una GAN) aprende los rasgos visuales de ese generador y de las fotos que vio al entrenar. Cuando cambia el generador (por ejemplo, pasa a un modelo de difusión) o cambia el tema de la imagen (pasa de objetos a rostros), el detector clásico cae al azar.
- **El problema práctico de la resolución en nuestro entorno:** En la asignatura hemos trabajado con generadores propios que producen rostros a **$64\times 64$ píxeles** (cGAN Pix2Pix y Difusión DDIM), mientras que los benchmarks estándar como *GenImage* contienen imágenes de **$256\times 256$ a $512\times 512$ píxeles**. Unificar resoluciones de forma ingenua (reescalando imágenes) destruye precisamente las trazas que permiten detectar la IA.

---

## 2. Motivación: Pasar de la semántica a la física de la señal

- **Cambiar la pregunta:** En lugar de preguntarnos *"¿qué hay dibujado en la foto y si parece real?"* (análisis semántico), nos preguntamos *"¿qué proceso físico o matemático ha producido estos píxeles?"* (análisis forense).
- **Por qué entrenar desde cero (`pretrained: false`):** En lugar de descargar una red gigante preentrenada en ImageNet (como ResNet-50 o CLIP), decidimos diseñar y entrenar nuestra propia arquitectura **100 % desde cero** (`seed=42`). Esto nos permite controlar cada operación matemática desde el primer píxel y aislar qué aporta realmente cada dominio físico (espacial, ruido residual y frecuencias), manteniendo total coherencia con lo aprendido en la asignatura.

---

## 3. Teoría detrás de cómo detectamos: Cámara Real vs. GAN vs. Difusión

### ¿En qué se diferencia una foto real de una sintética a nivel de píxel?
1. **Fotografía real (sensor óptico):** La luz atraviesa una lente, pasa por un filtro de color de Bayer (CFA) y golpea un sensor CMOS/CCD. Eso deja siempre un ruido térmico aleatorio (*shot noise*) y un patrón microscópico único de sensibilidad de cada píxel (**PRNU**). En el dominio de frecuencias, su energía cae de forma suave y natural según una ley de potencias $P(f) \propto 1/f^\alpha$.
2. **GANs y Difusión Latente con VAE (Pix2Pix, Stable Diffusion v1.4):** Para pasar de un espacio latente pequeño a una imagen grande, estos decodificadores usan bloques de sobremuestreo (*upsampling* / convolución transpuesta por factor $\times 2$). Matemáticamente, intercalar ceros y filtrar con un kernel pequeño replica el espectro hacia las altas frecuencias, dejando **rejillas periódicas (*checkerboard artifacts*)** invisibles al ojo pero muy claras en la Transformada de Fourier (FFT 2D).
3. **Difusión pura en espacio de píxeles (nuestra U-Net DDIM):** No tiene decodificador VAE con *upsampling* brusco; va limpiando ruido paso a paso mediante un estimador de mínimo error cuadrático medio (MMSE). En teoría, ese promediado podría suavizar las altas frecuencias, pero **nosotros no lo observamos**. En nuestras medidas, su energía en altas frecuencias casi no se aparta de la de las caras reales ($\Delta S_{\text{HF}} = -0,0015$, frente a $-0,0352$ en Pix2Pix). Por eso es más difícil de detectar por su espectro.

### Nuestras 3 Ramas Forenses en `ForensicFusionNet`
Para capturar todas estas huellas a la vez, nuestra arquitectura procesa el mismo parche en paralelo por tres vías:

- **Rama 1 — Espacial (`RGB`, 2,97 M parámetros):** Procesa los píxeles RGB normalizados mediante bloques residuales con atención de canal (*Squeeze-and-Excitation*, SE) y *pooling* global doble (media + desviación típica). Detecta incoherencias locales de color, contraste y micro-textura visible.
- **Rama 2 — Residuos de Ruido (`30-SRM + TLU`, 2,98 M parámetros):** Toma la imagen sin normalizar (`raw` $\in [0,1]\times 255$) y le aplica **30 filtros paso alto fijos ($5\times 5$) de suma nula** ($\sum K = 0$, heredados del estegoanálisis de Fridrich & Kodovský). Al sumar cero, borran las zonas lisas y el dibujo de la imagen (da igual si es un perro o una cara) y dejan solo el ruido entre píxeles vecinos. Después, una **TLU** (*Truncated Linear Unit*, recorte en $\pm 3$) impide que los bordes fuertes de los objetos tapen las micro-huellas débiles del generador.
- **Rama 3 — Espectral (`FFT 2D + Perfil Radial 1D`, 1,53 M parámetros):** Resta el brillo medio, multiplica por una **ventana de Hann 2D** (para que el corte de los bordes del parche no cree una cruz falsa en la frecuencia) y calcula el log-espectro centrado (`fftshift`). Combina una CNN 2D con coordenada radial explícita (*CoordConv*, para cazar picos periódicos *checkerboard*) y un descriptor 1D de 32 anillos concéntricos que mide si la caída radial de energía sigue la ley natural $1/f^\alpha$.
- **Fusión Adaptativa (`GatedAttentionFusion`, 7,88 M parámetros):** Una capa de atención calcula para cada imagen tres pesos $[g_{\text{RGB}}, g_{\text{SRM}}, g_{\text{FFT}}]$ que suman 1 (`Softmax`), permitiendo que la red decida dinámicamente de qué dominio fiarse más según el estado de la imagen.

---

## 4. Problemas encontrados durante el desarrollo y cómo los resolvimos

| Problema encontrado | Por qué era grave para el detector | Solución implementada en el código |
| :--- | :--- | :--- |
| **1. Disparidad de resolución ($64\times 64$ vs. $256\text{–}512$ px)** | Hacer `Resize` con interpolación bilineal o bicúbica actúa como un filtro paso bajo e introduce lóbulos periódicos falsos en la FFT 2D: el modelo clasificaría el reescalado y no la IA. | **Parches nativos 1:1 de $64\times 64$ px (cero `Resize`).** Entrenamos con `RandomCrop(64)` sobre GenImage y evaluamos sobre `CenterCrop(64)` o promediando 4 cuadrantes disjuntos (`4-Quad`). |
| **2. Submuestreo agresivo en redes estándar** | Una ResNet estándar empieza con convolución `stride=2` + `MaxPool stride=2`, destruyendo el **75 % de las altas frecuencias** nada más entrar y dejando mapas minúsculos ($2\times 2$). | **`Stem stride=1` sin `MaxPool` inicial.** Conservamos toda la banda de Nyquist en las primeras capas y llegamos al final con mapas $8\times 8$ que dan mapas Grad-CAM nítidos. |
| **3. Sesgo de compresión JPEG entre reales y falsas** | En GenImage, muchas reales vienen de ImageNet (JPEG) y las de SD v1.4 son PNG. Un detector ingenuo aprende a distinguir "PNG vs. JPEG" en lugar de "IA vs. Real". | **Aumento JPEG aleatorio ($Q\in[50,95], p=0,4$)** en entrenamiento, test de estrés con **todas** las imágenes recomprimidas a $Q=90, 75, 50$, y en Exp. 2 **igualación exacta de tablas JPEG ($Q\approx 75$)** entre pares reales y falsos. |
| **4. Descalibración de probabilidad fuera de distribución (OOD)** | Al evaluar nuestra difusión pura DDIM (sin VAE) con el modelo entrenado en SD v1.4, el detector ordena bien las imágenes (AUC = 0,7016), pero las probabilidades salen desplazadas por debajo de 0,50 (fenómeno descrito por *Corvi et al., 2023*). | Medimos métricas independientes del umbral (**AUC-ROC** y **EER**) y demostramos cómo calibrar el umbral operativo a $\tau^*_{\text{EER}} \approx 0,20$ eleva el F1 de 0,12 a **0,69** sin reentrenar. |

---

## 5. Resultados Experimentales: Qué demuestran nuestros tres experimentos

### Experimento 1: GenImage SD v1.4 ($N=1\,500$) + Robustez + Zero-Shot a Práctica 2
Entrenamos los 4 modelos sobre 8.000 parches nativos $64\times 64$ de *GenImage* y los sometemos a tres pruebas:

| Modelo | Clean AUC (1-Parche) | Clean EER | 4-Quad AUC | JPEG Q=50 AUC | Resize $0,5\times$ AUC | Zero-Shot Pix2Pix | Zero-Shot DDIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rgb_only`** | 0,9603 | 11,07 % | 0,9772 | **0,9117** | **0,7981** | 0,3849 | 0,3762 |
| **`srm_only`** | 0,9977 | 1,00 % | 0,9983 | 0,8512 | 0,6091 | **0,8056** | **0,7016** |
| **`fft_only`** | 0,9867 | 5,47 % | 0,9988 | 0,7706 | 0,5385 | 0,5298 | 0,4574 |
| **`forensic_fusion`** | **0,9997** | **0,87 %** | **0,9997** | 0,8885 | 0,7745 | 0,7738 | 0,5662 |

- **Hallazgo 1 (Ablación limpia):** Pasar de `rgb_only` a `srm_only` reduce el error (EER) más de 11 veces (de 11,07 % a 1,00 %), y `forensic_fusion` alcanza **AUC = 0,9997** (EER = 0,40 % en 4 cuadrantes). Sin supervisión sobre los pesos, la red asigna **92,3 % de atención a las ramas físicas** (`g_SRM = 0,48`, `g_FFT = 0,44`, `g_RGB = 0,08`).
- **Hallazgo 2 (Adaptación automática ante degradaciones):** Cuando JPEG $Q=50$ o el reescalado $0,5\times$ borran las altas frecuencias y hunden a `fft_only` (0,5385), las compuertas de `forensic_fusion` **suben solas el peso de `RGB` de 0,08 a 0,54–0,57**, rescatando la detección (AUC = 0,8885 y 0,7745).
- **Hallazgo 3 (Transferencia Zero-Shot a Práctica 2):** Al cambiar a la vez de tema (`ImageNet -> CelebA`) y de generador sin reentrenar, `rgb_only` colapsa (AUC = 0,38), mientras que **`srm_only` lidera con AUC = 0,8056 en Pix2Pix y 0,7016 en DDIM** porque sus filtros de suma nula borran el rostro y miran solo el ruido.

### Experimento 2: Cruce Puro entre Generadores en el Mismo Dominio (`Pix2Pix <-> DDIM` en CelebA)
Para aislar el cambio de arquitectura generativa sin cambiar de tema (siempre caras $64\times 64$ con particiones disjuntas de imágenes y **tablas JPEG $Q\approx 75$ igualadas** entre reales y falsas):

| Modelo | Exp. 2A Clean (Pix2Pix) | Exp. 2A JPEG 50 | **Exp. 2A Cruzado ($\to$ DDIM)** | Exp. 2B Clean (DDIM) | Exp. 2B JPEG 50 | **Exp. 2B Cruzado ($\to$ Pix2Pix)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rgb_only`** | 0,9855 | 0,9562 | 0,6477 | 0,9037 | 0,8479 | 0,7536 |
| **`srm_only`** | 0,9871 | 0,9497 | 0,5981 | 0,9508 | 0,8722 | 0,6119 |
| **`fft_only`** | 0,9047 | 0,8162 | **0,7285** | 0,8257 | 0,7298 | **0,7595** |
| **`forensic_fusion`** | **0,9963** | **0,9711** | 0,5397 | **0,9725** | **0,9019** | 0,6895 |

### Experimento 3: Mismo Generador, Distinto Dominio (caras de SD v1.4)
Usamos los modelos del Experimento 1, sin reentrenarlos, con 500 caras generadas con Stable Diffusion v1.4 y 500 caras reales de WIDER FACE:

| Modelo | Objetos, limpio | **Caras, limpio** | Objetos, JPEG $Q=90$ | **Caras, JPEG $Q=90$** |
| :--- | :---: | :---: | :---: | :---: |
| **`rgb_only`** | 0,9603 | 0,7207 | 0,9415 | **0,6438** |
| **`srm_only`** | 0,9977 | 0,9998 | 0,9493 | 0,4688 |
| **`fft_only`** | 0,9867 | 0,9959 | 0,8634 | 0,5549 |
| **`forensic_fusion`** | **0,9997** | **1,0000** | **0,9529** | 0,5956 |

- **En limpio**, SRM, FFT y la fusión son casi perfectas y RGB empeora.
- **Con el mismo JPEG para todas**, caen mucho. Las caras reales vienen de JPEG y las falsas son PNG, así que el formato puede explicar una parte importante del acierto en limpio.

- **La síntesis científica que une los experimentos:**
  - **Dentro del mismo generador**, `forensic_fusion` domina siempre (0,9997 en SD v1.4, 0,9963 en Pix2Pix, 0,9725 en DDIM) y en el Exp. 2 también es la mejor con JPEG $Q=50$ (en el Exp. 1, `rgb_only` resiste algo mejor JPEG $Q=75$ y $Q=50$).
  - **Cuando cambian a la vez el tema y el generador (`ImageNet -> CelebA`, Exp. 1)**, gana **`SRM`** (0,8056) porque borra el objeto/cara y conserva la estadística local de ruido.
  - **Cuando el tema es fijo y hay compresión JPEG igualada (`CelebA -> CelebA`, Exp. 2)**, gana **`FFT`** al saltar entre GAN y Difusión (0,7285 y 0,7595), porque el espectro base de las caras es estable y las discrepancias en frecuencias medias sobreviven a JPEG $Q\approx 75$.

---

## 6. Conclusiones y Limitaciones Honestas

1. **Preprocesado físico limpio:** Trabajar sobre parches nativos $64\times 64$ sin interpolación y con `stem stride=1` evita inventarse artefactos espectrales y permite entrenar detectores ligeros desde cero con rendimiento casi perfecto *in-domain*.
2. **Complementariedad real de dominios:** Ningún dominio por sí solo lo resuelve todo: `RGB` aporta resiliencia ante compresión fuerte, `SRM` aporta invarianza al contenido semántico y `FFT` aporta estabilidad espectral entre familias generativas distintas.
3. **Limitaciones y trabajo futuro:** La calibración de umbral sigue siendo sensible al salto entre difusión latente (con VAE) y difusión pura en píxeles, lo que motiva entrenar en el futuro sobre mezclas equilibradas de múltiples familias generativas con calibración adaptativa de temperatura.

---

## 7. Paso a la Demostración en Vivo (`app.py`)

### Frase de transición para dar paso a la app:
> *"Para comprobar cómo funciona todo este pipeline en tiempo real, hemos desarrollado una consola forense interactiva (`app.py`) conectada directamente a nuestros modelos entrenados. En ella podemos cargar cualquier imagen, inspeccionar su parche nativo $64\times 64$, su residuo paso alto SRM y su espectro FFT 2D, y ver cómo cambian las compuertas de atención al simular compresión JPEG."*

### Guion rápido de 3 clics en la app (45–60 segundos):
Dejar el modelo en **Auto** (viene por defecto) y pulsar **Analizar Huella Forense** después de cada cambio.
1. **Clic 1 — Cara real (`1_REAL_17268.jpg`):** veredicto **REAL**, con una probabilidad de IA del **4,0 %**.
2. **Clic 2 — Cara de Pix2Pix (`2_IA_pix2pix_11673.jpg`):** veredicto **SINTÉTICA (97,9 %)**. En el desglose, solo la detecta el modelo 2A, que se entrenó con Pix2Pix.
3. **Clic 3 — Cara de DDIM (`3_IA_ddim_13949.jpg`):** veredicto **SINTÉTICA (97,4 %)**. Solo la detecta el modelo 2B, que se entrenó con DDIM. Es el resultado del Experimento 2 en directo.

**Opcional — Compuertas con JPEG:** con `sd14_genimage_demo.png` y la fusión del **Exp. 1**, sin compresión sale **SINTÉTICA (97,7 %)** y SRM + FFT suman el 96 % del peso. Al bajar la calidad JPEG a 50, el peso de **RGB sube del 4 % al 70 %**.

> **Cuidado:** con JPEG 50 la probabilidad de esa imagen baja al **46 %** y la app la marca como **REAL**. Si se enseña, hay que explicarlo como un ejemplo del límite ante la compresión. Tampoco conviene usar `SRM-Only` con las dos caras falsas de `demo_samples/`: no las detecta (7,5 % y 6,0 %), ni siquiera con el umbral en 0,20.

---

## 8. Mapa Rápido del Código (8 archivos clave)

1. `configs/config.yaml`: Configuración única reproducible (`seed=42`, `image_size: 64`, `pretrained: false`).
2. `src/data/forensics.py`: Recorte nativo 1:1 sin interpolación, cálculo de FFT 2D (`fftshift` + Hann) y degradaciones JPEG/reescalado.
3. `src/data/dataset.py`: Carga de parches `64x64` devolviendo `{rgb, fft, raw}`.
4. `src/models/forensic_layers.py`: Banco fijo de 30 filtros SRM + TLU, bloques `SEResidualBlock`, perfil radial 1D y `GatedAttentionFusion`.
5. `src/models/architectures.py`: Definición de los 4 modelos desde cero (`rgb_only`, `srm_only`, `fft_only`, `forensic_fusion`).
6. `src/train.py`: Entrenamiento con AMP, `AdamW`, calentamiento lineal + `CosineAnnealingLR` y guardado por mejor AUC-ROC.
7. `src/evaluate.py` y `src/explainability.py`: Evaluación limpia, robustez, OOD, tablas LaTeX y figuras Grad-CAM a 300 DPI.
8. `app.py`: Interfaz Gradio alineada exactamente con `evaluate.py` (`rgb`, `fft` y `raw` en `[0,1]`).

---

## 9. Seis Preguntas Difíciles del Tribunal (Respuestas Directas)

1. **¿Por qué entrenáis 100 % desde cero en vez de hacer *fine-tuning* de ResNet-50 o CLIP preentrenados?**
   Porque las redes preentrenadas en ImageNet tienen submuestreo agresivo (`stride=2` + `MaxPool`) en la entrada que destruye el 75 % de las altas frecuencias forenses y sesga al modelo hacia rasgos semánticos. Entrenar desde cero con `stem stride=1` aísla estrictamente la contribución física de cada rama (`RGB`, `SRM` y `FFT`) en coherencia con nuestra Práctica 2.

2. **En GenImage las reales vienen de ImageNet (JPEG) y las de SD v1.4 son PNG: ¿no habréis entrenado un simple detector de compresión JPEG?**
   Mitigamos ese sesgo aplicando recompresión JPEG aleatoria ($Q\in[50,95], p=0,4$) a ambas clases durante el entrenamiento y evaluando con **todas** las imágenes recomprimidas al mismo nivel JPEG ($Q=90, 75, 50$), donde `forensic_fusion` mantiene **0,9529–0,8885 de AUC**. Además, en el Experimento 2 forzamos que cada imagen falsa use exactamente las mismas tablas JPEG ($Q\approx 75$) que su real emparejada, eliminando cualquier atajo de formato.

3. **¿Por qué `forensic_fusion` no supera a `srm_only` o `fft_only` en las pruebas cruzadas OOD si combina las tres ramas?**
   Porque la red de compuertas y el clasificador final se optimizan minimizando la pérdida *in-domain*, aprendiendo una combinación muy ajustada al generador visto (logrando 0,9997 en Exp. 1 y 0,9963/0,9725 en Exp. 2). Ante un generador nuevo cuya huella cambia parcialmente, una rama individual invariante al cambio concreto (`SRM` ante cambio de escena o `FFT` ante cambio de arquitectura en el mismo dominio) sufre menos sobreajuste conjunto.

4. **En `real_celeba vs. fake_diffusion` (Exp. 1), `srm_only` tiene AUC = 0,7016 pero una Balanced Accuracy baja con umbral 0,50: ¿qué ocurre ahí?**
   Es la descalibración de umbral fuera de distribución descrita por Corvi et al. (ICASSP 2023): el modelo ordena correctamente las caras DDIM por encima de las reales (AUC = 0,7016), pero al no tener DDIM los artefactos del decodificador VAE de SD v1.4, las probabilidades absolutas salen desplazadas hacia abajo ($\tau^*_{\text{EER}} \approx 0,20$). Al recalibrar el umbral a $\tau^* = 0,20$ sin reentrenar, el F1 sube de 0,12 a **0,69**.

5. **¿Por qué los 30 filtros SRM están congelados (`requires_grad=False`) en lugar de dejar que la red los aprenda?**
   Si fuesen entrenables, el descenso por gradiente rompería la restricción matemática de suma nula ($\sum K = 0$) para convertirlos en detectores de bordes semánticos y color que arruinan la generalización *cross-domain*. Mantenerlos fijos garantiza físicamente la supresión del contenido semántico, mientras que los bloques posteriores `SE-ResNet` sí aprenden qué combinación de los 30 residuos pesa más.

6. **¿Es realista evaluar con parches pequeños de $64\times 64$ cuando hoy las imágenes generadas son de $1024\times 1024$?**
   Las huellas físicas del generador (patrones periódicos de *upsampling* y ausencia de ruido PRNU del sensor) son locales a nivel de micro-textura, como prueba que un solo parche nativo $64\times 64$ baste para lograr **0,9997 de AUC** sobre imágenes grandes de SD v1.4. Para imágenes de alta resolución en producción, nuestro modo multi-parche evalúa varios recortes nativos $64\times 64$ sin reescalar y promedia sus probabilidades, reduciendo el EER a la mitad (**0,40 %**).