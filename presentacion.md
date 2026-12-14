# Guía Completa del Proyecto: Detección Forense Multimodal de Imágenes Generadas por IA
**Asignatura:** Métodos Generativos (ETSISI — UPM)  
**Repositorio:** `miguel-mxrxrx04/deteccion-forense-IA`  
**Objetivo de este documento:** Que todos los miembros del equipo dominen la motivación física, la arquitectura, los resultados de ambos experimentos y las respuestas clave para la defensa oral de 10 minutos (15–16 de diciembre).

---

## 1. De qué va el proyecto (en 30 segundos)

Cuando miramos una foto real frente a una generada por IA, nuestro cerebro busca fallos semánticos (dedos raros, letras deformadas, simetría extraña). Pero los modelos modernos ya casi no cometen esos errores.  
Nuestro proyecto ataca el problema desde la **física de la señal y el procesamiento de imagen** (basado en *Corvi et al., ICASSP 2023*):

* **Una foto real** pasa por una lente y un sensor físico (CMOS/CCD), dejando ruido microscópico natural (*shot noise*, interpolación del filtro Bayer CFA y ruido propio del sensor PRNU).
* **Una imagen generada por IA** nace de operaciones matemáticas en una red neuronal:
  * **GANs (como nuestra Pix2Pix de Práctica 2) y Difusión Latente (como Stable Diffusion v1.4)** usan bloques de sobremuestreo (*upsampling* / convoluciones transpuestas) que dejan **rejillas periódicas (*checkerboard artifacts*)** en las altas frecuencias.
  * **Modelos de Difusión en espacio de píxeles (como nuestra U-Net DDIM de Práctica 2)** eliminan ruido iterativamente y no usan un decodificador VAE. En nuestras medidas, su energía en altas frecuencias casi no se aparta de la de las caras reales ($\Delta S_{\text{HF}} = -0,0015$, frente a $-0,0352$ en Pix2Pix), así que **su huella espectral es más débil**.

**Nuestra solución:** Construimos un detector forense entrenado **desde cero** (`ForensicFusionNet`) que mira tres cosas a la vez sobre parches nativos de $64\times 64$ píxeles:
1. **Píxeles RGB** (textura y color local).
2. **Residuos paso alto SRM** (ruido microscópico tras borrar la escena).
3. **Espectro de frecuencias FFT 2D + caída radial 1D** (huellas periódicas y pérdida de energía en altas frecuencias).

---

## 2. Tres decisiones de diseño que os van a preguntar seguro

Si el profesor pregunta *«¿por qué lo hicisteis así?»*, estas son las tres respuestas clave:

### Decisión A: ¿Por qué entrenar 100 % desde cero y no usar ResNet-50 preentrenada?
* **El problema:** Las redes preentrenadas en ImageNet (ResNet, ConvNeXt, etc.) empiezan con una convolución $7\times 7$ de `stride=2` seguida de un `MaxPool` de `stride=2`. Eso reduce la imagen a la cuarta parte en las dos primeras capas, **destruyendo el 75 % de la resolución espacial y borrando las altas frecuencias** donde vive la huella del generador. Además, sesgan la red a reconocer objetos de ImageNet en vez de ruido.
* **Nuestra solución:** Entrenamos desde pesos aleatorios (`seed=42`) con un *stem* inicial con **`stride=1`** (sin submuestreo temprano) para mantener intactos todos los píxeles y frecuencias desde la primera capa.

### Decisión B: ¿Por qué recortar parches nativos de $64\times 64$ en lugar de reescalar?
* **El problema:** *GenImage (Stable Diffusion v1.4)* tiene imágenes de $256\times 256$ a $512\times 512$ px, mientras que nuestros modelos de la Práctica 2 generan caras de $64\times 64$ px. Si haces `Resize(64 -> 256)` o `Resize(256 -> 64)`, la interpolación bilineal/bicúbica promedia píxeles vecinos y **fabrica picos periódicos artificiales en la FFT 2D** que engañan al detector.
* **Nuestra solución:** **Cero interpolación.** Entrenamos con recortes aleatorios (`RandomCrop`) de **$64\times 64$ píxeles a escala real 1:1** sobre *GenImage*, y evaluamos nuestras caras de $64\times 64$ de Práctica 2 directamente sin tocar un solo píxel. En test *in-domain* también evaluamos promediando **4 cuadrantes nativos disjuntos** de $64\times 64$ (`4-Quad`).

### Decisión C: ¿Qué hace exactamente cada rama de `ForensicFusionNet`?
1. **Rama `rgb_only` (2,97 M parámetros):** Red residual con *stem* `stride=1`, normalización por lotes (`BatchNorm`), activación `GELU`, atención de canal *Squeeze-and-Excitation* (SE) y *pooling* global doble (media $\mu$ + desviación típica $\sigma$ de cada canal).
2. **Rama `srm_only` (2,98 M parámetros):** Aplica **30 filtros paso alto congelados** de *Spatial Rich Models* ($5\times 5$, suma cero $\sum K_{i,j} = 0$). Como suman cero, cualquier zona lisa se vuelve cero, el contenido suave se atenúa y **queda sobre todo el ruido residual**. Después aplica una **Unidad Lineal Truncada (`TLU`, $\tau=3.0$)** (`clamp` entre $-3$ y $+3$) para que los bordes fuertes de la foto (ej. el contorno de una cara) no tapen las micro-huellas débiles del generador.
3. **Rama `fft_only` (1,53 M parámetros):**
   * Resta la media por canal y multiplica por una **ventana de Hann 2D** (para que los bordes cortados del parche $64\times 64$ no generen líneas falsas en cruz en la FFT).
   * Calcula la FFT 2D centrada (`fftshift`) en escala logarítmica $\log(|F(u,v)| + \epsilon)$ y le añade un canal de distancia al centro (*CoordConv radial*).
   * En paralelo, calcula el **perfil radial azimutal 1D** (promediando la energía en $R=32$ anillos concéntricos desde frecuencias bajas hasta Nyquist).
4. **Fusión por Compuertas Dinámicas (`GatedAttentionFusion`, 7,88 M parámetros):** Una pequeña red calcula 3 pesos $(g_{\text{RGB}}, g_{\text{SRM}}, g_{\text{FFT}})$ que suman $1$ para cada imagen. Así la red decide dinámicamente de qué dominio fiarse más según la calidad de la imagen.

---

## 3. Cómo leer los resultados de los Experimentos 1, 2 y 3

Hemos realizado **tres experimentos complementarios** para responder a tres preguntas distintas:

### Experimento 1: Entrenamiento en *GenImage (SD v1.4)* $\to$ Robustez y *Zero-Shot* en Práctica 2
Entrenamos con 8.000 imágenes de *GenImage* (objetos variados + difusión latente SD v1.4) y evaluamos en:
1. Test *in-domain* limpio ($N=1.500$).
2. Test degradado con compresión **JPEG ($Q=90, 75, 50$)** y **reescalado ($0.5\times \to 1.0\times$)**.
3. **Zero-shot** sobre 108 imágenes nativas $64\times 64$ de nuestros modelos de Práctica 2 (`Pix2Pix` y `DDIM`).

| Modelo | Clean AUC (1-Parche) | Clean EER | 4-Quad AUC | JPEG Q=50 AUC | Resize $0.5\times$ AUC | Zero-Shot Pix2Pix | Zero-Shot DDIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rgb_only`** | 0,9603 | 11,07 % | 0,9772 | **0,9117** | **0,7981** | 0,3849 | 0,3762 |
| **`srm_only`** | 0,9977 | 1,00 % | 0,9983 | 0,8512 | 0,6091 | **0,8056** | **0,7016** |
| **`fft_only`** | 0,9867 | 5,47 % | 0,9988 | 0,7706 | 0,5385 | 0,5298 | 0,4574 |
| **`forensic_fusion`** | **0,9997** | **0,87 %** | **0,9997** | 0,8885 | 0,7745 | 0,7738 | 0,5662 |

**Lo que hay que contar de esta tabla:**
1. **En imágenes limpias, los dominios físicos arrasan:** `srm_only` baja el error (EER) más de 11 veces frente a `rgb_only` ($1,00\%$ vs. $11,07\%$), y `forensic_fusion` llega a **`AUC = 0,9997`** (`EER = 0,40 %` en 4 cuadrantes).
2. **Las compuertas se adaptan solas al ataque:** En imágenes limpias, `forensic_fusion` pone el **92,3 % de su peso en SRM y FFT** ($g_{\text{SRM}}=0,48, g_{\text{FFT}}=0,44, g_{\text{RGB}}=0,08$). Cuando aplicamos JPEG $Q=50$ o reescalado $0,5\times$ (que borran las altas frecuencias y hacen caer `fft_only` a $0,5385$), la red **sube sola el peso de `RGB` hasta el 54–57 %**, salvando el resultado (`AUC = 0,8885` y `0,7745`).
3. **Transferencia *zero-shot* a Práctica 2:** Al cambiar de escenas generales (ImageNet) a rostros (CelebA), `rgb_only` se pierde por completo (`AUC = 0,38`), mientras que **`srm_only` transfiere sin reentrenar (`0,8056` en Pix2Pix y `0,7016` en DDIM)** porque sus filtros de suma cero borran el contenido semántico de la cara.
4. **¿Por qué detecta mejor nuestra Pix2Pix (`0,8056`) que nuestra DDIM (`0,7016`)?** Porque tanto Stable Diffusion v1.4 (entrenamiento) como Pix2Pix usan decodificadores convolucionales con sobremuestreo, mientras que nuestra DDIM trabaja directamente en píxeles $64\times 64$ sin VAE. Por eso, en DDIM las probabilidades salen desplazadas hacia abajo y al calibrar el umbral de $\tau=0,50$ a $\tau^*=0,1987$, el F1-Score sube de `0,1176` a **`0,6909`** (fenómeno descrito por *Corvi et al., 2023*).

---

### Experimento 2: Entrenamiento en Dominio Facial Cerrado (CelebAMask-HQ $64\times 64$)
Para quitar el cambio de dominio (objetos $\to$ caras) y aislar únicamente el cambio de **familia generativa**, entrenamos los 4 modelos con caras reales de CelebA frente a un generador propio (con particiones disjuntas de imágenes: la real y sus dos falsas van siempre juntas) y evaluamos sobre el otro generador:
* **Exp. 2A:** Entrenado con **Pix2Pix (cGAN)** $\to$ Evaluado en **DDIM (Difusión)**.
* **Exp. 2B:** Entrenado con **DDIM (Difusión)** $\to$ Evaluado en **Pix2Pix (cGAN)**.

| Modelo | Exp. 2A Clean (Pix2Pix) | Exp. 2A JPEG 50 | **Exp. 2A Cruzado ($\to$ DDIM)** | Exp. 2B Clean (DDIM) | Exp. 2B JPEG 50 | **Exp. 2B Cruzado ($\to$ Pix2Pix)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rgb_only`** | 0,9855 | 0,9562 | 0,6477 | 0,9037 | 0,8479 | 0,7536 |
| **`srm_only`** | 0,9871 | 0,9497 | 0,5981 | 0,9508 | 0,8722 | 0,6119 |
| **`fft_only`** | 0,9047 | 0,8162 | **0,7285** | 0,8257 | 0,7298 | **0,7595** |
| **`forensic_fusion`** | **0,9963** | **0,9711** | 0,5397 | **0,9725** | **0,9019** | 0,6895 |

**Lo que hay que contar de esta tabla (el cierre perfecto):**
* **Dentro del mismo generador**, `forensic_fusion` vuelve a ganar en todo (`0,9963` y `0,9725` limpio; `0,9711` y `0,9019` bajo JPEG $Q=50$).
* **Al cruzar entre familias distintas ($\text{GAN} \leftrightarrow \text{Difusión}$)**, las ramas espaciales sobreajustan a las texturas concretas del generador visto durante el entrenamiento, mientras que **`fft_only` gana en ambas direcciones (`0,7285` y `0,7595`)**. El espectro es lo que menos se degrada al cambiar de generador, aunque en la dirección B casi empata con `rgb_only` (`0,7536`) y ningún modelo generaliza de forma fiable.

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

---

## 4. Glosario rápido de términos (por si os preguntan en el turno de dudas)

* **AUC-ROC:** Área bajo la curva ROC (entre `0.5` azar y `1.0` perfecto). Mide la capacidad del modelo para ordenar imágenes sintéticas por encima de reales **sin depender de dónde pongas el umbral $\tau$**.
* **EER (*Equal Error Rate*):** Punto en el que la tasa de falsos positivos (decir que una foto real es IA) iguala a la tasa de falsos negativos (dejar pasar una IA como real). Cuanto más bajo, mejor (`0,87 %` en nuestro modelo).
* **PRNU (*Photo-Response Non-Uniformity*):** Imperfecciones microscópicas únicas de cada sensor de cámara real debidas a ligeras variaciones en la sensibilidad de sus píxeles a la luz.
* **Filtros SRM (*Spatial Rich Models*):** Conjunto de 30 filtros paso alto diseñados originalmente para detectar mensajes ocultos (estegoanálisis) que extraen el ruido local entre píxeles vecinos anulando el dibujo de la imagen.
* **Ventana de Hann 2D:** Función suave que atenúa los bordes del recorte $64\times 64$ antes de hacer la FFT 2D, evitando que el corte brusco de los bordes cree una cruz artificial en el espectro de frecuencias.
* **Grad-CAM:** Técnica que usa los gradientes de la última capa convolucional para colorear qué zonas de la imagen (o qué frecuencias del espectro FFT) han empujado al detector a decir "es IA".

---

## 5. Mapa de archivos clave del repositorio

* `src/models/forensic_layers.py` — Implementación de los 30 filtros SRM, `TLU`, `SqueezeExcitation2d`, `AzimuthalRadialDescriptor` y `GatedAttentionFusion`.
* `src/models/architectures.py` — Definición de los 4 modelos (`rgb_only`, `srm_only`, `fft_only`, `forensic_fusion`).
* `src/data/forensics.py` — Recortes nativos $64\times 64$ sin interpolación, aumentos JPEG/blur y cálculo de espectros FFT.
* `src/evaluate.py` & `src/explainability.py` — Evaluación completa, pruebas de robustez y generación de figuras a 300 DPI.
* `kaggle/` — Notebooks usados para generar el dataset del Experimento 2 (`generarexp2.ipynb`) y entrenar/evaluar las direcciones A y B (`entrenaryevaluarexp2.ipynb`, `entrenamiento-diff.ipynb`).
* `outputs/figuras_paper/` — Las figuras finales listas para el informe en $\text{\LaTeX}$ y las diapositivas.
* `app.py` — Aplicación web interactiva en Gradio (puerto `7860`) para la demostración en vivo.

---

## 6. Guion de la presentación oral (10 minutos exactos)

1. **Minutos 0:00 – 2:30 | Problema y Estado del Arte (Persona 1):**
   * Por qué detectar IA visualmente ya no basta.
   * Diferencia física entre sensor real (PRNU), GAN/VAE (*upsampling* $\to$ rejillas FFT) y Difusión en píxeles (sin decodificador VAE, huella espectral más débil). Cita a *Corvi et al. (ICASSP 2023)*.
   * El problema de resolución ($256\times 256$ vs. $64\times 64$) y por qué prohibimos la interpolación (parches nativos 1:1).
2. **Minutos 2:30 – 5:00 | Arquitectura desde Cero (Persona 2):**
   * Por qué descartamos ResNet preentrenada (`stride=2` borra el 75 % de altas frecuencias) y usamos *stem* `stride=1`.
   * Explicar visualmente las 3 ramas (`RGB`, `30-SRM + TLU`, `FFT 2D + perfil radial 1D`) y la fusión por compuertas dinámicas.
3. **Minutos 5:00 – 8:30 | Resultados Exp. 1 y Exp. 2 (Persona 3):**
   * **Exp. 1:** Tabla de ablación (`AUC = 0,9997`), gráfica de adaptación automática de compuertas ante JPEG $Q=50$ (`fig6`), y transferencia *zero-shot* a vuestra Pix2Pix (`0,8056`) y DDIM (`0,7016`, calibración de umbral).
   * **Exp. 2:** Tabla cruzada en CelebA (`Pix2Pix` $\leftrightarrow$ `DDIM`), destacando que `FFT` gana en transferencia cruzada entre familias (`0,7285` y `0,7595`).
   * Enseñar `fig4` (Grad-CAM espacial y espectral).
4. **Minutos 8:30 – 10:00 | Demo en Vivo y Conclusiones (Persona 4):**
   * Ejecutar `app.py` (`localhost:7860`): en modo Auto, probar la cara real, la de Pix2Pix y la de DDIM de `demo_samples/` (pasos y resultados esperados en `ESTUDIO_PRESENTACION.md`, apartado 7).
   * Cerrar con las conclusiones y limitaciones honestas (sesgo JPEG de *GenImage* y calibración de umbral OOD).