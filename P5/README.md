# P5 · Biometría facial — *MoodMirror* y *Careto Vivo*

Práctica 5 de Visión por Computador (ULPGC). Un único cuaderno que cubre el enunciado
completo: dos prototipos que reaccionan a información facial —uno con un **modelo
biométrico entrenado desde cero**— y todo el trabajo experimental que permite defender
las decisiones con números.

| | |
|:--|:--|
| **Cuaderno** | [`P5_biometria_facial.ipynb`](P5_biometria_facial.ipynb) |
| **Versión autónoma** | [`P5_compartir.ipynb`](P5_compartir.ipynb): un solo archivo, sin la carpeta del proyecto |
| **Modelo propio** | CNN residual compacta (~0,13 M parámetros) sobre FER2013 |
| **Prototipo 1** | *MoodMirror*: emoción → escena reactiva con aura, partículas y accesorios |
| **Prototipo 2** | *Careto Vivo*: avatar espejo guiado por 478 landmarks y 52 blendshapes |
| **Vídeos** | `results/demos/01_moodmirror.gif/.mp4` y `02_caretovivo.gif/.mp4` (≤ 30 s) |
| **Informe** | `results/INFORME.md`, autogenerado con las cifras de cada ejecución |

---

## 1 · Qué contiene

```text
P5/
├── P5_biometria_facial.ipynb   cuaderno único de entrega
├── P5_compartir.ipynb          versión autónoma (dependencias + faces/ + descargas)
├── README.md                   este documento
├── prepare_data.py             datos + modelos auxiliares (no entrena)
├── requirements.txt            entorno reproducible (CPU)
├── environment.yml             alternativa con conda
├── nb_src/                     celdas fuente del cuaderno (markdown + python)
├── scripts/
│   ├── _build_notebook.py      ensambla nb_src/ → cuaderno
│   ├── hacer_notebook_compartir.py  genera P5_compartir.ipynb
│   ├── _smoke_test.py          ejecuta el cuaderno en FAST_DEV para cazar errores
│   └── empaquetar_entrega.py   genera ../P5_entrega.zip
├── data/
│   ├── raw/fer2013/            corpus original (parquet o csv)
│   ├── raw/ravdess/            vídeos para las demos
│   └── processed/fer2013_oficial.npz
├── models/
│   ├── emotion_cnn.keras       se crea al entrenar (no versionado)
│   ├── mediapipe/              face_landmarker.task
│   ├── haarcascades/           cascadas de OpenCV
│   └── dnn/                    SSD-ResNet10 (detector de respaldo)
├── faces/                      tres fotos de prueba
├── material_original/          material de la asignatura
└── results/
    ├── INFORME.md              informe automático
    ├── figures/                ~20 figuras
    ├── demos/                  MP4 + GIF de los dos prototipos
    └── *.csv · *.json          métricas crudas
```

El cuaderno se genera desde `nb_src/` para poder mantenerlo como código:

```bash
python scripts/_build_notebook.py     # nb_src/*.md + *.py → P5_biometria_facial.ipynb
```

No es necesario para ejecutarlo: el `.ipynb` ya está construido en la raíz.

### Versión de un solo archivo

`P5_compartir.ipynb` es el mismo cuaderno con cuatro celdas de arranque delante:
comprobación de dependencias, creación de `faces/` (las tres fotos van embebidas) y
detección de la carpeta de trabajo. Sirve para ejecutarlo en una máquina limpia sin
copiar `P5/`: descarga lo que falte (MediaPipe/SSD/Haar, FER2013 y, si se activa,
RAVDESS). Se regenera con:

```bash
python scripts/hacer_notebook_compartir.py
```

---

## 2 · Instalación

Probado con **Python 3.11.9 en Windows 11**, CPU de 4 núcleos físicos, sin GPU.

```powershell
cd P5
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name p5 --display-name "Python (P5)"
```

En Linux/macOS:

```bash
cd P5
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name p5 --display-name "Python (P5)"
```

> **ffmpeg** no hace falta instalarlo: `imageio-ffmpeg` trae un binario. Si tu sistema ya
> lo tiene, se usa ese.
>
> `deepface` y `mtcnn` descargan pesos la primera vez (~40 MB). Sin internet, el cuaderno
> **no falla**: la sección de DeepFace se omite y el resto continúa.

---

## 3 · Datos y modelos

```bash
python prepare_data.py          # idempotente: verifica y completa lo que falte
```

El script:

1. Reconstruye la **partición oficial** de FER2013 desde la columna `Usage`
   (`Training` 28 709 · `PublicTest` 3 589 · `PrivateTest` 3 589) y guarda
   `data/processed/fer2013_oficial.npz`. No mezcla identidades entre train y test.
2. Extrae RAVDESS si solo hay el `.zip`.
3. Copia las cascadas Haar de OpenCV, el detector SSD-ResNet10 del material y descarga
   el modelo de MediaPipe si falta.
4. Comprueba el estado y avisa de lo que falte.

**Si partes de cero**, coloca en `data/raw/`:

| Corpus | Qué descargar | Dónde dejarlo |
|:--|:--|:--|
| FER2013 | [FER-2013 en Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) (`fer2013.csv`) o los tres `.parquet` | `data/raw/fer2013/` |
| RAVDESS | [RAVDESS en Zenodo](https://zenodo.org/record/1188976) (vídeos, ~1 GB) | `data/raw/ravdess/*.zip` |

Sin RAVDESS el cuaderno sigue funcionando: las demos de vídeo se omiten con un aviso y
los prototipos pueden probarse con las fotos de `faces/` o con webcam.

---

## 4 · Ejecución

```bash
jupyter lab P5_biometria_facial.ipynb
```

Ejecuta las celdas en orden (`Run All`). La primera vez entrena la CNN; después carga
`models/emotion_cnn.keras` en unos segundos. El caché guarda metadatos (`fast_dev`,
`epochs_run`, `train_limit`): si el `.keras` viene de un smoke test con `FAST_DEV`, se
rechaza y se reentrena automáticamente.

| Bloque | Primera vez | Con caché |
|:--|--:|--:|
| Detección, EDA y baselines clásicos | 3–5 min | 3–5 min |
| Entrenamiento CNN (18 épocas máx.) | 60–75 min | 5 s |
| Evaluación, robustez y RAVDESS | 3–6 min | 3–6 min |
| Demos (MP4 + GIF + figuras) | 2–3 min | 2–3 min |
| **Total** | **≈ 70–90 min** | **≈ 10 min** |

### Interruptores

En la celda `0 · Configuración global`:

| Variable | Efecto |
|:--|:--|
| `FAST_DEV = True` | 2 épocas / 2 000 imágenes / demos cortas. Todo el flujo en ~5 min (métricas malas). |
| `CFG["force_train"] = True` | Reentrena aunque exista el `.keras`. |
| `CFG["epochs"]` | Presupuesto máximo; *early stopping* decide. |
| `CFG["demo_fps"]` | Fotogramas por segundo de los GIF/MP4. |
| `CFG["deepface_samples"]` | Imágenes para la comparación con DeepFace (300 por defecto; se reporta IC95). |

### Empaquetado de entrega

```bash
python scripts/empaquetar_entrega.py   # → ../P5_entrega.zip
```

El ZIP excluye `.venv/`, `data/raw/`, `tmp_frames/`, `_smoke_exec.ipynb` y los artefactos
de Python. `P5/.gitignore` aplica las mismas exclusiones si se entrega por repositorio.

### Modo cámara (opcional)

Al final de cada prototipo hay una función que **no se ejecuta sola**:

```python
run_moodmirror_live()     # teclas: L landmarks · S captura · ESC salir
run_caretovivo_live()
```

La entrega no depende de ella: los vídeos se generan desde RAVDESS.

---

## 5 · Recorrido del cuaderno

| § | Contenido | Idea clave |
|:--|:--|:--|
| 0 | Configuración, rutas, estilo y auditoría del entorno | Todo lo ajustable está en un sitio |
| 1 | Cuatro detectores + 478 landmarks + alineación por ojos | Se elige MediaPipe con datos: latencia, acierto y utilidad |
| 2 | FER2013: partición oficial, desbalanceo, EDA | Sin fuga de identidad; `disgust` es 16,5× minoritaria |
| 3 | Clásicos (píxeles/PCA/HOG/LBP) vs CNN vs DeepFace | La comparación es el argumento, no la opinión |
| 3.5 | Robustez, cambio de dominio (RAVDESS) y latencia | Qué pasa cuando el mundo no es el dataset |
| 4 | **MoodMirror** | Emoción → color, partículas, accesorios anclados y frase |
| 5 | **Careto Vivo** | 52 blendshapes → avatar vectorial que copia tus gestos |
| 6 | Coste por fotograma y presupuesto | ¿Cabe en tiempo real? |
| 7 | Informe automático | `results/INFORME.md` con las cifras reales |
| 8 | Entrega, criterios y limitaciones | Mapa de la rúbrica y trabajo futuro |

---

## 6 · Decisiones de diseño (resumen)

- **Dataset: FER2013.** 48×48 encaja con el recorte de un rostro en tiempo real, cabe en
  CPU y tiene un techo humano conocido (65–70 %), lo que permite interpretar los números
  sin engañarse. Se respeta `Usage` y se documenta el desbalanceo.
- **Modelo: CNN residual de ~0,13 M parámetros.** Se midieron variantes de anchura y
  augmentación. La elegida entrena en ~4 min/época y deja el
  cuaderno en 70–90 min; una red más ancha no mejoraba lo suficiente para justificar
  el doble de tiempo.
- **Detector: MediaPipe Face Landmarker.** 478 puntos + 52 blendshapes a coste moderado.
  Haar y SSD quedan como respaldo; MTCNN se descarta para interacción por latencia.
- **Prototipo 1 interpreta; Prototipo 2 refleja.** Es deliberado: demuestran dos usos
  distintos de la información facial y evitan que el segundo sea un clon del primero.
- **Todo el render es vectorial con OpenCV.** Sin fuentes emoji ni assets externos:
  funciona en cualquier máquina y se puede grabar a vídeo sin pantalla.

---

## 7 · Resultados

No se incluyen cifras “a mano” en este README porque cambian con la ejecución. Al
terminar el cuaderno, `results/INFORME.md` contiene: accuracy, balanced accuracy,
macro-F1, top-2, matriz de confusión, F1 por clase, calibración, comparativa con los
clásicos y con DeepFace, robustez ante seis degradaciones, cambio de dominio con RAVDESS
y latencia por componente.

Figuras y vídeos quedan en `results/figures/` y `results/demos/`.

---

## 8 · Problemas frecuentes

| Síntoma | Causa / solución |
|:--|:--|
| `MediaPipe: Unable to open file` | Rutas con acentos o `º`. El cuaderno copia el modelo a una ruta ASCII temporal automáticamente. |
| `No se encontró cámara` | Normal en remoto. Usa la demo de vídeo; el modo cámara es opcional. |
| DeepFace tarda o falla | Descarga ~40 MB la primera vez. Sin internet se omite con un aviso. |
| El entrenamiento va lento | Cierra otras aplicaciones; TF usa todos los núcleos. Baja `CFG["epochs"]` o usa `FAST_DEV`. |
| `CUDA not available` | No hace falta GPU: todo está pensado para CPU. |
| El GIF pesa mucho | Baja `CFG["demo_fps"]` o el ancho en `write_gif(...)`. |

---

## 9 · Ética

FER2013 etiqueta *expresiones aparentes*, no estados internos, y sobrerrepresenta
determinados rostros. El modelo **no lee la mente** y no debe usarse para diagnóstico,
vigilancia ni decisiones sobre personas. Los prototipos muestran siempre su confianza,
evitan etiquetas cuando no están seguros y se presentan como arte interactivo. La
comparación de rendimiento entre grupos demográficos no es posible con este corpus
(no publica atributos protectores), y eso se declara como limitación en el informe.

---

## 10 · Contexto académico

Asignatura **Visión por Computador** · 4.º curso · Universidad de Las Palmas de Gran
Canaria. Práctica 5: prototipos reactivos con información facial y modelo biométrico
propio. El material de partida de la asignatura se conserva en `material_original/`.
