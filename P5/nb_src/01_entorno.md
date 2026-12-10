## 0 · ⚙️ Entorno y reproducción

<div style="background:#eef4ff;border-left:6px solid #4c6fff;border-radius:10px;padding:14px 18px;margin:6px 0 18px;">
<b style="color:#1f3a8a;">Objetivo.</b> Que el cuaderno se ejecute de principio a fin en el equipo del corrector sin tocar rutas ni descargar nada a mano. Todo lo pesado está cacheado y todo lo opcional degrada con elegancia.
</div>

### Qué se ha preparado

| Recurso | Ubicación | Origen / licencia |
|:--|:--|:--|
| Cascadas Haar (cara, ojos, sonrisa, perfil…) | `models/haarcascades/` | OpenCV, BSD-3 |
| Detector SSD-ResNet10 (DNN) | `material_original/res10_300x300_ssd_iter_140000.caffemodel` + `deploy.prototxt.txt` | OpenCV extra models |
| MediaPipe Face Landmarker (478 puntos + 52 *blendshapes*) | `models/mediapipe/face_landmarker.task` | Google, Apache-2.0 |
| FER2013 (7 emociones, 48×48) | `data/raw/fer2013/*.parquet` → `data/processed/fer2013_oficial.npz` | Kaggle / público, uso académico |
| RAVDESS (Actor 01, 120 clips) | `data/raw/ravdess/extracted/Actor_01/` | CC BY-NC-SA 4.0 |
| Fotos de demostración | `faces/` | material de la práctica |

> **Sobre FER2013.** Se parte de los parquet incluidos, que conservan la columna oficial `Usage` (`Training` / `PublicTest` / `PrivateTest`). El cuaderno reconstruye la partición **oficial** (28 709 / 3 589 / 3 589), no una partición aleatoria. Esto es importante: evita fuga de información entre *train* y *test* y hace los resultados comparables con la literatura.

### Qué se descarga la primera vez

| Modelo | Tamaño aprox. | Cuándo |
|:--|--:|:--|
| DeepFace (emotion, age, gender, race) | ~40 MB | solo al ejecutar la sección 3.4 |
| MediaPipe Face Landmarker | 3.6 MB | ya incluido; se descarga si falta |
| SSD-ResNet10 | 10.7 MB | ya incluido; se descarga si falta |

La descarga es automática y se guarda en `~/.deepface` (configurable con `DEEPFACE_HOME`). Si no hay internet, las celdas de DeepFace lo avisan y el resto del cuaderno sigue funcionando.

### Reproducibilidad

- Semilla global `42` para NumPy, Python, Keras y `train_test_split`.
- Divisiones **estratificadas** y guardadas en disco.
- Métricas y figuras se escriben en `results/`; el cuaderno genera además un informe `results/INFORME.md` con las cifras reales de tu ejecución.
- Los experimentos caros (`models/emotion_cnn.keras`) se **reutilizan** si ya existen. Para reentrenar: `CFG["force_train"] = True`.

```text
P5/
├── P5_biometria_facial.ipynb     ← este cuaderno
├── README.md                     ← memoria de la práctica
├── requirements.txt / environment.yml
├── scripts/                      ← comprobación de entorno, datos y modelos
├── models/                       ← cascadas, mediapipe y emotion_cnn.keras
├── data/                         ← FER2013 y RAVDESS (no se versionan)
├── faces/                        ← fotos de demostración
├── material_original/            ← material entregado por el profesorado
└── results/                      ← figuras, métricas, vídeos y GIFs
```
