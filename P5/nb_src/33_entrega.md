## 8 · 📦 Entrega: qué hay, cómo se ejecuta y cómo se evalúa

### 8.1 · Estructura del proyecto

```text
P5/
├── P5_biometria_facial.ipynb      ← cuaderno único (esta entrega)
├── README.md                      ← instalación, ejecución y decisiones
├── requirements.txt · environment.yml
├── prepare_data.py                ← reconstruye FER2013 y extrae RAVDESS
├── data/
│   ├── raw/fer2013/*.parquet      ← corpus original (o fer2013.csv)
│   ├── raw/ravdess/               ← vídeos para las demos
│   └── processed/fer2013_oficial.npz
├── models/
│   ├── emotion_cnn.keras          ← modelo entrenado (se genera al ejecutar)
│   ├── mediapipe/face_landmarker.task
│   ├── haarcascades/*.xml
│   └── dnn/res10_*.caffemodel
├── faces/                         ← fotos de prueba incluidas
├── material_original/             ← material de la asignatura
├── scripts/                       ← utilidades y bancos de prueba
└── results/
    ├── INFORME.md                 ← informe autogenerado
    ├── figures/*.png              ← 20 figuras
    ├── demos/*.mp4 · *.gif        ← los dos vídeos de la entrega
    └── *.csv · *.json             ← métricas crudas
```

### 8.2 · Puesta en marcha

```bash
# 1. Entorno (Python 3.11)
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# 2. Datos y modelos auxiliares (idempotente; no entrena)
python prepare_data.py

# 3. Cuaderno
jupyter lab P5_biometria_facial.ipynb
```

> Si el corpus ya está en `data/raw/fer2013/` y los pesos en `models/`, el paso 2 solo
> verifica y no descarga nada. Todo el cuaderno funciona sin conexión una vez cacheado.

**Tiempos orientativos en CPU (4 núcleos):**

| Bloque | Primera ejecución | Siguientes (caché) |
|:--|--:|--:|
| Detección, EDA y clásicos | 3–5 min | 3–5 min |
| Entrenamiento CNN (18 épocas) | 60–75 min | 5 s (carga `.keras`) |
| Evaluación + DeepFace | 2–4 min | 2–4 min |
| Demos (MP4 + GIF) | 2–3 min | 2–3 min |
| **Total** | **≈ 70–90 min** | **≈ 10 min** |

<details>
<summary><b>¿Quieres probar el flujo en 2 minutos?</b></summary>

En la celda de configuración pon `FAST_DEV = True`: entrena 2 épocas con 2 000 imágenes,
reduce los baselines y acorta las demos. Todo el pipeline (incluidos informes y GIF) se
ejecuta igual, con métricas peores. Vuelve a ponerlo en `False` para la entrega.
</details>

> **El caché no se traga un smoke test.** `cnn_training_meta.json` guarda `fast_dev`,
> `epochs_run` y `train_limit`; si el `.keras` viene de un `FAST_DEV`, el cuaderno lo
> rechaza y reentrena aunque el archivo exista. Así no se entrega por accidente un modelo
> de 2 épocas.

**Empaquetado limpio para entregar:**

```bash
python scripts/empaquetar_entrega.py   # genera P5_entrega.zip fuera de P5/
```

Deja fuera `.venv/`, `data/raw/`, `tmp_frames/` y `_smoke_exec.ipynb` (el ZIP ronda
~300 MB con los datos procesados y los resultados).

### 8.3 · Entregables

| Entregable | Dónde | Estado |
|:--|:--|:--|
| Cuaderno único, ejecutable de arriba abajo | `P5_biometria_facial.ipynb` | ✅ |
| Modelo biométrico entrenado por el alumno | `models/emotion_cnn.keras` + sección 3 | ✅ |
| Prototipo 1 (modelo propio) | *MoodMirror*, sección 4 | ✅ |
| Prototipo 2 (tema libre) | *Careto Vivo*, sección 5 | ✅ |
| Vídeo/GIF ≤ 30 s | `results/demos/01_moodmirror.gif`, `02_caretovivo.gif` | ✅ |
| Dataset elegido y adaptación discutida | sección 2 | ✅ |
| Comparativa clásico vs neuronal vs DeepFace | secciones 3.1, 3.4, 3.5 | ✅ |
| Robustez y cambio de dominio | secciones 3.6 y 3.7 | ✅ |
| Informe con cifras reales | `results/INFORME.md` | ✅ |
| Reproducibilidad (semillas, versiones, splits) | secciones 0 y 2 | ✅ |
| ZIP limpio (sin `.venv`, datos raw ni temporales) | `scripts/empaquetar_entrega.py` | ✅ |

### 8.4 · Cómo se conecta con los criterios de evaluación

| Criterio | Dónde se demuestra |
|:--|:--|
| Uso de detectores y landmarks | §1: cuatro detectores, 478 puntos, alineación por ojos |
| Robustez del prototipo | §4.3 y §5.4: *fallbacks*, EMA, histéresis, umbral de confianza |
| Elección y adaptación del dataset | §2: FER2013, partición oficial, desbalanceo, recorte alineado |
| Discusión del entrenamiento | §3.2: arquitectura, ablación de coste, curvas, calibración |
| Complejidad del modelo | §3.2 y §6: 0,13 M parámetros, latencia medida, comparación con DeepFace |
| Extras | comparativa clásica, cambio de dominio, informe autogenerado, GIF |

### 8.5 · Limitaciones y trabajo futuro

- **Etiquetas ruidosas.** FER2013 fue anotado a mano y contiene errores; el techo práctico
  ronda el 65–70 %. Un *label cleaning* con consenso de varios modelos podría subir 2–4 puntos.
- **Sesgo demográfico.** El corpus sobrerrepresenta ciertos rostros. No se mide equidad por
  grupo porque FER2013 no publica atributos protectores; es una limitación del corpus, no
  una excusa. Cualquier despliegue real exigiría auditoría por subgrupos.
- **Emoción ≠ expresión.** El modelo estima la expresión aparente, no el estado interno.
  Los prototipos lo explicitan y muestran siempre su confianza.
- **Mejoras naturales.** *Test-time augmentation* (media de flip), *fine-tuning* en RAVDESS,
  destilación desde un modelo grande y cuantización a TFLite para llevar el prototipo a móvil.
- **Interacción.** El siguiente paso sería cerrar el bucle: que la reacción del sistema
  module la conducta del usuario (afecto computacional), midiendo si realmente provoca algo.

<div style="background:#eef4ff;border-left:6px solid #4c6fff;border-radius:12px;padding:16px 20px;margin:18px 0 6px;">
<b style="color:#1f3a8a;">Cierre.</b> La práctica pedía dos prototipos que reaccionaran a información facial; uno con un modelo entrenado por el alumno. Aquí hay dos, con filosofías opuestas: <b>MoodMirror</b> interpreta (CNN de 7 emociones y escena generativa) y <b>Careto Vivo</b> refleja (avatar geométrico con 52 blendshapes). Alrededor, todo lo necesario para defender las decisiones con números: cuatro detectores medidos, cinco baselines clásicos, una CNN compacta, DeepFace como control, robustez, cambio de dominio y latencia. Nada se afirma sin una tabla o una figura que lo respalde.
</div>
