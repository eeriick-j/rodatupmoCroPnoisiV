# Informe automático · P5 · Biometría facial

Este documento se escribe solo al final del cuaderno. Todas las tablas salen de los objetos calculados en las celdas anteriores; si cambias un hiperparámetro y vuelves a ejecutar, el informe se actualiza.

## 1 · Resumen

- **Modelo propio:** CNN residual de 617663 parámetros (7.58 MB) entrenada desde cero.
- **Test oficial (PrivateTest, n=3589):** accuracy **61.6%**, balanced accuracy **54.4%**, macro-F1 **0.546**, top-2 **80.6%**.

- **Mejor clásico:** HOG + SVM con macro-F1 0.499 (sobre 12000 imágenes de train).

- **DeepFace (preentrenado) en el mismo subconjunto:** accuracy 58.7%, macro-F1 0.574.

- **Dos prototipos:** *MoodMirror* (CNN → escena reactiva) y *Careto Vivo* (avatar guiado por 478 landmarks + 52 blendshapes). Ambos generan MP4 y GIF sin necesidad de cámara.


## 2 · Entorno de ejecución

| Componente | Versión |
|:--|--:|
| Python | 3.11.5 |
| NumPy | 2.0.2 |
| pandas | 3.1.1 |
| OpenCV | 4.12.0 |
| scikit-learn | 1.9.1 |
| scikit-image | 0.26.0 |
| Matplotlib | 3.11.2 |
| TensorFlow | 2.18.1 |
| Keras | 3.15.1 |
| MediaPipe | 1.2.3 |
| DeepFace | 0.0.105 |
| MTCNN | 1.0.0 |


## 3 · Conjunto de datos

Origen: **npz cacheado**. Partición oficial respetada (train 28.709 · val 3.589 · test 3.589). Media de píxeles 0.508. desviación 0.255.

| Emoción | Train | Val | Test | % train |
|:--|--:|--:|--:|--:|
| Enfado | 3995 | 467 | 491 | 13.9 |
| Asco | 436 | 56 | 55 | 1.5 |
| Miedo | 4097 | 496 | 528 | 14.3 |
| Alegría | 7215 | 895 | 879 | 25.1 |
| Tristeza | 4830 | 653 | 594 | 16.8 |
| Sorpresa | 3171 | 415 | 416 | 11.0 |
| Neutro | 4965 | 607 | 626 | 17.3 |

![Figura 1 · Desbalanceo de FER2013.](figures/04_dataset_distribucion.png)

*Figura 1 · Desbalanceo de FER2013.*

![Figura 2 · Muestras por clase.](figures/05_dataset_muestras.png)

*Figura 2 · Muestras por clase.*

## 4 · Detectores y landmarks

| Detector | ms/imagen | FPS teórico | caras/imagen | acierto 1 cara | imágenes | landmarks | reps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Viola–Jones | 59.3 | 16.9 | 1.0 | 1.0 | 4 | 0 | 8 |
| SSD-ResNet10 | 36.0 | 27.8 | 1.8 | 0.5 | 4 | 0 | 8 |
| MTCNN | 254.7 | 3.9 | 1.0 | 1.0 | 4 | 5 | 2 |
| MediaPipe | 15.2 | 65.9 | 1.0 | 1.0 | 4 | 478 | 3 |

![Figura 3 · Latencia y acierto de los cuatro detectores.](figures/01_benchmark_detectores.png)

*Figura 3 · Latencia y acierto de los cuatro detectores.*

![Figura 4 · Mesh de 478 puntos y contornos.](figures/02_landmarks_478.png)

*Figura 4 · Mesh de 478 puntos y contornos.*

## 5 · Clásicos, CNN propia y DeepFace

| Modelo | Accuracy | Balanced acc. | macro-F1 | weighted-F1 | entreno (s) | predicción (ms/img) | dims |
|:--|--:|--:|--:|--:|--:|--:|--:|
| HOG + SVM | 0.519 | 0.476 | 0.499 | 0.515 | 103.109 | 6.119 | 900 |
| PCA + SVM | 0.449 | 0.411 | 0.431 | 0.446 | 33.856 | 1.893 | 150 |
| PCA + KNN | 0.339 | 0.332 | 0.339 | 0.336 | 0.004 | 0.066 | 150 |
| LBP + SVM | 0.344 | 0.317 | 0.334 | 0.345 | 24.010 | 1.539 | 90 |
| Píxeles + KNN | 0.326 | 0.315 | 0.324 | 0.324 | 0.015 | 0.645 | 2304 |

*Comparación justa:* los clásicos se ajustan sobre **12.000** imágenes de train (subconjunto estratificado por coste en CPU) y la CNN sobre **28.709**; el test es idéntico (**3.589**). La comparación es conservadora con los clásicos.

![Figura 5 · Comparativa de descriptores clásicos.](figures/07_baselines_clasicos.png)

*Figura 5 · Comparativa de descriptores clásicos.*

| Métrica | Valor |
|:--|--:|
| Accuracy | 0.6163 |
| Balanced accuracy | 0.5435 |
| macro-F1 | 0.5455 |
| weighted-F1 | 0.6042 |
| Top-2 | 0.8064 |

Entrenamiento: 18 épocas · 135 s/época · 40.5 min · 617.663 parámetros.

![Figura 6 · Curvas de entrenamiento.](figures/08_cnn_curvas.png)

*Figura 6 · Curvas de entrenamiento.*

![Figura 7 · Matriz de confusión, F1 por clase y calibración.](figures/09_confusion_f1_calibracion.png)

*Figura 7 · Matriz de confusión, F1 por clase y calibración.*

![Figura 8 · Errores con mayor confianza.](figures/10_errores.png)

*Figura 8 · Errores con mayor confianza.*

DeepFace se evaluó sobre 300 imágenes: accuracy 0.587 (IC95 0.530–0.641), macro-F1 0.574, 21 ms/imagen. Nuestra CNN en las mismas imágenes: accuracy 0.637, macro-F1 0.572. Con n=300, un acierto son 0.3 puntos: tómese como indicativo.

![Figura 9 · CNN propia frente a DeepFace.](figures/11b_deepface_comparativa.png)

*Figura 9 · CNN propia frente a DeepFace.*

## 6 · Robustez y cambio de dominio

| Condición | Accuracy | macro-F1 | clases pred. | caída acc. |
|:--|--:|--:|--:|--:|
| clean | 0.616 | 0.546 | 7 | 0.000 |
| blur | 0.561 | 0.470 | 7 | 0.055 |
| oscura | 0.597 | 0.515 | 7 | 0.019 |
| ruido | 0.343 | 0.272 | 6 | 0.273 |
| baja resolución | 0.497 | 0.396 | 7 | 0.119 |
| mascarilla | 0.373 | 0.310 | 6 | 0.244 |

Condición más dañina: **ruido** (accuracy 0.343, caída +0.273). Con n=3589 las diferencias pequeñas no son concluyentes.

![Figura 10 · Degradaciones controladas.](figures/12_robustez.png)

*Figura 10 · Degradaciones controladas.*

RAVDESS (voz/teatro, alta resolución) → FER2013: accuracy **0.467** · macro-F1 **0.342** sobre 120 clips estratificados por emoción y actor. Línea base mayoritaria (neutral): **0.200** (ventaja +0.267). La comparación correcta es contra esa línea base; FER2013 y RAVDESS no comparten distribución ni taxonomía.

![Figura 11 · Matriz de confusión cross-dataset.](figures/13_ravdess.png)

*Figura 11 · Matriz de confusión cross-dataset.*

## 7 · Prototipos

### 7.1 · MoodMirror

| Clip | Real | Predicción dominante | Confianza media | Frames |
|:--|--:|--:|--:|--:|
| 01-01-03-01-01-01-01 | alegría | Alegría | 0.866 | 35 |
| 01-01-05-01-01-01-01 | enfado | Neutro | 0.469 | 39 |
| 01-01-04-01-01-01-01 | tristeza | Neutro | 0.458 | 38 |
| 01-01-08-01-01-01-01 | sorpresa | Neutro | 0.444 | 34 |

Vídeo: `demos/01_moodmirror.mp4` · GIF: `demos/01_moodmirror.gif`.

![Figura 12 · Evolución de la emoción estimada.](figures/16_moodmirror_timeline.png)

*Figura 12 · Evolución de la emoción estimada.*

### 7.2 · Careto Vivo

| Clip | Real en RAVDESS | Estado dominante | Frames |
|:--|--:|--:|--:|
| 01-01-03-01-01-01-01 | alegría | SONRISA | 35 |
| 01-01-08-01-01-01-01 | sorpresa | ENFADO | 34 |
| 01-01-05-01-01-01-01 | enfado | ENFADO | 39 |

Vídeo: `demos/02_caretovivo.mp4` · GIF: `demos/02_caretovivo.gif`.

![Figura 13 · Galería de estados del avatar.](figures/17_careto_estados.png)

*Figura 13 · Galería de estados del avatar.*

![Figura 14 · Señales que mueven el avatar.](figures/18_careto_senales.png)

*Figura 14 · Señales que mueven el avatar.*

## 8 · Coste computacional

| Componente | ms | FPS equivalente |
|:--|--:|--:|
| CNN emociones · 1 imagen | 39.5 | 25.3 |
| CNN emociones · por imagen en lote 64 | 1.8 | 553.0 |
| MediaPipe · 478 landmarks + 52 blendshapes | 13.8 | 72.5 |
| Render de un prototipo | 29.7 | 33.7 |
| MoodMirror extremo a extremo | 127.2 | 7.9 |
| Careto Vivo extremo a extremo | 41.3 | 24.2 |

![Figura 15 · Presupuesto de tiempo por fotograma.](figures/19_latencia.png)

*Figura 15 · Presupuesto de tiempo por fotograma.*

## 9 · Conclusiones

1. **La CNN supera a los clásicos.** Macro-F1 0.546 frente a 0.499 del mejor clásico (HOG + SVM). El aumento de datos y la representación espacial aprendida marcan la diferencia.

2. **CNN propia y DeepFace quedan en un rango similar** (macro-F1 0.572 frente a 0.574 con n=300); la muestra no permite declarar un ganador.

3. **La condición más dañina es «ruido»** (caída +0.273); el resto de degradaciones se mantiene dentro de un margen similar.

4. **En RAVDESS el modelo supera la línea base mayoritaria** (0.467 frente a 0.200, 120 clips), aunque el cambio de dominio sigue siendo severo y la muestra es pequeña.

5. **Los landmarks son un fin en sí mismos.** Careto Vivo demuestra que 478 puntos y 52 blendshapes bastan para una interacción expresiva sin entrenar ningún modelo.

6. **Un clasificador de emociones no lee la mente.** Estima una expresión aparente y depende de la cultura, la pose y la iluminación. Los prototipos lo presentan como espejo lúdico, muestran su confianza y evitan cualquier uso diagnóstico.


## Anexo · Inventario de resultados

```text
results/
├── INFORME.md
├── figures/   (20 figuras)
├── demos/     (4 archivos de vídeo/GIF)
└── *.csv · *.json
```
