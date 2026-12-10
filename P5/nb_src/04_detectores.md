## 1 · 👁️ Detectores y landmarks: cuatro miradas al mismo rostro

Antes de clasificar emociones hay que **encontrar la cara** y **normalizarla**. Esta sección compara los cuatro detectores que ofrece el material de la práctica y mide lo que de verdad importa en un prototipo interactivo: acierto, latencia y si proporcionan landmarks utilizables.

| Detector | Familia | Salida | Fortaleza | Debilidad |
|:--|:--|:--|:--|:--|
| **Viola–Jones** (`haarcascade`) | Boosting + Haar | Caja (+ ojos con otra cascada) | Muy rápido, sin GPU, clásico | Frágil con pose, luz y oclusiones |
| **SSD-ResNet10** (`res10_300x300`) | CNN de una etapa | Caja + confianza | Buen equilibrio precisión/velocidad | Cajas a veces holgadas |
| **MTCNN** | Cascada de 3 CNNs | Caja + confianza + 5 puntos | Muy preciso, landmarks básicos | Lento en CPU (~1 s/imagen) |
| **MediaPipe Face Landmarker** | BlazeFace + mesh | Caja + **478 puntos** + **52 blendshapes** | Landmarks densos, expressividad, vídeo | Más coste por frame; sesgo en poses extremas |

<div style="background:#f6f8fc;border:1px solid #dde5f2;border-radius:12px;padding:14px 18px;margin:10px 0;">
<b style="color:#243149;">Por qué 478 y no 68.</b> MediaPipe devuelve 468 puntos del mesh facial + 10 de iris (5 por ojo). Los 468 permiten dibujar contornos, medir apertura ocular/bucal y estimar pose; los de iris habilitan mirada. Los <i>blendshapes</i> son 52 coeficientes (0–1) que describen acciones faciales (sonrisa, parpadeo, cejas, mandíbula…) y son la base del Prototipo 2.
</div>

En la comparativa se usa el **mismo fotograma** para los cuatro y se repite la inferencia varias veces tras un calentamiento. Además de la latencia, se comprueba cuántas caras detecta cada uno: en imágenes de una sola persona, detectar 0 o 2 ya es un fallo.
