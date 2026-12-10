<div style="background:linear-gradient(135deg,#0d1526 0%,#182a4e 48%,#3b1d5e 100%);padding:36px 40px;border-radius:20px;color:#ffffff;box-shadow:0 12px 34px rgba(13,21,38,.35);">
  <div style="font-size:12px;letter-spacing:2.4px;color:#9fb3d9;text-transform:uppercase;">Universidad de Las Palmas de Gran Canaria · Visión por Computador</div>
  <h1 style="margin:10px 0 4px;font-size:40px;line-height:1.1;color:#ffffff;font-weight:800;">Práctica 5 · Biometría facial</h1>
  <div style="font-size:18px;color:#d7e2f7;margin-bottom:18px;">Detección, landmarks y dos prototipos que reaccionan al rostro</div>
  <div style="display:flex;flex-wrap:wrap;gap:8px;">
    <span style="background:#f4b942;color:#1b2333;padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700;">OpenCV</span>
    <span style="background:#6c5ce7;color:#ffffff;padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700;">MediaPipe · 478 landmarks</span>
    <span style="background:#2ec4b6;color:#08221f;padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700;">Keras · CNN propia</span>
    <span style="background:#e0568a;color:#ffffff;padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700;">DeepFace</span>
    <span style="background:#ffffff;color:#182a4e;padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700;">FER2013 · RAVDESS</span>
  </div>
  <div style="margin-top:22px;font-size:13px;color:#aab9d6;">Aridane Miranda Domínguez · Erick Justo Sosa</div>
</div>

<br>

<table style="width:100%;border-collapse:separate;border-spacing:10px 0;">
<tr>
<td style="width:33%;background:#eef4ff;border-left:5px solid #4c6fff;border-radius:12px;padding:14px 16px;vertical-align:top;">
  <div style="font-size:12px;color:#4c6fff;font-weight:800;letter-spacing:1px;">PROTOTIPO 1</div>
  <div style="font-size:18px;font-weight:800;color:#16233d;margin:4px 0;">MoodMirror</div>
  <div style="font-size:13px;color:#40506e;">Un modelo <b>entrenado por nosotros</b> lee la emoción del rostro y la escena reacciona: aura, partículas, filtros anclados a landmarks y un <i>timeline</i> emocional.</div>
</td>
<td style="width:33%;background:#f3efff;border-left:5px solid #6c5ce7;border-radius:12px;padding:14px 16px;vertical-align:top;">
  <div style="font-size:12px;color:#6c5ce7;font-weight:800;letter-spacing:1px;">PROTOTIPO 2</div>
  <div style="font-size:18px;font-weight:800;color:#16233d;margin:4px 0;">Careto Vivo</div>
  <div style="font-size:13px;color:#40506e;">Una marioneta digital que <b>imita tu cara</b> con 52 <i>blendshapes</i> y pose 3D, se pone accesorios y reacciona a tus gestos. Temática libre.</div>
</td>
<td style="width:33%;background:#eafaf7;border-left:5px solid #2ec4b6;border-radius:12px;padding:14px 16px;vertical-align:top;">
  <div style="font-size:12px;color:#0f8b7f;font-weight:800;letter-spacing:1px;">EXTRAS</div>
  <div style="font-size:18px;font-weight:800;color:#16233d;margin:4px 0;">Comparativa completa</div>
  <div style="font-size:13px;color:#40506e;">Clásicos (HOG/LBP/PCA/SVM) vs CNN vs DeepFace, robustez ante degradaciones, validación cruzada de dominio con RAVDESS y latencias.</div>
</td>
</tr>
</table>

<br>

## 🧭 Índice

| # | Sección | Qué encontrarás |
|:-:|:--|:--|
| **0** | ⚙️ Entorno y reproducción | Versiones, rutas, comprobación de modelos y datos, semillas |
| **1** | 👁️ Detectores y landmarks | Viola–Jones, SSD-ResNet, MTCNN, MediaPipe; benchmark y alineación |
| **2** | 📊 Dataset FER2013 | Selección, estadísticas, desbalanceo, preprocesado |
| **3** | 🧠 Modelo biométrico | Baselines clásicos → CNN residual → evaluación → DeepFace → robustez → RAVDESS |
| **4** | 🪞 Prototipo 1 · MoodMirror | Escenario, arquitectura, reacciones, demo y modo webcam |
| **5** | 🎭 Prototipo 2 · Careto Vivo | Marioneta facial, accesorios, demo y modo webcam |
| **6** | ⚡ Coste computacional | Latencia por componente y viabilidad en tiempo real |
| **7** | 📝 Informe automático | `results/INFORME.md` con las cifras de esta ejecución |
| **8** | 📦 Entrega y criterios | Estructura, puesta en marcha, rúbrica, ética y trabajo futuro |

<br>

<div style="background:#fff8e6;border:1px solid #f4d58d;border-radius:14px;padding:18px 20px;">
<div style="font-weight:800;color:#7a5a00;font-size:15px;margin-bottom:8px;">▶️ Antes de ejecutar: tres reglas</div>
<ol style="margin:6px 0 0 18px;color:#4b3c0a;font-size:14px;line-height:1.65;">
<li><b>Ejecuta de arriba abajo.</b> Las celdas están encadenadas: cada sección reutiliza lo anterior.</li>
<li><b>La primera vez tarda más.</b> Se descargan pesos de DeepFace/MediaPipe y se entrena la CNN (ver tiempos abajo). Después todo va a caché.</li>
<li><b>No hace falta cámara</b> para las demos: se generan a partir de los vídeos de RAVDESS y de las fotos incluidas. El modo webcam es opcional.</li>
</ol>
</div>

<br>

<table style="width:100%;border-collapse:collapse;font-size:13px;">
<tr style="background:#f2f5fa;color:#2b3a55;">
  <th style="text-align:left;padding:9px 12px;border-bottom:2px solid #dde4f0;">Fase</th>
  <th style="text-align:left;padding:9px 12px;border-bottom:2px solid #dde4f0;">Celdas</th>
  <th style="text-align:left;padding:9px 12px;border-bottom:2px solid #dde4f0;">Coste orientativo (CPU 4 núcleos)</th>
</tr>
<tr><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">Entorno + detectores + datos</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">0 – 2</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">≈ 2 min (importar TensorFlow es lo más lento)</td></tr>
<tr><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">Baselines clásicos</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">3.1</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">≈ 3 – 6 min</td></tr>
<tr><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;"><b>Entrenamiento CNN</b></td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">3.2</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;"><b>≈ 45 – 75 min</b> (se guarda y no se repite)</td></tr>
<tr><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">Evaluación + extras</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">3.3 – 3.6</td><td style="padding:8px 12px;border-bottom:1px solid #e8edf6;">≈ 5 – 10 min</td></tr>
<tr><td style="padding:8px 12px;">Prototipos + demos</td><td style="padding:8px 12px;">4 – 5</td><td style="padding:8px 12px;">≈ 4 – 8 min</td></tr>
</table>

<div style="margin-top:10px;font-size:12px;color:#6b7a90;">💡 Si tienes prisa, activa <code>FAST_DEV = True</code> en la celda de configuración: reduce el experimento a 2 épocas y 2 000 muestras para comprobar que todo funciona. <b>No uses ese modo para la entrega.</b></div>
