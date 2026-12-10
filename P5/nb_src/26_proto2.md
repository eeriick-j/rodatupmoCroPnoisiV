## 5 · 🎭 Prototipo 2 · **Careto Vivo**: un avatar que te copia la cara

<div style="background:#fff2f6;border-left:6px solid #e0568a;border-radius:12px;padding:14px 18px;margin:6px 0 16px;">
<b style="color:#9c2a52;">Escenario (tema libre).</b> Una <b>máscara digital</b> para un museo o un aula: la persona se mira y, al lado, un dibujo animado repite sus gestos en tiempo real. No hay clasificación de emociones ni etiquetas: solo <b>geometría y 52 coeficientes de expresión</b> que mueven ojos, cejas, boca y accesorios. Es el contrapunto del Prototipo 1: <i>menos semántica, más espejo</i>.
</div>

### 5.1 · Por qué es un prototipo distinto (y no un duplicado)

| | MoodMirror | Careto Vivo |
|:--|:--|:--|
| Entrada | 478 landmarks → recorte 48×48 → CNN | 478 landmarks + **52 blendshapes** |
| Salida | 7 emociones + confianza | geometría continua (0–1) por acción facial |
| Reacción | escena, aura, partículas, frases | el propio avatar se transforma |
| Tiempo | necesita estabilización temporal | es instantáneo: sin clases que parpadear |
| Riesgo distinto | ambigüedad del modelo | latencia y pérdida de tracking |
| Papel en la práctica | modelo **entrenado por el alumno** | uso intensivo de landmarks/expresividad |

Los dos comparten detector y alineación, pero el segundo demuestra que MediaPipe no solo sirve para recortar: sus coeficientes bastan para una interacción expresiva sin entrenar nada.

### 5.2 · Del blendshape al dibujo

MediaPipe entrega 52 coeficientes con nombre (`mouthSmileLeft`, `jawOpen`, `browDownRight`, `eyeBlinkLeft`, `tongueOut`…). El avatar se dibuja por capas y cada capa consume una combinación:

| Rasgo | Fuente | Efecto |
|:--|:--|:--|
| Inclinación de cabeza | matriz de transformación facial | rota todo el avatar (±25°) |
| Posición/orientación | landmarks de ojos y mentón | desplaza y escala el avatar |
| Apertura de ojos | `eyeBlinkLeft/Right` | párpado; si < 0.15, guiño |
| Mirada | iris (468–477) dentro del ojo | pupilas que siguen |
| Cejas | `browDown*`, `browInnerUp`, `browOuterUp*` | enfado / sorpresa |
| Sonrisa | `mouthSmileLeft/Right` | comisuras arriba + mejillas |
| Boca abierta | `jawOpen` | óvalo interior + dientes |
| Beso | `mouthPucker` | boca pequeña + corazones |
| Lengua | `tongueOut` | sorpresa cómica |

### 5.3 · Reacciones del avatar

| Estado | Condición | Qué ocurre |
|:--|:--|:--|
| **Neutro** | todo bajo | respiración suave, parpadeo natural |
| **Sonrisa** | `smile > 0.35` | fondo cálido, mejillas, destellos |
| **Sorpresa** | `jawOpen > 0.35` y cejas arriba | ojos grandes, gorro de fiesta, “!” |
| **Enfado** | `browDown > 0.35` | ceño, fondo rojizo, vapor |
| **Guiño** | un ojo cerrado y el otro abierto | guiño + chispa |
| **Beso** | `mouthPucker > 0.45` | corazones flotando |

### 5.4 · Robustez

- Si se pierde la cara, el avatar **no desaparece**: se queda en “reposo” y avisa con un texto.
- Los coeficientes se suavizan con EMA (α = 0,45) para que el dibujo no vibre.
- Se exige un mínimo de landmarks visibles; si la cara está de perfil, se avisa en el HUD.
- Todo el render es vectorial con OpenCV: no depende de fuentes emoji ni de assets externos.

Igual que el Prototipo 1, incluye demo estática (galería de estados), demo en vídeo desde RAVDESS (MP4 + GIF ≤ 30 s) y modo webcam opcional.
