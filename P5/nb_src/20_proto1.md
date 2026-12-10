## 4 · 🪞 Prototipo 1 · **MoodMirror**: un espejo que reacciona a tu emoción

<div style="background:#eef4ff;border-left:6px solid #4c6fff;border-radius:12px;padding:14px 18px;margin:6px 0 16px;">
<b style="color:#1f3a8a;">Escenario.</b> Instalación para ferias, aulas o eventos: una pantalla muestra a la persona y, en lugar de un filtro plano, construye una <b>escena emocional</b>. La emoción se estima con la CNN entrenada en la sección 3 y se convierte en color, partículas, accesorios anclados al rostro y una frase de reacción. El objetivo no es diagnosticar: es <b>provocar una reacción</b> y hacer visible lo que el modelo cree ver.
</div>

### 4.1 · Arquitectura

```text
              ┌──────────────────────────────────────────────────────────────┐
  cámara /    │ 1. DETECCIÓN          2. NORMALIZACIÓN       3. MODELO      │
  vídeo  ───► │ MediaPipe 478 pts  →  rotar ojos + recorte → CNN 48×48     │
              │ (fallback: Haar)      cuadrado 48×48         7 emociones   │
              └───────────────────────────────┬──────────────────────────────┘
                                              │ probabilidades
                                              ▼
              ┌──────────────────────────────────────────────────────────────┐
              │ 4. ESTABILIZACIÓN   EMA + histéresis + confianza mínima      │
              │    (evita parpadeos entre clases y cambios por un frame)     │
              └───────────────────────────────┬──────────────────────────────┘
                                              ▼
              ┌──────────────────────────────────────────────────────────────┐
              │ 5. REACCIÓN     aura · partículas · accesorios en landmarks  │
              │                 HUD de probabilidades · frase · timeline     │
              └──────────────────────────────────────────────────────────────┘
```

### 4.2 · Guion de reacciones

| Emoción | Aura | Partículas | Accesorio anclado | Frase |
|:--|:--|:--|:--|:--|
| **Alegría** | ámbar cálido | confeti + corazones | gafas de sol sobre los ojos | “¡Esa sonrisa ilumina la sala!” |
| **Tristeza** | azul profundo | lluvia fina | nube + lágrima bajo el ojo | “Un abrazo virtual para ti” |
| **Enfado** | rojo | vapor ascendente | nube de tormenta + rayo | “Respira: 4 s dentro · 7 s fuera” |
| **Sorpresa** | rosa | chispas radiales | signo de exclamación | “¡No te lo esperabas!” |
| **Miedo** | violeta | motas inquietas | glitch sutil en la cara | “Tranquilo, solo es una demo” |
| **Asco** | verde | burbujas | líneas de olor desde la nariz | “Algo aquí no sienta bien…” |
| **Neutro** | gris azulado | polvo lento | halo | “Modo zen activado” |

### 4.3 · Robustez (lo que separa una demo de un prototipo)

| Riesgo | Mitigación |
|:--|:--|
| Detección intermitente | MediaPipe como detector principal; Haar como respaldo si no hay landmarks |
| Parpadeo de la clase | EMA de probabilidades + cambio solo si se supera un margen durante 3 frames |
| Baja confianza | umbral 0,30 y etiqueta “?” si el modelo no está seguro |
| Pose/luz | alineación por ojos + recorte cuadrado; se muestra la confianza para no fingir certeza |
| Falsos positivos | se elige la cara más grande y se exige caja mínima de 60 px |

### 4.4 · Qué se ejecuta

1. Una **demostración estática** sobre las tres fotos incluidas (permite inspeccionar el render).
2. Una **demo reproducible sin cámara** sobre clips de RAVDESS: genera MP4 y GIF de menos de 30 s.
3. Un **modo webcam** opcional (`run_moodmirror_live()`), con teclas `L` (landmarks) y `ESC` (salir).
