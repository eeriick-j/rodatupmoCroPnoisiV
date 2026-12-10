# ══════════════════════════════════════════════════════════════════════════
#  5.2 · PIPELINE Y RENDER EN VIVO DE CARETO VIVO
# ══════════════════════════════════════════════════════════════════════════
CARETO_PHRASE = {
    "neutral": "Te estoy copiando… muévete",
    "smile": "¡Esa sonrisa es contagiosa!",
    "surprise": "¡Uy! Se me han abierto los ojos",
    "angry": "Ceño fruncido detectado…",
    "wink": "Guiño recibido",
    "kiss": "¡Un beso para la cámara!",
}
CARETO_ES = {"neutral": "NEUTRO", "smile": "SONRISA", "surprise": "SORPRESA",
             "angry": "ENFADO", "wink": "GUIÑO", "kiss": "BESO"}


def _fit_into(img, w, h, pad=0):
    """Encaja una imagen en (w, h) manteniendo proporción (bandas oscuras)."""
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:] = (18, 20, 30)
    if img is None:
        return canvas
    s = min((w - 2 * pad) / img.shape[1], (h - 2 * pad) / img.shape[0])
    nw, nh = max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))
    res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = res
    return canvas


def render_caretovivo(frame, face, sig: FaceSignals, t=0.0, caption=None, show_landmarks=False):
    H, W = 420, 1000
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:] = (14, 16, 24)
    left_w = 500

    # ── panel izquierdo: realidad
    real = _fit_into(frame, left_w, H)
    canvas[:, :left_w] = real
    if face is not None and show_landmarks and face.landmarks is not None:
        off = np.array([(left_w - frame.shape[1]) // 2, (H - frame.shape[0]) // 2])
        for p in face.landmarks:
            cv2.circle(canvas, tuple(np.int32(p + off)), 1, (0, 255, 200), -1, cv2.LINE_AA)

    # ── panel derecho: avatar
    state = draw_avatar_scene(canvas, left_w, 0, W, H, sig, t=t)
    cv2.line(canvas, (left_w, 0), (left_w, H), (46, 52, 70), 2, cv2.LINE_AA)

    # ── títulos
    rounded_panel(canvas, 16, 14, 244, 58, (8, 12, 22), 0.66, 10)
    put_text(canvas, "CARETO VIVO · P5", (28, 42), 0.44, (225, 232, 245), 1)
    rounded_panel(canvas, left_w + 16, 14, W - 16, 58, (8, 12, 22), 0.42, 10)
    put_text(canvas, "AVATAR ESPEJO · 52 BLENDSHAPES", (left_w + 30, 42), 0.40,
             (225, 232, 245), 1)

    # ── chip de estado
    chip = CARETO_ES[state]
    tw = cv2.getTextSize(chip, cv2.FONT_HERSHEY_DUPLEX, 0.62, 1)[0][0]
    cx1 = left_w + 18
    rounded_panel(canvas, cx1, 72, cx1 + tw + 28, 108, bgr(EMO_COLOR.get(
        {"smile": "happy", "angry": "angry", "surprise": "surprise",
         "kiss": "disgust", "wink": "happy"}.get(state, "neutral"), "#7d8ca3")), 0.86, 12)
    put_text(canvas, chip, (cx1 + 14, 98), 0.62, (18, 22, 34), 1, shadow=False)

    # ── barras de señales
    signals = [("sonrisa", sig.smile, "#f2b134"), ("boca abierta", sig.jaw, "#e0568a"),
               ("cejas", max(sig.brow_down, sig.brow_up), "#7b6cf6"),
               ("parpadeo", max(sig.blink_l, sig.blink_r), "#2ec4b6"),
               ("beso", sig.pucker, "#e4572e")]
    bx0, by0 = left_w + 20, H - 156
    rounded_panel(canvas, bx0 - 6, by0 - 26, W - 20, by0 + 5 * 24 + 6, (8, 12, 22), 0.55, 12)
    put_text(canvas, "SEÑALES EN TIEMPO REAL", (bx0 + 6, by0 - 8), 0.32, (150, 166, 194), 1)
    for i, (name, val, col) in enumerate(signals):
        yy = by0 + 14 + i * 24
        put_text(canvas, name, (bx0 + 6, yy + 8), 0.34, (200, 210, 226), 1)
        x1 = bx0 + 132
        bw = 200
        cv2.rectangle(canvas, (x1, yy), (x1 + bw, yy + 9), (44, 50, 66), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, yy), (x1 + int(bw * float(np.clip(val, 0, 1))), yy + 9),
                      bgr(col), -1, cv2.LINE_AA)
        put_text(canvas, f"{val:.2f}", (x1 + bw + 10, yy + 9), 0.32, (190, 202, 220), 1)

    # ── frase inferior
    rounded_panel(canvas, 16, H - 52, W - 16, H - 12, (8, 12, 22), 0.70, 12)
    cv2.circle(canvas, (36, H - 32), 5, bgr(EMO_COLOR.get(
        {"smile": "happy", "angry": "angry", "surprise": "surprise",
         "kiss": "disgust", "wink": "happy"}.get(state, "neutral"), "#7d8ca3")), -1, cv2.LINE_AA)
    put_text(canvas, CARETO_PHRASE[state] if sig.valid else "Acércate: te estoy buscando…",
             (52, H - 26), 0.50, (245, 248, 252), 1)

    if caption:
        tw = cv2.getTextSize(caption, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)[0][0]
        x1 = max(12, (left_w - tw) // 2)
        rounded_panel(canvas, x1, H - 96, x1 + tw + 20, H - 64, (8, 12, 22), 0.52, 10)
        put_text(canvas, caption, (x1 + 10, H - 74), 0.42, (235, 240, 250), 1)
    return canvas, state


class CaretoVivo:
    def __init__(self, mode="VIDEO", seed=3):
        self.lm = Landmarker(mode)
        self.sig = FaceSignals()
        self.frames = 0
        self.t0 = time.perf_counter()

    def process(self, frame, caption=None, timestamp_ms=None, show_landmarks=False):
        faces = self.lm.detect(frame, timestamp_ms)
        raw = extract_signals(faces[0]) if faces else FaceSignals(valid=False)
        if faces:
            self.sig = self.sig.ema(raw, alpha=0.45)
        else:
            self.sig = FaceSignals(**{**asdict(self.sig), "valid": False})
        self.frames += 1
        return render_caretovivo(frame, faces[0] if faces else None, self.sig,
                                 t=time.perf_counter() - self.t0, caption=caption,
                                 show_landmarks=show_landmarks)

    def close(self):
        self.lm.close()


print("✅ Pipeline Careto Vivo listo")
