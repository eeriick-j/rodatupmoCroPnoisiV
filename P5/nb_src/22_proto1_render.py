# ══════════════════════════════════════════════════════════════════════════
#  4.2 · RENDER Y PIPELINE EN VIVO DEL PROTOTIPO 1
# ══════════════════════════════════════════════════════════════════════════
SHORT = {"angry": "ENF", "disgust": "ASC", "fear": "MIE", "happy": "ALE",
         "sad": "TRI", "surprise": "SOR", "neutral": "NEU"}


@dataclass
class MirrorState:
    smoother: EmotionStabilizer = field(default_factory=EmotionStabilizer)
    particles: Particles = field(default_factory=Particles)
    history: list = field(default_factory=list)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(7))
    frames: int = 0


def _valence(ema):
    return float(ema[EMOTIONS.index("happy")] * 1.0 + ema[EMOTIONS.index("surprise")] * 0.45
                 - ema[EMOTIONS.index("sad")] * 0.8 - ema[EMOTIONS.index("angry")] * 0.85
                 - ema[EMOTIONS.index("fear")] * 0.65 - ema[EMOTIONS.index("disgust")] * 0.6)


def render_moodmirror(frame, face, probs, state: MirrorState, caption=None,
                      show_landmarks=False, no_face=False):
    H, W = frame.shape[:2]
    s = W / 640.0
    state.frames += 1

    if probs is not None:
        label_idx, ema, conf, low = state.smoother.update(probs)
    else:
        label_idx, ema, conf, low = state.smoother.label, state.smoother.ema, 0.0, True

    label = EMOTIONS[label_idx] if label_idx is not None else "neutral"
    color = bgr(EMO_COLOR[label])

    # 1–2 · ambiente
    if face is not None:
        add_vignette(frame, color, 0.34)
        add_aura(frame, face.center, int(0.95 * max(face.w, face.h)), color, 0.45)

    # 3 · glitch de miedo sobre la propia cara
    if label == "fear" and face is not None:
        _glitch(frame, face, state.rng)

    # 4 · accesorios / metáforas ancladas
    if face is not None and not no_face:
        if label == "happy":
            _sunglasses(frame, face)
        elif label == "sad":
            _storm(frame, face, rain=True)
            _tear(frame, face)
        elif label == "angry":
            _storm(frame, face, lightning=True)
        elif label == "surprise":
            _exclamation(frame, face)
        elif label == "disgust":
            _stink(frame, face)
        elif label == "neutral":
            _halo(frame, face)

    # 5 · partículas
    if face is not None and not low:
        if label == "happy":
            state.particles.spawn("confetti", face, 3, H, W)
            if state.frames % 3 == 0:
                state.particles.spawn("hearts", face, 1, H, W)
        elif label == "sad":
            state.particles.spawn("rain", face, 4, H, W)
        elif label == "angry":
            state.particles.spawn("steam", face, 2, H, W)
        elif label == "surprise":
            state.particles.spawn("sparks", face, 4, H, W)
        elif label == "disgust":
            state.particles.spawn("bubbles", face, 2, H, W)
        elif label == "fear":
            state.particles.spawn("dust", face, 2, H, W)
        else:
            state.particles.spawn("dust", face, 1, H, W)
    state.particles.update(H, W)
    state.particles.draw(frame)

    # 6 · caja técnica y landmarks
    if face is not None:
        _frame_corners(frame, face.box, color, int(24 * s), max(2, int(2 * s)))
        if show_landmarks and face.landmarks is not None:
            draw_landmarks(frame, face.landmarks, color=(0, 255, 200), radius=1)

    # 7 · HUD superior izquierdo
    x, y, w, h = int(14 * s), int(14 * s), int(302 * s), int(100 * s)
    rounded_panel(frame, x, y, x + w, y + h, (10, 16, 28), 0.72, int(14 * s))
    cv2.rectangle(frame, (x, y + int(10 * s)), (x + int(5 * s), y + h - int(10 * s)), color, -1, cv2.LINE_AA)
    put_text(frame, "MOODMIRROR · P5", (x + int(18 * s), y + int(22 * s)), 0.36 * s, (170, 185, 210), 1)
    shown = EMO_ES[label].upper() if not low else "ANALIZANDO…"
    put_text(frame, shown, (x + int(18 * s), y + int(56 * s)), 0.82 * s, (255, 255, 255), 2)
    _careto(frame, (x + w - int(38 * s), y + int(40 * s)), int(23 * s), label)

    # barra de confianza
    bx1, by = x + int(18 * s), y + int(72 * s)
    bw = int(150 * s)
    cv2.rectangle(frame, (bx1, by), (bx1 + bw, by + int(8 * s)), (48, 56, 72), -1, cv2.LINE_AA)
    cv2.rectangle(frame, (bx1, by), (bx1 + int(bw * max(0.0, min(1.0, conf))), by + int(8 * s)),
                  color, -1, cv2.LINE_AA)
    put_text(frame, f"{conf * 100:4.1f} %", (bx1 + bw + int(8 * s), by + int(9 * s)), 0.38 * s,
             (220, 228, 240), 1)
    val = _valence(ema) if ema is not None else 0
    put_text(frame, f"valencia {val:+.2f}", (bx1, y + int(94 * s)), 0.33 * s, (150, 205, 255), 1)

    # 8 · barras de probabilidad (derecha)
    if ema is not None:
        px, py, pw = W - int(168 * s), int(14 * s), int(154 * s)
        ph = int(7 * 19 * s + 20 * s)
        rounded_panel(frame, px, py, px + pw, py + ph, (10, 16, 28), 0.70, int(12 * s))
        put_text(frame, "PROBABILIDADES", (px + int(12 * s), py + int(16 * s)), 0.32 * s,
                 (160, 175, 200), 1)
        for i, emo in enumerate(EMOTIONS):
            yy = py + int((26 + i * 19) * s)
            put_text(frame, SHORT[emo], (px + int(10 * s), yy + int(8 * s)), 0.31 * s,
                     (205, 215, 230), 1)
            bar_x = px + int(44 * s)
            bar_w = int(72 * s)
            cv2.rectangle(frame, (bar_x, yy), (bar_x + bar_w, yy + int(8 * s)), (46, 54, 70), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (bar_x, yy), (bar_x + int(bar_w * float(ema[i])), yy + int(8 * s)),
                          bgr(EMO_COLOR[emo]), -1, cv2.LINE_AA)
            put_text(frame, f"{ema[i] * 100:2.0f}", (bar_x + bar_w + int(5 * s), yy + int(8 * s)),
                     0.30 * s, (190, 202, 220), 1)

    # 9 · frase de reacción
    by1 = H - int(56 * s)
    rounded_panel(frame, int(14 * s), by1, W - int(14 * s), by1 + int(42 * s), (10, 16, 28), 0.74, int(12 * s))
    cv2.circle(frame, (int(32 * s), by1 + int(21 * s)), int(4 * s), color, -1, cv2.LINE_AA)
    put_text(frame, REACTION[label] if not low else "Colócate frente a la cámara…",
             (int(46 * s), by1 + int(27 * s)), 0.46 * s, (245, 248, 252), 1)

    # 10 · rótulo de clip (opcional)
    if caption:
        caption_ascii = ascii_text(caption)
        tw = cv2.getTextSize(caption_ascii, cv2.FONT_HERSHEY_DUPLEX, 0.42 * s, 1)[0][0]
        cx1 = (W - tw) // 2 - int(10 * s)
        rounded_panel(frame, cx1, int(12 * s), cx1 + tw + int(20 * s), int(44 * s), (10, 16, 28), 0.65, int(10 * s))
        put_text(frame, caption_ascii, (cx1 + int(10 * s), int(36 * s)), 0.42 * s, (240, 245, 255), 1)

    state.history.append({
        "probs": (ema if ema is not None else np.zeros(7)).tolist(),
        "label": label if label_idx is not None else None,
        "conf": float(conf),
    })
    return frame, {"label": label if label_idx is not None else None, "conf": float(conf),
                   "probs": (ema if ema is not None else np.zeros(7)).tolist()}


class MoodMirror:
    """Pipeline completo: detección → alineación → CNN → estabilización → render."""

    def __init__(self, model, mode="VIDEO", seed=7):
        self.model = model
        self.lm = Landmarker(mode)
        self.state = MirrorState(particles=Particles(seed),
                                 rng=np.random.default_rng(seed))

    def process(self, frame, caption=None, show_landmarks=False, timestamp_ms=None):
        faces = self.lm.detect(frame, timestamp_ms)
        if not faces:                      # respaldo: caja Haar (sin landmarks)
            faces = detect_haar(frame, min_size=60)
        if not faces:
            return render_moodmirror(frame, None, None, self.state, caption, show_landmarks, no_face=True)
        face = faces[0]
        al = align_face(frame, face)
        p = self.model.predict(al["gray"][None, ..., None].astype("float32") / 255.0, verbose=0)[0]
        return render_moodmirror(frame, face, p, self.state, caption, show_landmarks)

    def close(self):
        self.lm.close()


print("✅ Pipeline MoodMirror listo")
