# ══════════════════════════════════════════════════════════════════════════
#  5.1 · SEÑALES FACIALES Y DIBUJO VECTORIAL DEL AVATAR
# ══════════════════════════════════════════════════════════════════════════
from dataclasses import asdict, replace


@dataclass
class FaceSignals:
    smile: float = 0.0
    jaw: float = 0.0
    pucker: float = 0.0
    blink_l: float = 0.0
    blink_r: float = 0.0
    brow_in: float = 0.0
    brow_down: float = 0.0
    brow_up: float = 0.0
    squint: float = 0.0
    wide: float = 0.0
    tongue: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    valid: bool = False

    def ema(self, other: "FaceSignals", alpha=0.45) -> "FaceSignals":
        out = {}
        for k, v in asdict(self).items():
            o = getattr(other, k)
            out[k] = v if isinstance(v, bool) else (alpha * o + (1 - alpha) * v)
        out["valid"] = other.valid
        return FaceSignals(**out)


def extract_signals(face: Face) -> FaceSignals:
    """Traduce 52 blendshapes + geometría de landmarks a señales interpretables."""
    s = face.blendshapes or {}

    def g(name, default=0.0):
        return float(s.get(name, default))

    sig = FaceSignals(
        smile=0.5 * (g("mouthSmileLeft") + g("mouthSmileRight")),
        jaw=g("jawOpen"),
        pucker=g("mouthPucker"),
        blink_l=g("eyeBlinkLeft"),
        blink_r=g("eyeBlinkRight"),
        brow_in=g("browInnerUp"),
        brow_down=0.5 * (g("browDownLeft") + g("browDownRight")),
        brow_up=0.5 * (g("browOuterUpLeft") + g("browOuterUpRight")),
        squint=0.5 * (g("eyeSquintLeft") + g("eyeSquintRight")),
        wide=0.5 * (g("eyeWideLeft") + g("eyeWideRight")),
        tongue=g("tongueOut"),
        valid=face.landmarks is not None,
    )
    if face.landmarks is None:
        return sig

    a, b = _eye_centers(face)
    if a is None:
        return sig
    d = float(np.linalg.norm(b - a)) + 1e-6
    sig.roll = float(np.degrees(np.arctan2((b - a)[1], (b - a)[0])))
    mid = (a + b) / 2
    nose = face.landmarks[1]
    sig.yaw = float((nose[0] - mid[0]) / d)
    sig.pitch = float((nose[1] - mid[1]) / d - 0.50)
    if face.landmarks.shape[0] >= 478:
        iris = face.landmarks[[468, 469, 470, 471]].mean(axis=0)
        sig.gaze_x = float(np.clip((iris[0] - a[0]) / d * 4, -1, 1))
        sig.gaze_y = float(np.clip((iris[1] - a[1]) / d * 4, -1, 1))
    return sig


# ── Primitivas de dibujo ─────────────────────────────────────────────────
def _qbezier(p0, p1, p2, n=18):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return ((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2).astype(np.int32)


def _poly(img, pts, color, fill=True, thickness=2):
    arr = np.asarray(pts, np.int32)
    if fill:
        cv2.fillPoly(img, [arr], color, cv2.LINE_AA)
    else:
        cv2.polylines(img, [arr], False, color, thickness, cv2.LINE_AA)


def _heart_shape(img, c, r, color):
    x, y, r = int(c[0]), int(c[1]), max(4, int(r))
    cv2.circle(img, (x - r // 2, y - r // 3), max(2, r // 2), color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + r // 2, y - r // 3), max(2, r // 2), color, -1, cv2.LINE_AA)
    _poly(img, [(x - r, y - r // 4), (x + r, y - r // 4), (x, y + r)], color)


def _sparkle(img, c, r, color):
    x, y, r = int(c[0]), int(c[1]), max(3, int(r))
    t = max(2, r // 4)
    cv2.line(img, (x - r, y), (x + r, y), color, t, cv2.LINE_AA)
    cv2.line(img, (x, y - r), (x, y + r), color, t, cv2.LINE_AA)


# ── Avatar ────────────────────────────────────────────────────────────────
SKIN = (188, 214, 245)
HAIR = (52, 48, 62)
INK_A = (46, 38, 58)
LIP = (120, 96, 214)
WHITE = (250, 250, 252)
IRIS = (150, 110, 70)

AVATAR_BG = {
    "neutral": ((28, 30, 44), (44, 48, 68)),
    "smile": ((30, 52, 74), (58, 104, 120)),
    "surprise": ((62, 34, 72), (108, 62, 116)),
    "angry": ((26, 30, 78), (58, 46, 116)),
    "wink": ((34, 52, 70), (70, 100, 118)),
    "kiss": ((58, 34, 78), (104, 58, 110)),
}


def avatar_state(s: FaceSignals) -> str:
    if s.pucker > 0.42:
        return "kiss"
    # Sorpresa ANTES que enfado: boca abierta + cejas arriba/ojos abiertos.
    # Aguas abajo, una cara sorprendida también tiene ceño (brow_down), así que
    # el test de angry exigía boca cerrada (jaw < 0.28) para no robarle el turno.
    if s.jaw > 0.28 and s.smile < 0.45 and (s.brow_up > 0.10 or s.brow_in > 0.16 or s.wide > 0.30):
        return "surprise"
    if s.brow_down > 0.38 and s.smile < 0.30 and s.jaw < 0.28:
        return "angry"
    if s.smile > 0.32:
        return "smile"
    if abs(s.blink_l - s.blink_r) > 0.55 and max(s.blink_l, s.blink_r) > 0.55:
        return "wink"
    return "neutral"


def _paint_panel(canvas, x1, y1, x2, y2, c1, c2):
    roi = canvas[y1:y2, x1:x2]
    if roi.size == 0:
        return
    h = roi.shape[0]
    ramp = np.linspace(0, 1, h)[:, None, None]
    grad = (np.array(c1, np.float32)[None, None, :] * (1 - ramp)
            + np.array(c2, np.float32)[None, None, :] * ramp).astype(np.uint8)
    roi[:] = np.broadcast_to(grad, roi.shape).copy()


def draw_careto(canvas, s: FaceSignals, ox, oy, R=104, t=0.0, state=None):
    """Dibuja el avatar centrado en (ox, oy) con radio base R."""
    state = state or avatar_state(s)
    ang = np.radians(s.roll)
    ca, sa = np.cos(ang), np.sin(ang)
    extra = np.array([np.clip(s.yaw, -1, 1) * 0.10 * R,
                      np.clip(s.pitch, -1, 1) * 0.07 * R])

    def P(x, y):
        x, y = x * R, y * R
        return (int(ox + x * ca - y * sa + extra[0]),
                int(oy + x * sa + y * ca + extra[1]))

    roll_deg = float(s.roll)

    # orejas
    for sx in (-1, 1):
        cx, cy = P(sx * 0.94, 0.02)
        cv2.circle(canvas, (cx, cy), int(0.16 * R), SKIN, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), int(0.16 * R), INK_A, 2, cv2.LINE_AA)

    # cabeza (óvalo con mentón estrechado)
    head = []
    for th in np.linspace(0, 2 * np.pi, 73):
        x, y = 0.94 * np.sin(th), -1.12 * np.cos(th)
        if y > 0:
            x *= 1 - 0.24 * (y / 1.12) ** 2
        head.append(P(x, y))
    _poly(canvas, head, SKIN)
    _poly(canvas, head, INK_A, fill=False, thickness=3)

    # pelo: casquete + flequillo
    cap = [P(x, y) for th in np.linspace(np.pi, 2 * np.pi, 28)
           for x, y in [(0.98 * np.sin(th), -1.16 * np.cos(th))]]
    fringe = [P(0.98 * np.sin(np.pi * k / 7) * (0.9 - 0.12 * (k % 2)),
                -0.30 - 0.12 * (k % 3) / 2) for k in range(8)]
    _poly(canvas, cap + fringe[::-1], HAIR)
    # mechón animado
    tip = P(0.10 + 0.04 * np.sin(t * 2.1), -1.28 + 0.03 * np.cos(t * 1.7))
    _poly(canvas, [P(0.05, -1.10), P(0.26, -1.16), tip], HAIR)

    # cejas
    for sx, blink, brow_out in ((-1, s.blink_r, s.brow_up), (1, s.blink_l, s.brow_up)):
        inner = P(sx * 0.17, -0.38 + 0.10 * s.brow_down - 0.05 * s.brow_in)
        outer = P(sx * 0.55, -0.45 - 0.10 * brow_out + 0.05 * s.brow_down)
        ctrl = P(sx * 0.36, -0.52 - 0.06 * brow_out)
        _poly(canvas, _qbezier(inner, ctrl, outer), INK_A, fill=False, thickness=max(3, int(0.05 * R)))

    # ojos
    for sx, blink, wide in ((-1, s.blink_r, s.wide), (1, s.blink_l, s.wide)):
        ec = np.array(P(sx * 0.36, -0.13))
        ew, eh = 0.25 * R, 0.15 * R * (1 - 0.88 * float(np.clip(blink, 0, 1))) * (1 + 0.30 * wide)
        if blink > 0.62:
            cv2.ellipse(canvas, tuple(ec), (int(ew), max(2, int(0.03 * R))), roll_deg,
                        0, 180, INK_A, max(2, int(0.035 * R)), cv2.LINE_AA)
        else:
            cv2.ellipse(canvas, tuple(ec), (int(ew), max(3, int(eh))), roll_deg,
                        0, 360, WHITE, -1, cv2.LINE_AA)
            cv2.ellipse(canvas, tuple(ec), (int(ew), max(3, int(eh))), roll_deg,
                        0, 360, INK_A, 2, cv2.LINE_AA)
            off = np.array([np.cos(ang), np.sin(ang)]) * s.gaze_x * 0.075 * R
            off += np.array([-np.sin(ang), np.cos(ang)]) * s.gaze_y * 0.055 * R
            ic = tuple(np.int32(ec + off))
            cv2.circle(canvas, ic, max(3, int(0.075 * R)), IRIS, -1, cv2.LINE_AA)
            cv2.circle(canvas, ic, max(2, int(0.036 * R)), (30, 26, 34), -1, cv2.LINE_AA)
            hl = tuple(np.int32(ec + off + np.array([-0.025 * R, -0.025 * R])))
            cv2.circle(canvas, hl, max(1, int(0.018 * R)), WHITE, -1, cv2.LINE_AA)
            # párpado superior según parpadeo parcial
            if 0.05 < blink <= 0.62:
                lid = int(ec[1] - eh + 2 * eh * blink)
                cv2.line(canvas, (int(ec[0] - ew), lid), (int(ec[0] + ew), lid), SKIN,
                         max(2, int(0.03 * R)), cv2.LINE_AA)

    # nariz
    _poly(canvas, _qbezier(P(-0.05, 0.10), P(0.0, 0.24), P(0.09, 0.14)), INK_A,
          fill=False, thickness=2)

    # boca
    hw = 0.30 * (1 - 0.32 * s.pucker)
    lift = 0.11 * s.smile
    cy_m = 0.52 + 0.02 * s.jaw
    upper = _qbezier(P(-hw, cy_m - lift), P(0, cy_m - 0.07 - 0.06 * s.jaw), P(hw, cy_m - lift))
    lower = _qbezier(P(hw, cy_m - lift), P(0, cy_m + 0.03 + 0.30 * s.jaw + 0.03 * s.smile),
                     P(-hw, cy_m - lift))
    if s.pucker > 0.45:
        pc = P(0, cy_m + 0.01)
        cv2.ellipse(canvas, pc, (max(3, int(0.09 * R)), max(2, int(0.06 * R))),
                    roll_deg, 0, 360, LIP, -1, cv2.LINE_AA)
    elif s.jaw > 0.06:
        _poly(canvas, list(upper) + list(lower[::-1]), (74, 66, 96))
        if s.jaw > 0.18:
            teeth = [P(-hw * 0.8, cy_m - 0.03), P(hw * 0.8, cy_m - 0.03),
                     P(hw * 0.8, cy_m + 0.02), P(-hw * 0.8, cy_m + 0.02)]
            _poly(canvas, teeth, WHITE)
        if s.tongue > 0.25:
            cv2.ellipse(canvas, P(0, cy_m + 0.16 + 0.06 * s.tongue),
                        (int(0.15 * R), int(0.07 * R)), roll_deg, 0, 360,
                        (120, 120, 235), -1, cv2.LINE_AA)
        _poly(canvas, lower, LIP, fill=False, thickness=max(2, int(0.028 * R)))
        _poly(canvas, upper, LIP, fill=False, thickness=max(2, int(0.028 * R)))
    else:
        mouth = np.concatenate([upper, lower[::-1]])
        _poly(canvas, mouth, LIP, fill=False, thickness=max(3, int(0.045 * R)))

    # mejillas
    if s.smile > 0.28:
        a = float(np.clip((s.smile - 0.28) / 0.5, 0, 0.55))
        overlay = canvas.copy()
        for sx in (-1, 1):
            cv2.circle(overlay, P(sx * 0.55, 0.28), int(0.14 * R), (120, 120, 240), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, a * 0.5, canvas, 1 - a * 0.5, 0, canvas)

    # accesorios / metáforas
    if state == "surprise":
        apex = P(0, -1.62)
        _poly(canvas, [P(-0.34, -1.10), P(0.34, -1.10), apex], (66, 194, 244))
        cv2.circle(canvas, P(0, -1.66), max(3, int(0.07 * R)), (86, 106, 240), -1, cv2.LINE_AA)
    if state == "smile":
        for k in range(3):
            _sparkle(canvas, P(-0.95 + 0.3 * k, -0.75 + 0.10 * ((k + int(t * 3)) % 2)),
                     0.07 * R, (120, 230, 250))
    if state == "kiss":
        for k in range(3):
            _heart_shape(canvas, P(0.55 + 0.18 * ((k + int(t * 2)) % 3) - 0.2,
                                   -0.55 - 0.12 * k), int(0.07 * R), (140, 120, 240))
    if state == "angry":
        for k in range(3):
            cv2.circle(canvas, P(-0.35 + 0.35 * k, -1.15 - 0.05 * ((k + int(t * 4)) % 2)),
                       int(0.05 * R), (180, 190, 205), -1, cv2.LINE_AA)
    if state == "wink":
        _sparkle(canvas, P(0.62, -0.20), 0.10 * R, (120, 230, 250))
    return state


def draw_avatar_scene(canvas, x1, y1, x2, y2, s: FaceSignals, t=0.0):
    """Fondo degradado + halo + avatar, dentro del rectángulo indicado."""
    state = avatar_state(s)
    c1, c2 = AVATAR_BG[state]
    _paint_panel(canvas, x1, y1, x2, y2, c1, c2)
    ox, oy = (x1 + x2) // 2, y1 + int(0.56 * (y2 - y1))
    add_aura(canvas, (ox, oy), int(0.52 * (y2 - y1)), bgr(EMO_COLOR.get(
        {"smile": "happy", "angry": "angry", "surprise": "surprise",
         "kiss": "disgust", "wink": "happy"}.get(state, "neutral"), "#7d8ca3")), 0.30)
    draw_careto(canvas, s, ox, oy, R=int(0.235 * (y2 - y1)), t=t, state=state)
    return state


print("✅ Avatar de Careto Vivo definido")
