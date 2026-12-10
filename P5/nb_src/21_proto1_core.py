# ══════════════════════════════════════════════════════════════════════════
#  4.1 · MOTOR DEL PROTOTIPO 1
#  Estabilizador temporal · sistema de partículas · HUD · accesorios
# ══════════════════════════════════════════════════════════════════════════
from dataclasses import dataclass, field


# ── Paneles redondeados con transparencia ────────────────────────────────
def rounded_panel(img, x1, y1, x2, y2, color=(12, 18, 30), alpha=0.68, r=14):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
    for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def add_aura(img, center, radius, color, strength=0.5):
    r = max(10, int(radius))
    sprite = cv2.resize(_AURA, (2 * r, 2 * r))
    H, W = img.shape[:2]
    x1, y1 = max(0, center[0] - r), max(0, center[1] - r)
    x2, y2 = min(W, center[0] + r), min(H, center[1] + r)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - (center[0] - r), y1 - (center[1] - r)
    m = sprite[sy1:sy1 + (y2 - y1), sx1:sx1 + (x2 - x1), None] * strength
    roi = img[y1:y2, x1:x2].astype(np.float32)
    col = np.array(color, dtype=np.float32)[None, None, :]
    img[y1:y2, x1:x2] = (roi * (1 - m) + col * m).astype(np.uint8)


def _radial(size=256, power=2.2):
    ax = np.arange(size) - size / 2 + 0.5
    d = np.sqrt(ax[None, :] ** 2 + ax[:, None] ** 2) / (size / 2)
    return (np.clip(1 - d, 0, 1) ** power).astype(np.float32)


_AURA = _radial()
_VIGNETTES: dict[tuple[int, int], np.ndarray] = {}


def add_vignette(img, color, strength=0.42):
    H, W = img.shape[:2]
    key = (H, W)
    if key not in _VIGNETTES:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        _VIGNETTES[key] = (np.clip((d - 0.55) / 0.55, 0, 1) ** 1.3).astype(np.float32)
    mask = _VIGNETTES[key][..., None] * strength
    col = np.array(color, dtype=np.float32)[None, None, :]
    img[:] = (img.astype(np.float32) * (1 - mask) + col * mask).astype(np.uint8)


# ── Estabilizador temporal ────────────────────────────────────────────────
class EmotionStabilizer:
    """EMA de probabilidades + histéresis para evitar parpadeos."""

    def __init__(self, alpha=0.35, min_conf=0.28, margin=0.05, patience=3):
        self.alpha, self.min_conf = alpha, min_conf
        self.margin, self.patience = margin, patience
        self.ema = None
        self.label = None
        self.candidate, self.count = None, 0

    def reset(self):
        self.ema, self.label, self.candidate, self.count = None, None, None, 0

    def update(self, probs):
        probs = np.asarray(probs, dtype=np.float32)
        self.ema = probs.copy() if self.ema is None else self.alpha * probs + (1 - self.alpha) * self.ema
        top = int(self.ema.argmax())
        if self.label is None:
            if self.ema[top] >= self.min_conf:
                self.label = top
        elif top == self.label:
            self.candidate, self.count = None, 0
        else:
            if top == self.candidate:
                self.count += 1
            else:
                self.candidate, self.count = top, 1
            if self.count >= self.patience and self.ema[top] > self.ema[self.label] + self.margin:
                self.label = top
                self.candidate, self.count = None, 0
        conf = float(self.ema.max())
        low = (self.label is None) or (conf < self.min_conf)
        return self.label, self.ema, conf, low


# ── Partículas ────────────────────────────────────────────────────────────
class Particles:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.items = []

    def spawn(self, kind, face, n=3, H=480, W=640):
        x1, y1, x2, y2 = face.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        for _ in range(n):
            if kind == "confetti":
                p = dict(kind="conf", x=self.rng.uniform(0, W), y=self.rng.uniform(-20, 0),
                         vx=self.rng.uniform(-1.2, 1.2), vy=self.rng.uniform(2.2, 4.8),
                         life=1.0, decay=0.008, size=self.rng.uniform(3, 6),
                         color=tuple(int(c) for c in self.rng.choice(
                             [(52, 104, 255), (94, 197, 34), (66, 194, 244), (147, 112, 219), (50, 205, 154)], 1)[0]))
            elif kind == "rain":
                p = dict(kind="rain", x=self.rng.uniform(0, W), y=self.rng.uniform(-40, 0),
                         vx=-0.6, vy=self.rng.uniform(9, 15), life=1.0, decay=0.0,
                         size=self.rng.uniform(7, 14), color=(172, 124, 63))
            elif kind == "hearts":
                p = dict(kind="heart", x=cx + self.rng.uniform(-0.5, 0.5) * (x2 - x1),
                         y=cy + self.rng.uniform(0.1, 0.4) * (y2 - y1),
                         vx=self.rng.uniform(-0.8, 0.8), vy=self.rng.uniform(-2.2, -1.2),
                         life=1.0, decay=0.012, size=self.rng.uniform(7, 13), color=(135, 105, 240))
            elif kind == "steam":
                p = dict(kind="steam", x=x1 + self.rng.uniform(0.05, 0.35) * (x2 - x1) if self.rng.random() < 0.5
                         else x2 - self.rng.uniform(0.05, 0.35) * (x2 - x1),
                         y=y1 + self.rng.uniform(0.0, 0.2) * (y2 - y1),
                         vx=self.rng.uniform(-0.7, 0.7), vy=self.rng.uniform(-1.8, -0.9),
                         life=1.0, decay=0.014, size=self.rng.uniform(8, 15), color=(200, 210, 225))
            elif kind == "sparks":
                ang = self.rng.uniform(0, 2 * np.pi)
                sp = self.rng.uniform(1.5, 4.0)
                p = dict(kind="spark", x=cx, y=cy, vx=np.cos(ang) * sp, vy=np.sin(ang) * sp,
                         life=1.0, decay=0.02, size=self.rng.uniform(3, 7), color=(120, 210, 255))
            elif kind == "bubbles":
                p = dict(kind="bubble", x=cx + self.rng.uniform(-0.25, 0.25) * (x2 - x1),
                         y=cy + self.rng.uniform(0.0, 0.3) * (y2 - y1),
                         vx=self.rng.uniform(-0.4, 0.4), vy=self.rng.uniform(-1.2, -0.5),
                         life=1.0, decay=0.008, size=self.rng.uniform(5, 11), color=(80, 190, 90))
            else:  # dust
                p = dict(kind="dust", x=self.rng.uniform(0, W), y=self.rng.uniform(0, 480),
                         vx=self.rng.uniform(-0.25, 0.25), vy=self.rng.uniform(-0.35, -0.1),
                         life=1.0, decay=0.004, size=self.rng.uniform(1.5, 3.2), color=(190, 195, 205))
            if "x" in p:
                p["max_life"] = p["life"]
                self.items.append(p)

    def update(self, H, W, gravity=0.03):
        alive = []
        for p in self.items:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += gravity if p["kind"] in ("conf", "rain", "spark") else 0
            p["life"] -= p["decay"]
            if p["life"] > 0 and p["y"] < H + 30 and p["x"] > -30 and p["x"] < W + 30:
                alive.append(p)
        self.items = alive[-240:]

    def draw(self, img):
        H, W = img.shape[:2]
        for p in self.items:
            a = max(0.0, p["life"])
            col = tuple(int(c * (0.45 + 0.55 * a)) for c in p["color"])
            x, y, s = int(p["x"]), int(p["y"]), p["size"]
            if p["kind"] == "rain":
                cv2.line(img, (x, y), (x - 2, int(y + s)), col, 1, cv2.LINE_AA)
            elif p["kind"] == "heart":
                _heart(img, (x, y), int(s), col)
            elif p["kind"] == "steam":
                cv2.circle(img, (x, y), int(s), col, -1, cv2.LINE_AA)
            elif p["kind"] == "spark":
                _star(img, (x, y), int(s), col)
            elif p["kind"] == "bubble":
                cv2.circle(img, (x, y), int(s), col, 1, cv2.LINE_AA)
            else:
                cv2.circle(img, (x, y), max(1, int(s)), col, -1, cv2.LINE_AA)


def _heart(img, c, size, color):
    x, y = c
    r = max(2, size // 2)
    cv2.circle(img, (x - r // 2, y - r // 3), r // 2 + 1, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + r // 2, y - r // 3), r // 2 + 1, color, -1, cv2.LINE_AA)
    pts = np.array([[x - r, y - r // 4], [x + r, y - r // 4], [x, y + r]], np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def _star(img, c, r, color):
    pts = []
    for i in range(10):
        ang = -np.pi / 2 + i * np.pi / 5
        rad = r if i % 2 == 0 else r * 0.42
        pts.append((int(c[0] + rad * np.cos(ang)), int(c[1] + rad * np.sin(ang))))
    cv2.fillPoly(img, [np.array(pts, np.int32)], color, cv2.LINE_AA)


def _careto(img, center, radius, emotion):
    """Carita vectorial que resume la emoción (sin depender de fuentes emoji)."""
    x, y = center
    col = bgr(EMO_COLOR[emotion])
    dark = (28, 30, 38)
    cv2.circle(img, (x, y), radius, col, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), radius, (255, 255, 255), 2, cv2.LINE_AA)
    ex, ey = radius * 0.38, radius * 0.18
    lw = max(1, radius // 10)
    if emotion == "happy":
        cv2.ellipse(img, (x - int(ex), y - int(ey)), (lw + 1, lw + 3), 0, 180, 360, dark, lw + 1, cv2.LINE_AA)
        cv2.ellipse(img, (x + int(ex), y - int(ey)), (lw + 1, lw + 3), 0, 180, 360, dark, lw + 1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y + int(radius * 0.12)), (int(radius * 0.42), int(radius * 0.28)), 0, 10, 170, dark, lw + 1, cv2.LINE_AA)
    elif emotion == "sad":
        cv2.circle(img, (x - int(ex), y - int(ey)), lw, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x + int(ex), y - int(ey)), lw, dark, -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y + int(radius * 0.45)), (int(radius * 0.34), int(radius * 0.20)), 0, 200, 340, dark, lw + 1, cv2.LINE_AA)
    elif emotion == "angry":
        cv2.line(img, (x - int(ex * 1.4), y - int(ey * 1.8)), (x - int(ex * 0.5), y - int(ey * 0.9)), dark, lw, cv2.LINE_AA)
        cv2.line(img, (x + int(ex * 1.4), y - int(ey * 1.8)), (x + int(ex * 0.5), y - int(ey * 0.9)), dark, lw, cv2.LINE_AA)
        cv2.circle(img, (x - int(ex), y + int(ey * 0.4)), lw, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x + int(ex), y + int(ey * 0.4)), lw, dark, -1, cv2.LINE_AA)
        cv2.line(img, (x - int(radius * 0.3), y + int(radius * 0.5)), (x + int(radius * 0.3), y + int(radius * 0.5)), dark, lw + 1, cv2.LINE_AA)
    elif emotion == "surprise":
        cv2.circle(img, (x - int(ex), y - int(ey)), lw + 1, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x + int(ex), y - int(ey)), lw + 1, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y + int(radius * 0.42)), int(radius * 0.16), dark, -1, cv2.LINE_AA)
    elif emotion == "fear":
        cv2.circle(img, (x - int(ex), y - int(ey)), lw + 2, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x + int(ex), y - int(ey)), lw + 2, dark, -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y + int(radius * 0.48)), (int(radius * 0.18), int(radius * 0.26)), 0, 0, 360, dark, lw, cv2.LINE_AA)
    elif emotion == "disgust":
        cv2.line(img, (x - int(ex * 1.6), y - int(ey)), (x - int(ex * 0.3), y - int(ey)), dark, lw, cv2.LINE_AA)
        cv2.line(img, (x + int(ex * 1.6), y - int(ey)), (x + int(ex * 0.3), y - int(ey)), dark, lw, cv2.LINE_AA)
        cv2.ellipse(img, (x, y + int(radius * 0.32)), (int(radius * 0.30), int(radius * 0.18)), 0, 0, 180, dark, lw + 1, cv2.LINE_AA)
        cv2.line(img, (x, y + int(radius * 0.12)), (x, y + int(radius * 0.26)), dark, lw, cv2.LINE_AA)
    else:
        cv2.circle(img, (x - int(ex), y - int(ey)), lw, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x + int(ex), y - int(ey)), lw, dark, -1, cv2.LINE_AA)
        cv2.line(img, (x - int(radius * 0.25), y + int(radius * 0.42)), (x + int(radius * 0.25), y + int(radius * 0.42)), dark, lw + 1, cv2.LINE_AA)


# ── Accesorios anclados a landmarks ───────────────────────────────────────
def _sunglasses(img, face):
    a, b = _eye_centers(face)
    if a is None:
        return
    ang = float(np.degrees(np.arctan2(*(b - a)[::-1])))
    d = float(np.linalg.norm(b - a))
    rad = int(0.40 * d)
    dark, shine = (22, 24, 30), (90, 120, 140)
    for c in (a, b):
        cv2.ellipse(img, tuple(np.int32(c)), (rad, int(rad * 0.68)), ang, 0, 360, dark, -1, cv2.LINE_AA)
        cv2.ellipse(img, tuple(np.int32(c)), (rad, int(rad * 0.68)), ang, 200, 250, shine, 2, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), dark, max(2, rad // 4), cv2.LINE_AA)


def _storm(img, face, lightning=False, rain=False):
    x1, y1, x2, y2 = face.box
    cx = (x1 + x2) // 2
    w = x2 - x1
    cy = y1 - int(0.18 * (y2 - y1))
    col = (70, 74, 86)
    for dx, dy, rx, ry in [(-0.22, 0.02, 0.24, 0.10), (0.0, -0.05, 0.30, 0.13),
                           (0.22, 0.02, 0.22, 0.10), (0.0, 0.06, 0.36, 0.10)]:
        cv2.ellipse(img, (int(cx + dx * w), int(cy + dy * w)), (int(rx * w), int(ry * w)),
                    0, 0, 360, col, -1, cv2.LINE_AA)
    if rain:
        for k in range(3):
            xx = int(cx + (k - 1) * 0.22 * w)
            cv2.line(img, (xx, cy + int(0.10 * w)), (xx - 4, cy + int(0.22 * w)), (172, 124, 63), 2, cv2.LINE_AA)
    if lightning:
        pts = np.array([[cx, cy + int(0.10 * w)], [cx - int(0.05 * w), cy + int(0.22 * w)],
                        [cx + int(0.01 * w), cy + int(0.22 * w)], [cx - int(0.04 * w), cy + int(0.36 * w)],
                        [cx + int(0.07 * w), cy + int(0.19 * w)], [cx + int(0.01 * w), cy + int(0.19 * w)]], np.int32)
        cv2.fillPoly(img, [pts], (66, 214, 244), cv2.LINE_AA)


def _exclamation(img, face):
    x1, y1, x2, y2 = face.box
    cx = (x1 + x2) // 2
    cy = y1 - int(0.20 * (y2 - y1))
    r = max(6, int(0.05 * (x2 - x1)))
    for t, c in [(r + 6, (255, 255, 255)), (r, (86, 106, 240))]:
        cv2.line(img, (cx, cy), (cx, cy + int(1.6 * r)), c, t // 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy + int(2.4 * r)), t // 2, c, -1, cv2.LINE_AA)


def _tear(img, face):
    if face.landmarks is None:
        return
    p = face.landmarks[145].astype(int)
    t = max(4, int(0.03 * (face.box[2] - face.box[0])))
    pts = np.array([[p[0], p[1]], [p[0] - t // 2, p[1] + t], [p[0], p[1] + int(1.8 * t)],
                    [p[0] + t // 2, p[1] + t]], np.int32)
    cv2.fillPoly(img, [pts], (195, 120, 60), cv2.LINE_AA)
    cv2.circle(img, (p[0], p[1] + t), max(2, t // 3), (230, 180, 130), -1, cv2.LINE_AA)


def _stink(img, face):
    if face.landmarks is None:
        return
    p = face.landmarks[1].astype(int)
    for k in range(3):
        pts = []
        for j in range(14):
            x = p[0] + (k - 1) * 10 + int(5 * np.sin(j / 2.0 + k))
            y = p[1] - j * 4
            pts.append((x, y))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (80, 175, 80), 2, cv2.LINE_AA)


def _halo(img, face):
    x1, y1, x2, y2 = face.box
    cx, cy = (x1 + x2) // 2, y1 - int(0.08 * (y2 - y1))
    cv2.ellipse(img, (cx, cy), (int(0.45 * (x2 - x1)), int(0.09 * (y2 - y1))),
                0, 0, 360, (150, 200, 245), 3, cv2.LINE_AA)


def _glitch(img, face, rng):
    x1, y1, x2, y2 = face.box
    h = y2 - y1
    for _ in range(4):
        yy = rng.integers(y1, y2 - 4)
        hh = rng.integers(2, max(3, h // 12))
        dx = rng.integers(-6, 7)
        band = img[yy:yy + hh, x1:x2].copy()
        img[yy:yy + hh, x1:x2] = np.roll(band, int(dx), axis=1)


def _frame_corners(img, box, color, L=22, t=2):
    x1, y1, x2, y2 = box
    L = max(10, min(L, (x2 - x1) // 4, (y2 - y1) // 4))
    for (x, y, sx, sy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (x, y), (x + sx * L, y), color, t, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + sy * L), color, t, cv2.LINE_AA)


print("✅ Motor del Prototipo 1 cargado")
