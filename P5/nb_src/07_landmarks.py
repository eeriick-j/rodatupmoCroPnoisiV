# ══════════════════════════════════════════════════════════════════════════
#  1.3 · LANDMARKS Y ALINEACIÓN  (la base geométrica de todo lo que viene)
# ══════════════════════════════════════════════════════════════════════════
def _rotate_keep_bounds(img, angle_deg, center):
    """Rota sin recortar y devuelve la imagen, la matriz afín y el nuevo tamaño."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nW / 2 - center[0]
    M[1, 2] += nH / 2 - center[1]
    out = cv2.warpAffine(img, M, (nW, nH), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    return out, M


def _apply_affine(points, M):
    return points @ M[:, :2].T + M[:, 2]


def _eye_centers(face: Face):
    """Devuelve (ojo_izquierdo, ojo_derecho) en coordenadas de imagen."""
    if face.landmarks is not None:
        pts = face.landmarks
        a = pts[[33, 133]].mean(axis=0)     # ojo derecho del sujeto
        b = pts[[362, 263]].mean(axis=0)    # ojo izquierdo del sujeto
    elif face.keypoints:
        kp = face.keypoints
        if "eye_0" in kp and "eye_1" in kp:
            a, b = np.array(kp["eye_0"]), np.array(kp["eye_1"])
        elif "left_eye" in kp and "right_eye" in kp:
            a, b = np.array(kp["left_eye"]), np.array(kp["right_eye"])
        else:
            return None, None
    else:
        return None, None
    if a[0] > b[0]:
        a, b = b, a
    return a, b


def align_face(img, face: Face, out_size=48, margin=0.16, return_debug=False):
    """Rota la cara para nivelar los ojos y recorta un cuadrado centrado en el rostro.

    Devuelve un dict con ``gray`` (out_size²), ``color`` (160²), ``angle`` y
    ``interocular``. Si no hay landmarks, usa los ojos de MTCNN/Haar; si tampoco,
    recorta la caja del detector.
    """
    a, b = _eye_centers(face)
    angle, interocular = 0.0, None
    if a is not None and b is not None:
        d = b - a
        interocular = float(np.linalg.norm(d))
        angle = float(np.degrees(np.arctan2(d[1], d[0])))
        mid = (a + b) / 2

    if face.landmarks is not None:
        rotated, M = _rotate_keep_bounds(img, angle, tuple(mid))
        pts = _apply_affine(face.landmarks, M)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1 + margin)
    else:
        rotated, M = _rotate_keep_bounds(img, angle, tuple(mid)) if a is not None else (img, None)
        x1, y1, x2, y2 = face.box
        if M is not None:
            corners = _apply_affine(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float), M)
            x1, y1 = corners.min(axis=0)
            x2, y2 = corners.max(axis=0)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1 + margin)

    half = side / 2
    X1, Y1, X2, Y2 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    crop = cv2.copyMakeBorder(rotated, 200, 200, 200, 200, cv2.BORDER_REFLECT)
    crop = crop[Y1 + 200:Y2 + 200, X1 + 200:X2 + 200]
    if crop.size == 0:
        crop = rotated
    color = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    gray48 = cv2.resize(gray, (out_size, out_size), interpolation=cv2.INTER_AREA)

    out = {"gray": gray48, "color": color, "angle": angle,
           "interocular": interocular, "side": side}
    return (out, (rotated, M, pts if face.landmarks is not None else None)) if return_debug else out


# ── Demostración: 478 puntos, contornos e iris ────────────────────────────
demo_img = _read_640(FACES / "face2.jpg")
with Landmarker("IMAGE") as lm:
    face = lm.detect(demo_img)[0]

mesh = demo_img.copy()
for p in face.landmarks.astype(int):
    cv2.circle(mesh, tuple(p), 1, (0, 255, 200), -1, cv2.LINE_AA)

contoured = draw_landmarks(demo_img, face.landmarks, color=(0, 255, 200), radius=1)
x1, y1, x2, y2 = face.box
cv2.rectangle(contoured, (x1, y1), (x2, y2), (0, 200, 255), 2, cv2.LINE_AA)
put_text(contoured, f"478 landmarks · 52 blendshapes", (12, 26), 0.6, (255, 255, 255), 1)
for label, idx, col in [("ojo", 33, (255, 180, 0)), ("ceja", 105, (0, 255, 255)),
                        ("nariz", 1, (255, 0, 255)), ("boca", 13, (0, 120, 255)),
                        ("mentón", 152, (0, 255, 0))]:
    p = face.landmarks[idx].astype(int)
    cv2.circle(contoured, tuple(p), 4, col, -1, cv2.LINE_AA)
    put_text(contoured, label, (p[0] + 6, p[1] - 6), 0.42, col, 1)

show_images([mesh, contoured], ["478 puntos del mesh", "Contornos + puntos clave"],
            cols=2, figsize=(13.5, 4.6))
save_fig(plt.gcf(), "02_landmarks_478.png")
plt.show()

top_shapes = sorted(face.blendshapes.items(), key=lambda kv: -kv[1])[:10]
print("Blendshapes más activos en face2.jpg:")
for k, v in top_shapes:
    print(f"   {k:<22} {v:.3f}")

# ── Alineación: de la foto/vídeo al parche de 48×48 que consume la CNN ────
samples, titles = [], []
for path, label in [(FACES / "face.jpg", "face.jpg"), (FACES / "face2.jpg", "face2.jpg"),
                    (FACES / "happy.jpg", "happy.jpg")]:
    im = imread(path)
    if im is None:
        continue
    f = detect_mediapipe(im)
    if not f:
        continue
    al = align_face(im, f[0])
    samples += [cv2.resize(im, (160, 160)), al["color"], al["gray"]]
    titles += [f"{label}\noriginal", f"alineada\n{np.abs(al['angle']):.1f}°", "entrada CNN\n48×48"]

show_images(samples, titles, cols=3, figsize=(11.5, 4.4), titlesize=9)
save_fig(plt.gcf(), "03_alineacion.png")
plt.show()

print("Alineación lista: el ojo izquierdo y el derecho quedan a la misma altura antes del recorte.")

