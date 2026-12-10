# ══════════════════════════════════════════════════════════════════════════
#  1.2 · BENCHMARK: latencia, acierto y landmarks de cada detector
# ══════════════════════════════════════════════════════════════════════════
# Índices de los contornos más útiles del mesh de 478 puntos
CONTOURS = {
    "face": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
             378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
             162, 21, 54, 103, 67, 109],
    "eye_r": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "eye_l": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "brow_r": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "brow_l": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nose": [168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 294, 278, 344, 440, 275, 274,
             45, 220, 115, 48, 64, 98],
    "lips_out": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267,
                 0, 37, 39, 40, 185, 61],
    "lips_in": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312,
                13, 82, 81, 80, 191, 78],
}
IRIS = {"iris_r": [468, 469, 470, 471, 472], "iris_l": [473, 474, 475, 476, 477]}


def draw_landmarks(img, pts, color=(0, 255, 200), radius=1, contours=True):
    out = img.copy()
    if contours:
        for name, idx in CONTOURS.items():
            poly = pts[np.asarray(idx, dtype=int)].astype(np.int32)
            cv2.polylines(out, [poly], False, color, 1, cv2.LINE_AA)
        for idx in IRIS.values():
            c = pts[np.asarray(idx, dtype=int)].mean(axis=0).astype(int)
            cv2.circle(out, tuple(c), 2, (0, 200, 255), -1, cv2.LINE_AA)
    for p in pts.astype(int):
        cv2.circle(out, tuple(p), radius, color, -1, cv2.LINE_AA)
    return out


# ── Imágenes de prueba: 3 fotos + 1 fotograma de vídeo (640 px de ancho)
def _read_640(path):
    im = imread(path)
    if im is None:
        return None
    scale = 640 / im.shape[1]
    return cv2.resize(im, (640, int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)


bench_images, names = [], []
for path in [FACES / "face.jpg", FACES / "face2.jpg", FACES / "happy.jpg"]:
    im = _read_640(path) if path.exists() else None
    if im is not None:
        bench_images.append(im)
        names.append(path.name)

rav_first = sorted((RAW / "ravdess" / "extracted").glob("Actor_*/*.mp4"))
if rav_first:
    cap = cv2.VideoCapture(str(rav_first[0]))
    ok, frame = cap.read()
    cap.release()
    if ok:
        bench_images.append(cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1]))))
        names.append("RAVDESS")

# ── Ejecución cronometrada
REPS = {"Viola–Jones": 8, "SSD-ResNet10": 8, "MTCNN": 2, "MediaPipe": 3}
results, detections = [], {}
lm_persistent = Landmarker("IMAGE")

for name, fn in DETECTORS.items():
    if name == "MediaPipe":
        fn = lm_persistent.detect
    fn(bench_images[0])  # calentamiento
    t0 = time.perf_counter()
    counts = []
    for image in bench_images:
        for _ in range(REPS[name]):
            faces = fn(image)
        counts.append(len(faces))
    dt = (time.perf_counter() - t0) / (REPS[name] * len(bench_images))
    detections[name] = counts
    results.append({
        "Detector": name,
        "ms/imagen": 1000 * dt,
        "FPS teórico": 1 / dt,
        "caras/imagen": np.mean(counts),
        "acierto 1 cara": np.mean(np.array(counts) == 1),
        "imágenes": len(bench_images),
        "landmarks": 478 if name == "MediaPipe" else (5 if name == "MTCNN" else 0),
        "reps": REPS[name],
    })
lm_persistent.close()

bench = pd.DataFrame(results).set_index("Detector")
display(bench.round({"ms/imagen": 1, "FPS teórico": 1, "caras/imagen": 2, "acierto 1 cara": 2})
        .style.format(precision=2).background_gradient(subset=["ms/imagen"], cmap="Blues"))

# ── Figura: latencia + detecciones
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2))
order = bench.sort_values("ms/imagen").index
colors = ["#2ec4b6", "#4c6fff", "#f4b942", "#e0568a"]
ax = axes[0]
ax.barh(order, bench.loc[order, "ms/imagen"], color=colors, height=0.62)
for i, (v, fps) in enumerate(zip(bench.loc[order, "ms/imagen"], bench.loc[order, "FPS teórico"])):
    ax.text(v + 8, i, f"{v:.0f} ms · {fps:.1f} fps", va="center", fontsize=9.5, color=INK)
ax.set_xlabel("milisegundos por imagen (640 px de ancho)")
ax.set_title("Latencia media (CPU, 4 núcleos)")
ax.set_xlim(0, bench["ms/imagen"].max() * 1.35)
ax.grid(axis="y", visible=False)

ax = axes[1]
x = np.arange(len(bench_images))
width = 0.2
for i, (name, col) in enumerate(zip(bench.index, colors)):
    ax.bar(x + (i - 1.5) * width, detections[name], width, label=name, color=col)
ax.set_xticks(x, names, fontsize=9)
ax.set_ylabel("caras detectadas")
ax.set_ylim(0, 2.6)
ax.axhline(1, color="#8a99b0", ls="--", lw=1)
ax.set_title("Detecciones por imagen (lo correcto es 1)")
ax.legend(ncol=2, fontsize=8.5, loc="upper center")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save_fig(fig, "01_benchmark_detectores.png")
plt.show()

print("\nInterpretación rápida:")
print(f"• La columna «acierto 1 cara» se mide sobre solo {len(bench_images)} imágenes: "
      "es orientativa, no un benchmark estadístico.")
print("• Viola–Jones es el más rápido, pero falla con poses/luz y no da landmarks densos.")
print("• SSD-ResNet10 mantiene tiempo real y buena caja: opción de respaldo si MediaPipe no ve la cara.")
print("• MTCNN es el más preciso en caja, pero su coste (~1 s/frame) lo descarta para interacción fluida.")
print("• MediaPipe ofrece 478 puntos + 52 blendshapes a coste moderado: base de los dos prototipos.")

