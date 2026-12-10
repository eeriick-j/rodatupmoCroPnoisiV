# ══════════════════════════════════════════════════════════════════════════
#  6 · ⚡ COSTE COMPUTACIONAL: ¿es viable en tiempo real?
# ══════════════════════════════════════════════════════════════════════════
sample = Xva[:64, ..., None].astype("float32") / 255.0

# calentamiento
_ = model(sample[:8], training=False)
lm_bench = Landmarker("IMAGE")
bench_frame = cv2.resize(_read_640(FACES / "face2.jpg") if (FACES / "face2.jpg").exists()
                         else np.zeros((360, 640, 3), np.uint8), (640, 360))
_ = lm_bench.detect(bench_frame)


def timeit(fn, n=12, warmup=2):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


t_cnn1 = timeit(lambda: model(sample[:1], training=False), n=40)
t_cnn_batch = timeit(lambda: model(sample, training=False), n=6) / len(sample)
t_mp = timeit(lambda: lm_bench.detect(bench_frame), n=10)
t_render = timeit(lambda: render_caretovivo(bench_frame, None, FaceSignals(valid=False)), n=10)

# extremo a extremo sobre fotogramas reales
demo_clip = pick_one_per_emotion((3,))
frames_e2e = list(iter_clip(demo_clip.iloc[0]["path"], seconds=2.0, target_fps=10)) if not demo_clip.empty else []
t_e2e_mood = np.nan
if frames_e2e:
    mm = MoodMirror(model, mode="VIDEO")
    try:
        mm.process(frames_e2e[0], timestamp_ms=0)
        t0 = time.perf_counter()
        for k, f in enumerate(frames_e2e):
            mm.process(f, timestamp_ms=int(1000 * k / 10))
        t_e2e_mood = (time.perf_counter() - t0) / len(frames_e2e) * 1000
    finally:
        mm.close()

t_e2e_careto = np.nan
if frames_e2e:
    cv = CaretoVivo(mode="VIDEO")
    try:
        cv.process(frames_e2e[0], timestamp_ms=0)
        t0 = time.perf_counter()
        for k, f in enumerate(frames_e2e):
            cv.process(f, timestamp_ms=int(1000 * k / 10))
        t_e2e_careto = (time.perf_counter() - t0) / len(frames_e2e) * 1000
    finally:
        cv.close()
lm_bench.close()

lat = pd.DataFrame([
    {"Componente": "CNN emociones · 1 imagen", "ms": t_cnn1, "nota": "llamada directa al modelo"},
    {"Componente": "CNN emociones · por imagen en lote 64", "ms": t_cnn_batch, "nota": "mejor uso de CPU"},
    {"Componente": "MediaPipe · 478 landmarks + 52 blendshapes", "ms": t_mp, "nota": "640×360"},
    {"Componente": "Render de un prototipo", "ms": t_render, "nota": "dibujo vectorial"},
    {"Componente": "MoodMirror extremo a extremo", "ms": t_e2e_mood, "nota": "detección + CNN + render"},
    {"Componente": "Careto Vivo extremo a extremo", "ms": t_e2e_careto, "nota": "detección + avatar"},
]).dropna(subset=["ms"])
lat["FPS equivalente"] = 1000 / lat["ms"]
display(lat.style.hide(axis="index").format({"ms": "{:.1f}", "FPS equivalente": "{:.1f}"}))
lat.to_csv(RESULTS / "latencia.csv", index=False, encoding="utf-8")
save_json("latencia.json", lat.to_dict(orient="records"))

fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
names = lat["Componente"].str.replace(" · ", "\n", regex=False)
colors = ["#4c6fff", "#6c5ce7", "#2ec4b6", "#f4b942", "#e0568a", "#e4572e"][:len(lat)]
bars = ax.barh(names[::-1], lat["ms"][::-1], color=colors[::-1], height=0.62)
for b, v in zip(bars, lat["ms"][::-1]):
    ax.text(v + 2, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=9, color=INK)
ax.set_xlabel("milisegundos")
ax.set_title("Coste por fotograma (CPU, 4 núcleos físicos)")
ax.grid(axis="y", visible=False)

ax = axes[1]
proto = lat[lat["Componente"].str.contains("extremo a extremo")]
if len(proto):
    ax.barh(proto["Componente"].str.replace(" extremo a extremo", ""), proto["FPS equivalente"],
            color=["#e0568a", "#4c6fff"], height=0.5)
    for i, (v, ms) in enumerate(zip(proto["FPS equivalente"], proto["ms"])):
        ax.text(v + 0.4, i, f"{v:.1f} fps · {ms:.0f} ms", va="center", fontsize=9.5, color=INK)
    ax.axvline(10, color="#8a99b0", ls="--", lw=1)
    ax.text(10.2, -0.55, "10 fps (objetivo demo)", fontsize=8, color="#6b7a90")
    ax.set_xlim(0, max(proto["FPS equivalente"].max() * 1.45, 14))
    ax.set_xlabel("fotogramas por segundo")
    ax.set_title("¿Tiempo real?")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "19_latencia.png")
plt.show()

print(f"MediaPipe: {t_mp:.1f} ms/fotograma · CNN: {t_cnn1:.1f} ms/imagen")
if frames_e2e:
    print(f"MoodMirror: {1000 / t_e2e_mood:.1f} fps · Careto Vivo: {1000 / t_e2e_careto:.1f} fps")
    print("Con 10 fps de demo hay margen; el cuello de botella es MediaPipe, no la CNN.")
else:
    print("ℹ️  Sin RAVDESS no se mide el coste extremo a extremo; el resto sí está medido.")
