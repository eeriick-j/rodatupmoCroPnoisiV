# ══════════════════════════════════════════════════════════════════════════
#  4.4 · DEMO EN VÍDEO SIN CÁMARA  →  MP4 + GIF (≤ 30 s) + cronología
# ══════════════════════════════════════════════════════════════════════════
RAV_ES = {1: "neutro", 2: "calma", 3: "alegría", 4: "tristeza",
          5: "enfado", 6: "miedo", 7: "asco", 8: "sorpresa"}


def ravdess_index(root: Path | None = None) -> pd.DataFrame:
    root = root or (RAW / "ravdess" / "extracted")
    rows = []
    for p in sorted(root.glob("Actor_*/*.mp4")):
        parts = p.stem.split("-")
        if len(parts) < 7:
            continue
        rows.append({"path": p, "code": int(parts[2]),
                     "actor": int(parts[6]), "stem": p.stem})
    return pd.DataFrame(rows)


def pick_one_per_emotion(codes, actor=None) -> pd.DataFrame:
    idx = ravdess_index()
    if idx.empty:
        return idx
    if actor is not None and (idx["actor"] == actor).any():
        idx = idx[idx["actor"] == actor]
    pick = []
    for c in codes:
        sub = idx[idx["code"] == c].sort_values("stem")
        if not sub.empty:
            pick.append(sub.iloc[0])
    return pd.DataFrame(pick)


def iter_clip(path, seconds=6.5, target_fps=10, width=640):
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(native / target_fps)))
    n = int(seconds * target_fps)
    got, k = 0, 0
    while got < n:
        ok, frame = cap.read()
        if not ok:
            break
        if k % step == 0:
            h = int(frame.shape[0] * width / frame.shape[1])
            yield cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)
            got += 1
        k += 1
    cap.release()


def write_gif(frames_bgr, path: Path, fps=10, width=480):
    if not frames_bgr:
        return None
    h = int(frames_bgr[0].shape[0] * width / frames_bgr[0].shape[1])
    imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (width, h),
                                                    interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2RGB))
            for f in frames_bgr]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0, optimize=True)
    return path


def write_mp4(frames_bgr, path: Path, fps=10):
    """Escribe MP4 en una ruta temporal ASCII y lo mueve al destino final.

    ``cv2.VideoWriter`` tampoco admite rutas con acentos en Windows.
    """
    if not frames_bgr:
        return None
    h, w = frames_bgr[0].shape[:2]
    tmp = Path(tempfile.gettempdir()) / f"p5_{path.stem}.mp4"
    writer = None
    for codec in ("mp4v", "avc1", "MJPG"):
        candidate = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()
    if writer is None:
        print(f"⚠️  No se pudo abrir el codificador de vídeo para {path.name}")
        return None
    for f in frames_bgr:
        writer.write(f)
    writer.release()
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(path))
    return path


def plot_mood_timeline(log, segments, fps, path):
    t = np.arange(len(log)) / fps
    probs = np.array([e["probs"] for e in log])
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 5.4), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    ax.stackplot(t, probs.T, labels=[EMO_ES[e] for e in EMOTIONS],
                 colors=[EMO_COLOR[e] for e in EMOTIONS], alpha=0.92, linewidth=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("probabilidad estabilizada")
    ax.set_title("MoodMirror · cómo evoluciona la lectura del rostro")
    ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.5)
    ax.grid(False)

    ax = axes[1]
    for i, (name, t0, t1) in enumerate(segments):
        ax.axvspan(t0, t1, color=plt.cm.tab10(i % 10), alpha=0.10)
        ax.text((t0 + t1) / 2, 0.5, name, ha="center", va="center",
                fontsize=8.5, color=INK)
    labels = [e["label"] for e in log]
    for i, e in enumerate(EMOTIONS):
        ys = [1 if lab == i else 0 for lab in labels]
        ax.fill_between(t, 0, ys, step="mid", color=EMO_COLOR[e], alpha=0.75, linewidth=0)
    ax.set_yticks([])
    ax.set_xlabel("segundos")
    ax.set_title("Etiqueta mostrada por el estabilizador (histéresis)")
    ax.grid(False)
    fig.tight_layout()
    save_fig(fig, path)
    plt.show()
    return fig


def build_moodmirror_demo(codes=(3, 5, 4, 8), seconds=6.2, fps=None):
    fps = fps or CFG["demo_fps"]
    clips = pick_one_per_emotion(codes)
    if clips.empty:
        print("ℹ️  Sin RAVDESS: no se puede generar el vídeo de demostración.")
        return None

    mirror = MoodMirror(model, mode="VIDEO", seed=CFG["seed"])
    frames, log, segments, t_cursor, rows = [], [], [], 0.0, []
    try:
        for _, clip in clips.iterrows():
            mirror.state.smoother.reset()
            mirror.state.particles.items.clear()
            start = t_cursor
            clip_probs, clip_preds = [], []
            for frame in iter_clip(clip["path"], seconds=seconds, target_fps=fps):
                out, info = mirror.process(
                    frame,
                    caption=f"RAVDESS · {RAV_ES[clip['code']].upper()} · actor {clip['actor']:02d}",
                    timestamp_ms=int(1000 * t_cursor),
                )
                frames.append(out.copy())
                log.append({"probs": info["probs"], "label": None if info["label"] is None
                            else EMOTIONS.index(info["label"]), "conf": info["conf"]})
                clip_probs.append(info["probs"])
                if info["label"]:
                    clip_preds.append(info["label"])
                t_cursor += 1 / fps
            segments.append((RAV_ES[clip["code"]], start, t_cursor))
            mode = pd.Series(clip_preds).mode()
            rows.append({
                "Clip": clip["stem"],
                "Real": RAV_ES[clip["code"]],
                "Predicción dominante": EMO_ES[mode.iloc[0]] if not mode.empty else "—",
                "Confianza media": float(np.mean([max(p) for p in clip_probs])) if clip_probs else np.nan,
                "Frames": len(clip_probs),
            })
    finally:
        mirror.close()

    mp4 = DEMOS / "01_moodmirror.mp4"
    gif = DEMOS / "01_moodmirror.gif"
    write_mp4(frames, mp4, fps)
    write_gif(frames, gif, fps)
    h, w = frames[0].shape[:2]
    print(f"🎬 MP4  {mp4.relative_to(ROOT)}  ({len(frames) / fps:.1f} s, {w}×{h}, {fps} fps)")
    print(f"🖼  GIF  {gif.relative_to(ROOT)}  ({gif.stat().st_size / 1e6:.1f} MB)")

    plot_mood_timeline(log, segments, fps, "16_moodmirror_timeline.png")
    return pd.DataFrame(rows), mp4, gif


if (RAW / "ravdess" / "extracted").exists() and model is not None:
    demo1 = build_moodmirror_demo()
    if demo1 is not None:
        demo1_df, demo1_mp4, demo1_gif = demo1
        display(demo1_df.style.hide(axis="index").format({"Confianza media": "{:.3f}"}))
        demo1_df.to_csv(RESULTS / "demo_moodmirror.csv", index=False, encoding="utf-8")
        from IPython.display import Image as _IPImage
        display(_IPImage(filename=str(demo1_gif)))
else:
    print("ℹ️  Demo de vídeo omitida (faltan RAVDESS o el modelo).")
