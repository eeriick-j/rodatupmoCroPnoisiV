# ══════════════════════════════════════════════════════════════════════════
#  5.3 · GALERÍA DE ESTADOS (sin vídeo) Y DEMO EN VÍDEO → MP4 + GIF
# ══════════════════════════════════════════════════════════════════════════
PRESETS = [
    ("neutral", FaceSignals(blink_l=0.05, blink_r=0.05, valid=True)),
    ("sonrisa", FaceSignals(smile=0.88, brow_up=0.25, valid=True)),
    ("sorpresa", FaceSignals(jaw=0.72, brow_up=0.85, brow_in=0.65, wide=0.75, valid=True)),
    ("enfado", FaceSignals(brow_down=0.85, jaw=0.08, squint=0.4, valid=True)),
    ("guiño", FaceSignals(blink_l=0.95, blink_r=0.05, smile=0.45, valid=True)),
    ("beso", FaceSignals(pucker=0.85, smile=0.15, valid=True)),
]

tiles = []
for name, sig in PRESETS:
    tile = np.zeros((380, 330, 3), np.uint8)
    draw_avatar_scene(tile, 0, 0, 330, 380, sig, t=0.4)
    put_text(tile, name.upper(), (18, 32), 0.52, (240, 244, 252), 1)
    tiles.append(tile)
show_images(tiles, [n for n, _ in PRESETS], cols=6, figsize=(16, 3.6), titlesize=9)
save_fig(plt.gcf(), "17_careto_estados.png")
plt.show()

print("Cada estado se alcanza con umbrales sobre blendshapes reales; aquí se han fabricado")
print("las señales a mano para inspeccionar el dibujo sin depender de la cámara.")


def build_caretovivo_demo(codes=(3, 8, 5), seconds=7.8, fps=None):
    fps = fps or CFG["demo_fps"]
    clips = pick_one_per_emotion(codes)
    if clips.empty:
        print("ℹ️  Sin RAVDESS: no se puede generar el vídeo de Careto Vivo.")
        return None

    app = CaretoVivo(mode="VIDEO")
    frames, log, segments, t_cursor, rows = [], [], [], 0.0, []
    try:
        for _, clip in clips.iterrows():
            start = t_cursor
            stats = []
            for frame in iter_clip(clip["path"], seconds=seconds, target_fps=fps):
                out, state = app.process(
                    frame,
                    caption=f"RAVDESS · {RAV_ES[clip['code']].upper()} · actor {clip['actor']:02d}",
                    timestamp_ms=int(1000 * t_cursor),
                )
                frames.append(out)
                log.append({"smile": app.sig.smile, "jaw": app.sig.jaw,
                            "brow": max(app.sig.brow_down, app.sig.brow_up),
                            "pucker": app.sig.pucker, "state": state})
                stats.append(state)
                t_cursor += 1 / fps
            segments.append((RAV_ES[clip["code"]], start, t_cursor))
            mode = pd.Series(stats).mode()
            rows.append({"Clip": clip["stem"], "Real en RAVDESS": RAV_ES[clip["code"]],
                         "Estado dominante": CARETO_ES[mode.iloc[0]] if not mode.empty else "—",
                         "Frames": len(stats)})
    finally:
        app.close()

    mp4 = DEMOS / "02_caretovivo.mp4"
    gif = DEMOS / "02_caretovivo.gif"
    write_mp4(frames, mp4, fps)
    write_gif(frames, gif, fps, width=640)
    h, w = frames[0].shape[:2]
    print(f"🎬 MP4  {mp4.relative_to(ROOT)}  ({len(frames) / fps:.1f} s, {w}×{h}, {fps} fps)")
    print(f"🖼  GIF  {gif.relative_to(ROOT)}  ({gif.stat().st_size / 1e6:.1f} MB)")

    # cronología de señales
    t = np.arange(len(log)) / fps
    fig, ax = plt.subplots(figsize=(13.5, 3.8))
    for key, col, label in [("smile", "#f2b134", "sonrisa"), ("jaw", "#e0568a", "boca abierta"),
                            ("brow", "#7b6cf6", "cejas"), ("pucker", "#e4572e", "beso")]:
        ax.plot(t, [e[key] for e in log], color=col, lw=1.8, label=label)
    for i, (name, t0, t1) in enumerate(segments):
        ax.axvspan(t0, t1, color="#8a99b0", alpha=0.08 if i % 2 == 0 else 0.16)
        ax.text((t0 + t1) / 2, 1.02, name, ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("segundos")
    ax.set_ylabel("coeficiente suavizado")
    ax.set_title("Careto Vivo · señales que mueven el avatar")
    ax.legend(ncol=4, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "18_careto_senales.png")
    plt.show()
    return pd.DataFrame(rows), mp4, gif


if (RAW / "ravdess" / "extracted").exists():
    demo2 = build_caretovivo_demo()
    if demo2 is not None:
        demo2_df, demo2_mp4, demo2_gif = demo2
        display(demo2_df.style.hide(axis="index"))
        demo2_df.to_csv(RESULTS / "demo_caretovivo.csv", index=False, encoding="utf-8")
        from IPython.display import Image as _IPImage
        display(_IPImage(filename=str(demo2_gif)))
else:
    print("ℹ️  Demo de vídeo omitida (faltan RAVDESS).")
