# ══════════════════════════════════════════════════════════════════════════
#  3.7 · EXTRA · VALIDACIÓN CRUZADA DE DOMINIO CON RAVDESS
#  Train: FER2013 (web, 48 px). Test: RAVDESS (estudio, HD, otro actor).
# ══════════════════════════════════════════════════════════════════════════
RAV_TO_FER = {1: "neutral", 2: "neutral", 3: "happy", 4: "sad",
              5: "angry", 6: "fear", 7: "disgust", 8: "surprise"}
RAV_NAME = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry",
            6: "fearful", 7: "disgust", 8: "surprised"}
RAV_ROOT = RAW / "ravdess" / "extracted"


def list_ravdess():
    rows = []
    for p in sorted(RAV_ROOT.glob("Actor_*/*.mp4")):
        parts = p.stem.split("-")
        if len(parts) < 7:
            continue
        rows.append({"path": p, "rav_emotion": int(parts[2]),
                     "emotion": RAV_TO_FER.get(int(parts[2]), "neutral"),
                     "actor": int(parts[6])})
    return pd.DataFrame(rows)


def read_fraction(path, frac):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])),
                      interpolation=cv2.INTER_AREA)


def _interleave_by_actor(sub: pd.DataFrame) -> list:
    """Alterna actores dentro de una emoción (evita que todo sea Actor_01)."""
    buckets = [g.to_dict("records") for _, g in sub.groupby("actor")]
    out = []
    while any(buckets):
        for b in buckets:
            if b:
                out.append(b.pop(0))
    return out


def stratified_ravdess(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Muestrea RAVDESS equilibrando emoción y repartiendo actores.

    ``head(n)`` sobre rutas ordenadas selecciona casi todo Actor_01 y muchos
    clips neutros. Aquí cada emoción aporta el mismo número de clips (hasta
    agotarse) y dentro de cada emoción se alternan los actores.
    """
    queues = {}
    for emo, sub in df.groupby("rav_emotion"):
        shuffled = sub.sample(frac=1.0, random_state=int(seed) + int(emo))
        queues[emo] = _interleave_by_actor(shuffled)
    chosen, cursor = [], {e: 0 for e in queues}
    while len(chosen) < n:
        progressed = False
        for emo in sorted(queues, key=lambda e: (sum(c["rav_emotion"] == e for c in chosen), e)):
            if len(chosen) >= n:
                break
            i = cursor[emo]
            if i < len(queues[emo]):
                chosen.append(queues[emo][i])
                cursor[emo] += 1
                progressed = True
        if not progressed:
            break
    out = pd.DataFrame(chosen).reset_index(drop=True)
    if len(out):
        out["path"] = out["path"].map(Path)
    return out


rav = list_ravdess()
if rav.empty:
    print("ℹ️  No hay RAVDESS; se omite la validación cruzada de dominio.")
else:
    rav = stratified_ravdess(rav, CFG["ravdess_max_clips"], CFG["seed"])
    print(f"Clips RAVDESS: {len(rav)} · actores: {sorted(int(a) for a in rav['actor'].unique())}")
    print(f"Reparto por emoción: {rav['rav_emotion'].value_counts().sort_index().to_dict()}")
    lm = Landmarker("IMAGE")
    rows = []
    with timed("evaluación cross-dataset"):
        for k, r in rav.iterrows():
            p = np.zeros(7, dtype=np.float32)
            n_ok = 0
            demo_frame = None
            for frac in (0.45, 0.75):
                frame = read_fraction(r["path"], frac)
                if frame is None:
                    continue
                faces = lm.detect(frame)
                if not faces:
                    continue
                al = align_face(frame, faces[0], out_size=48)
                pr = model.predict(al["gray"][None, ..., None].astype("float32") / 255.0,
                                   verbose=0)[0]
                p += pr
                n_ok += 1
                demo_frame = (frame, al["gray"], pr)
            if n_ok == 0:
                continue
            p /= n_ok
            rows.append({
                "clip": r["path"].name,
                "rav_emotion": r["rav_emotion"],
                "emotion": r["emotion"],
                "actor": int(r["actor"]),
                "pred": EMOTIONS[int(p.argmax())],
                "conf": float(p.max()),
                "frames": n_ok,
            })
    lm.close()

    rav_res = pd.DataFrame(rows)
    rav_res.to_csv(RESULTS / "ravdess_eval.csv", index=False, encoding="utf-8")
    if rav_res.empty:
        print("⚠️  RAVDESS: ningún clip pudo alinearse; se omite la evaluación cross-dataset.")
        save_json("ravdess_metrics.json", {"n_clips": 0, "error": "sin caras alineadas"})
        acc_rav, f1_rav = float("nan"), float("nan")
        rav_baseline, rav_majority = float("nan"), "—"
    else:
        acc_rav = accuracy_score(rav_res["emotion"], rav_res["pred"])
        f1_rav = f1_score(rav_res["emotion"], rav_res["pred"], average="macro")
        # Línea base mayoritaria de ESTA muestra (no la de FER2013).
        counts = rav_res["emotion"].value_counts()
        rav_majority = str(counts.idxmax())
        rav_baseline = float(counts.max() / len(rav_res))
        gain = acc_rav - rav_baseline
        print(f"Clips evaluados: {len(rav_res)} · accuracy={acc_rav:.3f} · macro-F1={f1_rav:.3f} "
              f"· confianza media={rav_res['conf'].mean():.3f}")
        print(f"Línea base mayoritaria ({rav_majority}): {rav_baseline:.3f} · "
              f"ventaja={gain:+.3f}")
        save_json("ravdess_metrics.json", {
            "n_clips": int(len(rav_res)), "accuracy": acc_rav, "macro_f1": f1_rav,
            "majority_baseline": rav_baseline, "majority_label": rav_majority,
            "mean_confidence": float(rav_res["conf"].mean()),
            "actors": sorted(int(a) for a in rav_res["actor"].unique()),
        })

        labels = EMOTIONS
        cm_rav = confusion_matrix(rav_res["emotion"], rav_res["pred"], labels=labels)
        per_class = cm_rav.diagonal() / np.maximum(cm_rav.sum(axis=1), 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
        ax = axes[0]
        sns.heatmap(cm_rav, annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax,
                    xticklabels=labels, yticklabels=labels, annot_kws={"fontsize": 8})
        ax.set_xlabel("predicción"); ax.set_ylabel("real (RAVDESS → FER)")
        ax.set_title("Cambio de dominio: FER2013 → RAVDESS")
        ax = axes[1]
        ax.barh(labels[::-1], per_class[::-1], color=[EMO_COLOR[e] for e in labels[::-1]], height=0.62)
        for i, v in enumerate(per_class[::-1]):
            ax.text(v + 0.02, i, f"{v:.0%}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1.1); ax.set_xlabel("recall por clase")
        ax.set_title("Qué emociones sobreviven al cambio de dominio")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        save_fig(fig, "13_ravdess.png")
        plt.show()

        # Rejilla cualitativa: un clip por emoción RAVDESS
        picks = rav_res.drop_duplicates("rav_emotion").head(8)
        tiles = []
        for _, r in picks.iterrows():
            folder = RAV_ROOT / f"Actor_{int(r['actor']):02d}"
            frame = read_fraction(folder / r["clip"], 0.75)
            if frame is None:
                continue
            tile = frame.copy()
            panel(tile, 6, 6, 330, 70, (12, 20, 34), 0.7, 10)
            put_text(tile, f"{RAV_NAME[r['rav_emotion']]} -> {r['pred']}", (16, 44), 0.55,
                     (244, 185, 66), 1)
            tiles.append(tile)
        if tiles:
            show_images(tiles, None, cols=2, figsize=(13, 3.2 * np.ceil(len(tiles) / 2)), titlesize=8)
            save_fig(plt.gcf(), "14_ravdess_ejemplos.png")
            plt.show()

        print("\nInterpretación: la comparación correcta es contra la línea base mayoritaria,")
        print("no contra la accuracy de FER2013 (son muestras y taxonomías distintas).")
        if gain <= 0.05:
            print(f"⚠️  Con n={len(rav_res)} el modelo NO supera de forma clara la línea base "
                  f"({rav_baseline:.3f}); la muestra es pequeña y el cambio de dominio es severo.")
        else:
            print(f"El modelo supera la línea base en {gain * 100:.1f} puntos, "
                  f"pero con n={len(rav_res)} el intervalo de confianza es amplio.")
        print("FER2013 son caras web de 48 px; RAVDESS son actores en estudio en alta resolución.")
        print("Por eso el prototipo en vivo usa alineación + recorte 48 px, acercando el dominio.")
