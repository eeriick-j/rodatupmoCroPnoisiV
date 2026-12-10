# ══════════════════════════════════════════════════════════════════════════
#  4.3 · DEMO ESTÁTICA  (tres fotos, mismo pipeline que el vídeo)
# ══════════════════════════════════════════════════════════════════════════
from PIL import Image


def still_demo(paths):
    """Pasa cada foto por el pipeline y devuelve el fotograma renderizado."""
    tiles, rows = [], []
    mirror = MoodMirror(model, mode="IMAGE")
    for path in paths:
        img = imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])),
                         interpolation=cv2.INTER_AREA)
        out, info = mirror.process(img, caption=path.name)
        tiles.append(out)
        top = sorted(zip(EMOTIONS, info["probs"]), key=lambda kv: -kv[1])[:2]
        rows.append({"Imagen": path.name,
                     "Emoción": EMO_ES[info["label"]] if info["label"] else "—",
                     "Confianza": info["conf"],
                     "2.ª opción": f"{EMO_ES[top[1][0]]} ({top[1][1]:.2f})" if len(top) > 1 else "—"})
    mirror.close()
    if tiles:
        titles = [f"{r['Imagen']} · {r['Emoción']}  ({r['Confianza']:.2f})" for r in rows]
        show_images(tiles, titles, cols=3, figsize=(15.5, 4.0), titlesize=9)
        save_fig(plt.gcf(), "15_moodmirror_estatico.png")
        plt.show()
    return pd.DataFrame(rows)


faces_available = [p for p in [FACES / "face.jpg", FACES / "face2.jpg", FACES / "happy.jpg"] if p.exists()]
if faces_available:
    still_df = still_demo(faces_available)
    display(still_df.style.hide(axis="index").format({"Confianza": "{:.3f}"}))
else:
    print("ℹ️  No hay fotos en faces/; se omite la demo estática.")

