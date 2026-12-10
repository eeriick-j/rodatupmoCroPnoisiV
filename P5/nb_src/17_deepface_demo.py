# ══════════════════════════════════════════════════════════════════════════
#  3.5b · DeepFace como “caja de herramientas”: edad, género, raza y emoción
# ══════════════════════════════════════════════════════════════════════════
if not DEEPFACE_OK:
    print("ℹ️  Se omite la demo cualitativa de DeepFace (no se descargaron sus pesos).")
else:
    face_paths = [p for p in [FACES / "face.jpg", FACES / "face2.jpg", FACES / "happy.jpg"] if p.exists()]
    demo_rows, tiles = [], []
    for path in face_paths:
        img = imread(path)
        obj = DeepFace.analyze(img, actions=["age", "gender", "race", "emotion"],
                               detector_backend="opencv", enforce_detection=False, silent=True)
        obj = obj[0] if isinstance(obj, list) else obj
        demo_rows.append({
            "Imagen": path.name,
            "Edad": obj.get("age"),
            "Género": obj.get("dominant_gender"),
            "Raza": obj.get("dominant_race"),
            "Emoción": obj.get("dominant_emotion"),
            "Confianza emoción": obj.get("emotion", {}).get(obj.get("dominant_emotion"), np.nan),
        })
        canvas = img.copy()
        panel(canvas, 8, 8, min(canvas.shape[1] - 8, 360), 150, (12, 20, 34), 0.68)
        put_text(canvas, f"Edad: {obj.get('age')}", (20, 38), 0.62, (255, 255, 255), 1)
        put_text(canvas, f"Género: {obj.get('dominant_gender')}", (20, 68), 0.62, (255, 255, 255), 1)
        put_text(canvas, f"Raza: {obj.get('dominant_race')}", (20, 98), 0.62, (255, 255, 255), 1)
        put_text(canvas, f"Emoción: {obj.get('dominant_emotion')}", (20, 128), 0.62, (244, 185, 66), 1)
        h, w = canvas.shape[:2]
        tiles.append(cv2.resize(canvas, (480, int(h * 480 / w))))

    display(pd.DataFrame(demo_rows).style.hide(axis="index").format({"Confianza emoción": "{:.2f}"}))
    show_images(tiles, [p.name for p in face_paths], cols=3, figsize=(14, 4.2), titlesize=9)
    save_fig(plt.gcf(), "11_deepface_cualitativo.png")
    plt.show()

    # Comparativa cuantitativa en el mismo subconjunto de test
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    labels = ["Accuracy", "macro-F1"]
    own_vals = [own["accuracy"], own["macro_f1"]]
    deep_vals = [deep_metrics["accuracy"], deep_metrics["macro_f1"]]
    x = np.arange(2)
    ax.bar(x - 0.18, own_vals, 0.36, color="#4c6fff", label="CNN propia (entrenada)")
    ax.bar(x + 0.18, deep_vals, 0.36, color="#e0568a", label="DeepFace (preentrenado)")
    for xi, (a, b) in enumerate(zip(own_vals, deep_vals)):
        ax.text(xi - 0.18, a + 0.015, f"{a:.3f}", ha="center", fontsize=9, color=INK)
        ax.text(xi + 0.18, b + 0.015, f"{b:.3f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_title(f"Misma muestra (n={valid.sum()}) · FER2013 test")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, "11b_deepface_comparativa.png")
    plt.show()

    _diff = own["macro_f1"] - deep_metrics["macro_f1"]
    if _diff > 0.03:
        print(f"Lectura: en este subconjunto (n={deep_metrics['n']}) la CNN propia obtiene "
              f"macro-F1 {own['macro_f1']:.3f} frente a {deep_metrics['macro_f1']:.3f} de "
              "DeepFace. DeepFace parte de pesos preentrenados en rostros de mayor resolución; "
              "en parches de 48 px de FER2013 puede sufrir cambio de dominio.")
    elif _diff < -0.03:
        print(f"Lectura: en este subconjunto (n={deep_metrics['n']}) DeepFace obtiene "
              f"macro-F1 {deep_metrics['macro_f1']:.3f} frente a {own['macro_f1']:.3f} de "
              "la CNN propia: sus pesos preentrenados generalizan mejor a estas caras.")
    else:
        print(f"Lectura: en este subconjunto (n={deep_metrics['n']}) ambas opciones quedan "
              f"en un rango similar (macro-F1 {own['macro_f1']:.3f} frente a "
              f"{deep_metrics['macro_f1']:.3f}); la muestra no permite declarar un ganador.")
    print("La comparación no mide “quién es mejor” en general, sino quién está mejor")
    print("ajustado al dominio y al tamaño de muestra de esta práctica.")

