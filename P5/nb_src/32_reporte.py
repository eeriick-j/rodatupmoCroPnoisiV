# ══════════════════════════════════════════════════════════════════════════
#  7 · 📝 INFORME AUTOMÁTICO  (results/INFORME.md)
#  Se redacta con los números de esta ejecución: no hay cifras “a mano”.
# ══════════════════════════════════════════════════════════════════════════
def md_table(df: pd.DataFrame, cols=None, floatfmt="{:.3f}") -> str:
    df = df.copy()
    if cols:
        df = df[cols]
    def fmt(v):
        if isinstance(v, float):
            return floatfmt.format(v)
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join([":--"] + ["--:"] * (len(df.columns) - 1)) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _fig(name, caption):
    p = FIGURES / name
    return f"![{caption}](figures/{name})\n\n*{caption}*" if p.exists() else ""


now = datetime.now()
L = []
L.append("# Informe automático · P5 · Biometría facial\n")
L.append(f"Generado el **{now:%d/%m/%Y a las %H:%M}** · modo "
         f"**{'FAST_DEV' if FAST_DEV else 'completo'}** · "
         f"semilla `{CFG['seed']}`.\n")
L.append("Este documento se escribe solo al final del cuaderno. Todas las tablas "
         "salen de los objetos calculados en las celdas anteriores; si cambias un "
         "hiperparámetro y vuelves a ejecutar, el informe se actualiza.\n")

# ── Resumen
L.append("## 1 · Resumen\n")
cm_metrics = globals().get("metrics", {})
if cm_metrics:
    L.append(f"- **Modelo propio:** CNN residual de {cm_metrics['n_params']} parámetros "
             f"({MODEL_PATH.stat().st_size / 1e6:.2f} MB) entrenada desde cero.\n"
             f"- **Test oficial (PrivateTest, n={cm_metrics['n_test']}):** "
             f"accuracy **{cm_metrics['accuracy']:.1%}**, balanced accuracy "
             f"**{cm_metrics['balanced_accuracy']:.1%}**, macro-F1 "
             f"**{cm_metrics['macro_f1']:.3f}**, top-2 **{cm_metrics['top2_accuracy']:.1%}**.\n")
    if not globals().get("SANITY_OK", True):
        L.append("> ⚠️ **Sanity check fallido:** el modelo predice "
                 f"{cm_metrics.get('n_classes_pred', '?')} clases y su balanced accuracy es "
                 f"{cm_metrics['balanced_accuracy']:.1%}. Los números de esta ejecución "
                 "no son interpretables; reentrena antes de entregar.\n")
if "classical" in globals() and len(classical):
    best_c = classical.index[0]
    L.append(f"- **Mejor clásico:** {best_c} con macro-F1 {classical.loc[best_c, 'macro-F1']:.3f} "
             f"(sobre {CFG['classical_samples']} imágenes de train).\n")
if globals().get("DEEPFACE_OK"):
    L.append(f"- **DeepFace (preentrenado) en el mismo subconjunto:** "
             f"accuracy {deep_metrics['accuracy']:.1%}, macro-F1 {deep_metrics['macro_f1']:.3f}.\n")
L.append("- **Dos prototipos:** *MoodMirror* (CNN → escena reactiva) y *Careto Vivo* "
         "(avatar guiado por 478 landmarks + 52 blendshapes). Ambos generan MP4 y GIF "
         "sin necesidad de cámara.\n")

# ── Entorno
L.append("\n## 2 · Entorno de ejecución\n")
L.append(md_table(versions, floatfmt="{}") + "\n")

# ── Datos
L.append("\n## 3 · Conjunto de datos\n")
if "stats" in globals():
    L.append(f"Origen: **{stats['source']}**. Partición oficial respetada "
             f"(train {stats['splits']['train']:,} · val {stats['splits']['val']:,} · "
             f"test {stats['splits']['test']:,}). "
             f"Media de píxeles {stats['pixel_mean_0_1']:.3f}, desviación "
             f"{stats['pixel_std_0_1']:.3f}.\n".replace(",", "."))
    dist = pd.DataFrame({
        "Emoción": [EMO_ES[e] for e in EMOTIONS],
        "Train": stats["class_counts"]["train"],
        "Val": stats["class_counts"]["val"],
        "Test": stats["class_counts"]["test"],
    })
    dist["% train"] = 100 * dist["Train"] / dist["Train"].sum()
    L.append(md_table(dist, floatfmt="{:.1f}") + "\n")
L.append(_fig("04_dataset_distribucion.png", "Figura 1 · Desbalanceo de FER2013."))
L.append("\n" + _fig("05_dataset_muestras.png", "Figura 2 · Muestras por clase."))

# ── Detectores
L.append("\n## 4 · Detectores y landmarks\n")
if "bench" in globals():
    L.append(md_table(bench.reset_index(), floatfmt="{:.1f}") + "\n")
    L.append(_fig("01_benchmark_detectores.png", "Figura 3 · Latencia y acierto de los cuatro detectores."))
    L.append("\n" + _fig("02_landmarks_478.png", "Figura 4 · Mesh de 478 puntos y contornos."))

# ── Modelos
L.append("\n## 5 · Clásicos, CNN propia y DeepFace\n")
if "classical" in globals():
    L.append(md_table(classical.reset_index(), floatfmt="{:.3f}") + "\n")
    L.append(f"*Comparación justa:* los clásicos se ajustan sobre "
             f"**{int(globals().get('N_CLASSICAL', CFG['classical_samples'])):,}** imágenes de "
             f"train (subconjunto estratificado por coste en CPU) y la CNN sobre "
             f"**{len(ytr):,}**; el test es idéntico (**{len(yte):,}**). "
             f"La comparación es conservadora con los clásicos.\n".replace(",", "."))
    L.append(_fig("07_baselines_clasicos.png", "Figura 5 · Comparativa de descriptores clásicos."))
if cm_metrics:
    L.append("\n" + md_table(pd.DataFrame({
        "Métrica": ["Accuracy", "Balanced accuracy", "macro-F1", "weighted-F1", "Top-2"],
        "Valor": [cm_metrics["accuracy"], cm_metrics["balanced_accuracy"],
                  cm_metrics["macro_f1"], cm_metrics["weighted_f1"],
                  cm_metrics["top2_accuracy"]],
    }), floatfmt="{:.4f}") + "\n")
    if TRAIN_META.exists():
        meta = json.loads(TRAIN_META.read_text(encoding="utf-8"))
        L.append(f"Entrenamiento: {meta.get('epochs_run')} épocas · "
                 f"{meta.get('seconds_per_epoch', 0):.0f} s/época · "
                 f"{meta.get('train_minutes', 0):.1f} min · {meta.get('params', 0):,} parámetros.\n".replace(",", "."))
    L.append(_fig("08_cnn_curvas.png", "Figura 6 · Curvas de entrenamiento."))
    L.append("\n" + _fig("09_confusion_f1_calibracion.png",
                         "Figura 7 · Matriz de confusión, F1 por clase y calibración."))
    L.append("\n" + _fig("10_errores.png", "Figura 8 · Errores con mayor confianza."))
if "DEEPFACE_OK" in globals() and DEEPFACE_OK:
    L.append(f"\nDeepFace se evaluó sobre {deep_metrics['n']} imágenes: "
             f"accuracy {deep_metrics['accuracy']:.3f} "
             f"(IC95 {deep_metrics['ci95_low']:.3f}–{deep_metrics['ci95_high']:.3f}), "
             f"macro-F1 {deep_metrics['macro_f1']:.3f}, "
             f"{deep_metrics['ms_per_image']:.0f} ms/imagen. Nuestra CNN en las mismas "
             f"imágenes: accuracy {own['accuracy']:.3f}, macro-F1 {own['macro_f1']:.3f}. "
             f"Con n={deep_metrics['n']}, un acierto son "
             f"{100 / max(deep_metrics['n'], 1):.1f} puntos: tómese como indicativo.\n")
    L.append(_fig("11b_deepface_comparativa.png", "Figura 9 · CNN propia frente a DeepFace."))

# ── Robustez y dominio
L.append("\n## 6 · Robustez y cambio de dominio\n")
if "rob" in globals():
    L.append(md_table(rob, floatfmt="{:.3f}") + "\n")
    _rob_collapsed = (not globals().get("SANITY_OK", True)
                      or int(rob.get("clases pred.", pd.Series([2])).min()) < 2)
    if _rob_collapsed:
        L.append("> ⚠️ El modelo predice menos de dos clases en alguna condición: "
                 "la tabla **no mide robustez**, solo un predictor constante. "
                 "No se extraen conclusiones de estas filas.\n")
    else:
        _worst = rob.loc[rob["caída acc."].idxmax()]
        L.append(f"Condición más dañina: **{_worst['Condición']}** "
                 f"(accuracy {_worst['Accuracy']:.3f}, caída {_worst['caída acc.']:+.3f}). "
                 f"Con n={len(yte)} las diferencias pequeñas no son concluyentes.\n")
    L.append(_fig("12_robustez.png", "Figura 10 · Degradaciones controladas."))
if "rav_res" in globals() and len(rav_res):
    _rav_gain = acc_rav - rav_baseline
    L.append(f"\nRAVDESS (voz/teatro, alta resolución) → FER2013: "
             f"accuracy **{acc_rav:.3f}** · macro-F1 **{f1_rav:.3f}** sobre "
             f"{len(rav_res)} clips estratificados por emoción y actor. "
             f"Línea base mayoritaria ({rav_majority}): **{rav_baseline:.3f}** "
             f"(ventaja {_rav_gain:+.3f}). La comparación correcta es contra esa línea "
             f"base; FER2013 y RAVDESS no comparten distribución ni taxonomía.\n")
    L.append(_fig("13_ravdess.png", "Figura 11 · Matriz de confusión cross-dataset."))

# ── Prototipos
L.append("\n## 7 · Prototipos\n")
L.append("### 7.1 · MoodMirror\n")
if "demo1_df" in globals():
    L.append(md_table(demo1_df, floatfmt="{:.3f}") + "\n")
    L.append(f"Vídeo: `demos/01_moodmirror.mp4` · GIF: `demos/01_moodmirror.gif`.\n")
    L.append(_fig("16_moodmirror_timeline.png", "Figura 12 · Evolución de la emoción estimada."))
L.append("\n### 7.2 · Careto Vivo\n")
if "demo2_df" in globals():
    L.append(md_table(demo2_df, floatfmt="{}") + "\n")
    L.append("Vídeo: `demos/02_caretovivo.mp4` · GIF: `demos/02_caretovivo.gif`.\n")
    L.append(_fig("17_careto_estados.png", "Figura 13 · Galería de estados del avatar."))
    L.append("\n" + _fig("18_careto_senales.png", "Figura 14 · Señales que mueven el avatar."))

# ── Coste
L.append("\n## 8 · Coste computacional\n")
if "lat" in globals():
    L.append(md_table(lat[["Componente", "ms", "FPS equivalente"]], floatfmt="{:.1f}") + "\n")
    L.append(_fig("19_latencia.png", "Figura 15 · Presupuesto de tiempo por fotograma."))

# ── Conclusiones (se generan a partir de las métricas de ESTA ejecución)
L.append("\n## 9 · Conclusiones\n")
concl = []
if not globals().get("SANITY_OK", True):
    concl.append("**Esta ejecución no permite conclusiones.** El sanity check del test ha "
                 "fallado: el modelo predice muy pocas clases y/o su balanced accuracy es "
                 "inferior al 20 %. Reentrena y vuelve a generar el informe.")
else:
    # 1 · Clásicos frente a CNN
    if "classical" in globals() and len(classical) and cm_metrics:
        _bc = classical.index[0]
        _cf1 = float(classical.loc[_bc, "macro-F1"])
        _nf1 = float(cm_metrics["macro_f1"])
        if _cf1 > _nf1 + 0.02:
            concl.append(
                f"**En esta ejecución los clásicos superan a la CNN.** {_bc} obtiene "
                f"macro-F1 {_cf1:.3f} frente a {_nf1:.3f} de la CNN. El resultado recuerda "
                "que FER2013 es pequeño y ruidoso: una CNN desde cero no gana por sí sola.")
        elif _nf1 > _cf1 + 0.02:
            concl.append(
                f"**La CNN supera a los clásicos.** Macro-F1 {_nf1:.3f} frente a "
                f"{_cf1:.3f} del mejor clásico ({_bc}). El aumento de datos y la "
                "representación espacial aprendida marcan la diferencia.")
        else:
            concl.append(
                f"**Clásicos y CNN quedan prácticamente empatados** (macro-F1 "
                f"{_cf1:.3f} frente a {_nf1:.3f}). La comparación es conservadora con los "
                "clásicos, que usan menos imágenes de train.")
    elif cm_metrics:
        concl.append(f"**CNN propia:** macro-F1 {cm_metrics['macro_f1']:.3f} y balanced "
                     f"accuracy {cm_metrics['balanced_accuracy']:.1%} en el test oficial.")

    # 2 · DeepFace
    if globals().get("DEEPFACE_OK", False) and cm_metrics:
        _dm = float(deep_metrics["macro_f1"])
        _om = float(own["macro_f1"])
        if _dm > _om + 0.03:
            concl.append(
                f"**DeepFace supera a la CNN propia en este test** (macro-F1 {_dm:.3f} "
                f"frente a {_om:.3f} con n={deep_metrics['n']}). Es esperable: parte de "
                "pesos preentrenados en millones de caras. La comparación es indicativa "
                "por el tamaño de la muestra.")
        elif _om > _dm + 0.03:
            concl.append(
                f"**La CNN propia supera a DeepFace en este subconjunto** (macro-F1 "
                f"{_om:.3f} frente a {_dm:.3f} con n={deep_metrics['n']}), pero el "
                "intervalo de confianza es amplio y no permite generalizar.")
        else:
            concl.append(
                f"**CNN propia y DeepFace quedan en un rango similar** (macro-F1 "
                f"{_om:.3f} frente a {_dm:.3f} con n={deep_metrics['n']}); la muestra "
                "no permite declarar un ganador.")
    elif cm_metrics:
        concl.append("**DeepFace no estaba disponible** en esta ejecución; la comparación "
                     "con modelos de terceros queda pendiente.")

    # 3 · Robustez
    if "rob" in globals():
        _rob_bad = int(rob.get("clases pred.", pd.Series([2])).min()) < 2
        if _rob_bad:
            concl.append("**La tabla de robustez no es interpretable:** el modelo predice "
                         "menos de dos clases bajo alguna degradación.")
        else:
            _w = rob.loc[rob["caída acc."].idxmax()]
            if float(_w["caída acc."]) < 0.02:
                concl.append("**Las degradaciones apenas cambian el resultado:** no hay "
                             "caída apreciable, aunque tampoco evidencia de robustez "
                             "más allá de la estabilidad del predictor.")
            else:
                concl.append(f"**La condición más dañina es «{_w['Condición']}»** "
                             f"(caída {_w['caída acc.']:+.3f}); el resto de degradaciones "
                             "se mantiene dentro de un margen similar.")

    # 4 · Cambio de dominio
    if "acc_rav" in globals() and np.isfinite(acc_rav):
        _gain = acc_rav - rav_baseline
        if _gain > 0.05:
            concl.append(f"**En RAVDESS el modelo supera la línea base mayoritaria** "
                         f"({acc_rav:.3f} frente a {rav_baseline:.3f}, "
                         f"{len(rav_res)} clips), aunque el cambio de dominio sigue siendo "
                         "severo y la muestra es pequeña.")
        else:
            concl.append(f"**En RAVDESS el modelo no supera de forma clara la línea base "
                         f"mayoritaria** ({acc_rav:.3f} frente a {rav_baseline:.3f}, "
                         f"{len(rav_res)} clips): el cambio de dominio no está resuelto.")

    # 5 · Landmarks
    concl.append("**Los landmarks son un fin en sí mismos.** Careto Vivo demuestra que "
                 "478 puntos y 52 blendshapes bastan para una interacción expresiva sin "
                 "entrenar ningún modelo.")

    # 6 · Ética
    concl.append("**Un clasificador de emociones no lee la mente.** Estima una expresión "
                 "aparente y depende de la cultura, la pose y la iluminación. Los "
                 "prototipos lo presentan como espejo lúdico, muestran su confianza y "
                 "evitan cualquier uso diagnóstico.")

for _i, _c in enumerate(concl, 1):
    L.append(f"{_i}. {_c}\n")
L.append("\n## Anexo · Inventario de resultados\n")
L.append("```text\nresults/\n├── INFORME.md\n├── figures/   (" +
         f"{len(list(FIGURES.glob('*.png')))} figuras)\n├── demos/     (" +
         f"{len(list(DEMOS.glob('*')))} archivos de vídeo/GIF)\n└── *.csv · *.json\n```\n")

report_path = RESULTS / "INFORME.md"
if globals().get("SANITY_OK", True):
    report_path.write_text("\n".join(L), encoding="utf-8")
    print(f"📄 Informe escrito en {report_path.relative_to(ROOT)} "
          f"({report_path.stat().st_size / 1024:.1f} KB)")
else:
    # No se publica un INFORME.md que parezca una entrega válida.
    report_path.unlink(missing_ok=True)
    blocked = RESULTS / "INFORME_BLOQUEADO.md"
    blocked.write_text("\n".join(L), encoding="utf-8")
    print("⚠️  INFORME.md NO generado: sanity check fallido. "
          f"Diagnóstico en {blocked.relative_to(ROOT)}.")

from IPython.display import Markdown as _MD
_preview = "results/INFORME.md" if globals().get("SANITY_OK", True) else "results/INFORME_BLOQUEADO.md"
display(_MD("\n".join(L[:14]) + f"\n\n*(vista previa; el informe completo está en `{_preview}`)*"))
