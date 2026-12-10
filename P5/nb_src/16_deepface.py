# ══════════════════════════════════════════════════════════════════════════
#  3.5 · EXTRA · ¿Cómo lo hace DeepFace? (modelo de terceros, misma prueba)
#  Descarga sus pesos la primera vez. Si no hay internet, se omite sin romper.
# ══════════════════════════════════════════════════════════════════════════
DEEPFACE_OK = False
deep_metrics = None


def _wilson_ci(k: int, n: int, z: float = 1.96):
    """Intervalo de confianza al 95 % para una proporción (Wilson)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


try:
    from deepface import DeepFace
    from sklearn.model_selection import train_test_split as _tts

    idx_eval, _ = _tts(np.arange(len(yte)), train_size=min(CFG["deepface_samples"], len(yte)),
                       stratify=yte, random_state=CFG["seed"])
    idx_eval = np.sort(idx_eval)
    deep_pred, deep_conf, deep_time = [], [], []
    print(f"DeepFace analyze sobre {len(idx_eval)} imágenes de test (detector_backend='skip')…")
    for k, i in enumerate(idx_eval):
        bgr_img = cv2.cvtColor(Xte[i], cv2.COLOR_GRAY2BGR)
        t0 = time.perf_counter()
        obj = DeepFace.analyze(bgr_img, actions=["emotion"], detector_backend="skip",
                               enforce_detection=False, silent=True)
        deep_time.append(time.perf_counter() - t0)
        obj = obj[0] if isinstance(obj, list) else obj
        emo = obj["dominant_emotion"]
        deep_pred.append(EMOTIONS.index(emo) if emo in EMOTIONS else -1)
        deep_conf.append(float(obj["emotion"][emo]) if emo in obj["emotion"] else np.nan)
        if (k + 1) % 10 == 0:
            print(f"   {k + 1}/{len(idx_eval)}")

    deep_pred = np.array(deep_pred)
    valid = deep_pred >= 0
    _acc = accuracy_score(yte[idx_eval][valid], deep_pred[valid])
    _n = int(valid.sum())
    _ci_lo, _ci_hi = _wilson_ci(int(round(_acc * _n)), _n)
    deep_metrics = {
        "n": _n,
        "accuracy": _acc,
        "ci95_low": _ci_lo,
        "ci95_high": _ci_hi,
        "macro_f1": f1_score(yte[idx_eval][valid], deep_pred[valid], average="macro"),
        "ms_per_image": 1000 * float(np.mean(deep_time)),
    }
    own_pred = pred_te[idx_eval][valid]
    own = {
        "accuracy": accuracy_score(yte[idx_eval][valid], own_pred),
        "macro_f1": f1_score(yte[idx_eval][valid], own_pred, average="macro"),
    }
    DEEPFACE_OK = True
    print(f"\nDeepFace: acc={deep_metrics['accuracy']:.3f} "
          f"(IC95 {deep_metrics['ci95_low']:.3f}–{deep_metrics['ci95_high']:.3f}) · "
          f"macro-F1={deep_metrics['macro_f1']:.3f} · {deep_metrics['ms_per_image']:.0f} ms/imagen")
    print(f"Nuestra CNN (mismas {valid.sum()} imágenes): acc={own['accuracy']:.3f} · "
          f"macro-F1={own['macro_f1']:.3f}")
    if _n < 100:
        print(f"⚠️  n={_n}: un acierto son {100 / _n:.1f} puntos porcentuales; "
              "la comparación es indicativa (sube CFG['deepface_samples'] para concluir más).")
    save_json("deepface_comparison.json", {"deepface": deep_metrics, "ours": own,
                                           "n": int(valid.sum())})
except Exception as exc:
    print("⚠️  DeepFace no disponible en esta ejecución.")
    print(f"   Motivo: {type(exc).__name__}: {exc}")
    print("   El resto del cuaderno continúa; vuelve a ejecutar esta celda con internet.")
