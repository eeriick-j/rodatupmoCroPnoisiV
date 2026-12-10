# ══════════════════════════════════════════════════════════════════════════
#  3.4 · EVALUACIÓN EN TEST: métricas, confusión, F1 por clase y errores
# ══════════════════════════════════════════════════════════════════════════
import seaborn as sns

X_test = Xte[..., None].astype("float32") / 255.0
with timed("inferencia sobre test"):
    probs_te = model.predict(X_test, batch_size=256, verbose=0)
pred_te = probs_te.argmax(axis=1)
top2 = np.argsort(probs_te, axis=1)[:, -2:]

cm = confusion_matrix(yte, pred_te, labels=range(7))
cm_norm = cm / cm.sum(axis=1, keepdims=True)

metrics = {
    "accuracy": accuracy_score(yte, pred_te),
    "balanced_accuracy": balanced_accuracy_score(yte, pred_te),
    "macro_f1": f1_score(yte, pred_te, average="macro"),
    "weighted_f1": f1_score(yte, pred_te, average="weighted"),
    "top2_accuracy": float(np.mean(np.any(top2 == yte[:, None], axis=1))),
    "n_test": int(len(yte)),
    "per_class_f1": f1_score(yte, pred_te, average=None, labels=range(7)).tolist(),
    "per_class_recall": (cm.diagonal() / cm.sum(axis=1)).tolist(),
    "n_params": int(model.count_params()),
    "n_classes_pred": int(len(np.unique(pred_te))),
}
# Sanity check: un modelo que predice una o dos clases (o apenas acierta)
# ha colapsado; las tablas de robustez/dominio no serían interpretables.
SANITY_OK = (metrics["n_classes_pred"] >= 3) and (metrics["balanced_accuracy"] >= 0.20)
metrics["sanity_ok"] = bool(SANITY_OK)
save_json("cnn_metrics.json", metrics)
np.save(RESULTS / "test_probs.npy", probs_te)
np.save(RESULTS / "test_pred.npy", pred_te)

if not SANITY_OK:
    print("⚠️  SANITY CHECK FALLIDO: el modelo ha colapsado.")
    print(f"   clases predichas={metrics['n_classes_pred']}/7 · "
          f"balanced accuracy={metrics['balanced_accuracy']:.1%} (mínimo 20 %).")
    print("   Revisa el entrenamiento antes de interpretar el resto del cuaderno:")
    print("   el informe final no se generará hasta que el modelo sea válido.")
else:
    print(f"✅ Sanity check: {metrics['n_classes_pred']} clases predichas · "
          f"balanced accuracy {metrics['balanced_accuracy']:.1%}")

headline = pd.DataFrame({
    "Métrica": ["Accuracy", "Balanced accuracy", "macro-F1", "weighted-F1", "Top-2 accuracy"],
    "Valor": [metrics["accuracy"], metrics["balanced_accuracy"], metrics["macro_f1"],
              metrics["weighted_f1"], metrics["top2_accuracy"]],
})
display(headline.style.format({"Valor": "{:.4f}"}).hide(axis="index").set_properties(**{"text-align": "left"}))

print(f"Parámetros: {metrics['n_params']:,}".replace(",", "."))
print("\nInforme por clase:")
report = pd.DataFrame(classification_report(yte, pred_te, target_names=EMOTIONS,
                                            output_dict=True, zero_division=0)).T
display(report.style.format(precision=3).background_gradient(subset=["f1-score"], cmap="YlGnBu"))

# ── Matriz de confusión + F1 por clase + calibración
fig, axes = plt.subplots(1, 3, figsize=(18, 5.0), gridspec_kw={"width_ratios": [1.35, 1, 1]})
ax = axes[0]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=EMOTIONS, yticklabels=EMOTIONS, annot_kws={"fontsize": 8})
ax.set_xlabel("predicción"); ax.set_ylabel("real")
ax.set_title("Matriz de confusión (test, recuentos)")

ax = axes[1]
f1s = np.array(metrics["per_class_f1"])
bars = ax.barh(EMOTIONS[::-1], f1s[::-1], color=[EMO_COLOR[e] for e in EMOTIONS[::-1]], height=0.65)
for b, v in zip(bars, f1s[::-1]):
    ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9, color=INK)
ax.set_xlim(0, 1.05); ax.set_xlabel("F1-score")
ax.set_title("F1 por clase · el desbalanceo se nota")
ax.grid(axis="y", visible=False)

ax = axes[2]
conf = probs_te.max(axis=1)
correct = (pred_te == yte)
bins = np.linspace(0, 1, 11)
idx = np.digitize(conf, bins) - 1
xs, ys = [], []
for b in range(10):
    m = idx == b
    if m.sum() >= 10:
        xs.append(conf[m].mean()); ys.append(correct[m].mean())
ax.plot([0, 1], [0, 1], ls="--", color="#8a99b0", lw=1, label="calibración perfecta")
ax.plot(xs, ys, "o-", color="#6c5ce7", lw=2, label="modelo")
ax.set_xlabel("confianza predicha"); ax.set_ylabel("accuracy observada")
ax.set_title("Calibración (reliability)")
ax.set_xlim(0.2, 1.0); ax.set_ylim(0, 1.02); ax.legend(loc="upper left", fontsize=8.5)
fig.tight_layout()
save_fig(fig, "09_confusion_f1_calibracion.png")
plt.show()

# ── Errores más confiados
wrong = np.where(~correct)[0]
wrong = wrong[np.argsort(-conf[wrong])][:8]
if len(wrong) == 0:
    print("ℹ️  Sin errores en test: no hay figura de errores.")
else:
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2))
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(Xte[i], cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
        ax.set_title(f"real: {EMOTIONS[yte[i]]}\npred: {EMOTIONS[pred_te[i]]} ({conf[i]:.2f})",
                     fontsize=8.5, color="#b3391b" if conf[i] > 0.6 else "#7a5a00")
    for ax in axes.ravel()[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Errores con mayor confianza · inspección cualitativa", fontsize=12.5, color=INK)
    fig.tight_layout()
    save_fig(fig, "10_errores.png")
    plt.show()

# ── Confusiones más frecuentes
pairs = []
for t in range(7):
    for p in range(7):
        if t != p and cm[t, p] > 0:
            pairs.append((EMOTIONS[t], EMOTIONS[p], int(cm[t, p])))
pairs.sort(key=lambda x: -x[2])
print("Confusiones más frecuentes (real → predicho):")
for t, p, n in pairs[:6]:
    print(f"   {t:>8} → {p:<8} {n:4d}  ({100 * n / cm[EMOTIONS.index(t)].sum():.1f} % de la clase)")
