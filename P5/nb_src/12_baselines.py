# ══════════════════════════════════════════════════════════════════════════
#  3.1 · BASELINES CLÁSICOS: píxeles, autocaras (PCA), HOG y LBP
# ══════════════════════════════════════════════════════════════════════════
from time import perf_counter

from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Subconjunto estratificado (coste acotado en CPU; se documenta en la tabla)
N_CLASSICAL = min(CFG["classical_samples"], len(ytr))
Xc, _, yc, _ = train_test_split(
    Xtr, ytr, train_size=N_CLASSICAL, stratify=ytr, random_state=CFG["seed"])
print(f"Baselines: {len(yc)} imágenes de train · test completo ({len(yte)})")


def hog_batch(images):
    return np.stack([
        hog(img.astype(np.float32) / 255.0, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm="L2-Hys")
        for img in images
    ]).astype(np.float32)


def lbp_batch(images, cells=3, P=8, R=1):
    out = []
    for img in images:
        h, w = img.shape
        ch, cw = h // cells, w // cells
        feats = []
        for i in range(cells):
            for j in range(cells):
                cell = img[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw]
                code = local_binary_pattern(cell, P, R, method="uniform")
                hist, _ = np.histogram(code, bins=10, range=(0, 10))
                feats.append(hist / (hist.sum() + 1e-9))
        out.append(np.concatenate(feats))
    return np.asarray(out, dtype=np.float32)


with timed("HOG (train + test)"):
    Hc, Ht = hog_batch(Xc), hog_batch(Xte)
with timed("LBP (train + test)"):
    Lc, Lt = lbp_batch(Xc), lbp_batch(Xte)

flat_c = Xc.reshape(len(Xc), -1).astype(np.float32) / 255.0
flat_t = Xte.reshape(len(Xte), -1).astype(np.float32) / 255.0

with timed("PCA 150 (autocaras)"):
    pca = PCA(n_components=150, random_state=CFG["seed"]).fit(flat_c)
Pc, Pt = pca.transform(flat_c), pca.transform(flat_t)
print(f"PCA explica el {pca.explained_variance_ratio_.sum() * 100:.1f} % de la varianza con 150 componentes")
print(f"HOG: {Hc.shape[1]} dims · LBP: {Lc.shape[1]} dims · PCA: {Pc.shape[1]} dims")

svm = lambda: SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced", cache_size=600)
experiments = [
    ("Píxeles + KNN", flat_c, flat_t, KNeighborsClassifier(5, weights="distance", n_jobs=-1)),
    ("PCA + KNN", Pc, Pt, KNeighborsClassifier(5, weights="distance", n_jobs=-1)),
    ("PCA + SVM", Pc, Pt, make_pipeline(StandardScaler(), svm())),
    ("HOG + SVM", Hc, Ht, make_pipeline(StandardScaler(), svm())),
    ("LBP + SVM", Lc, Lt, make_pipeline(StandardScaler(), svm())),
]

rows, fitted = [], {}
for name, Xa, Xb, clf in experiments:
    t0 = perf_counter()
    clf.fit(Xa, yc)
    fit_s = perf_counter() - t0
    t0 = perf_counter()
    pred = clf.predict(Xb)
    pred_ms = 1000 * (perf_counter() - t0) / len(Xb)
    rows.append({
        "Modelo": name,
        "Accuracy": accuracy_score(yte, pred),
        "Balanced acc.": balanced_accuracy_score(yte, pred),
        "macro-F1": f1_score(yte, pred, average="macro"),
        "weighted-F1": f1_score(yte, pred, average="weighted"),
        "entreno (s)": fit_s,
        "predicción (ms/img)": pred_ms,
        "dims": Xa.shape[1],
    })
    fitted[name] = (clf, pred)
    print(f"   {name:<16} macro-F1={rows[-1]['macro-F1']:.3f}  ({fit_s:.1f} s)")

classical = pd.DataFrame(rows).set_index("Modelo").sort_values("macro-F1", ascending=False)
display(classical.style.format({
    "Accuracy": "{:.3f}", "Balanced acc.": "{:.3f}", "macro-F1": "{:.3f}",
    "weighted-F1": "{:.3f}", "entreno (s)": "{:.1f}", "predicción (ms/img)": "{:.2f}",
}).background_gradient(subset=["macro-F1"], cmap="YlGnBu"))

classical.to_csv(RESULTS / "classical_results.csv", encoding="utf-8")
save_json("classical_results.json", classical.reset_index().to_dict(orient="records"))

best_name = classical.index[0]
best_pred = fitted[best_name][1]
save_json("best_classical.json", {"model": best_name,
                                  "macro_f1": float(classical.loc[best_name, "macro-F1"])})
np.save(RESULTS / "cm_best_classical.npy", confusion_matrix(yte, best_pred))

# ── Figura comparativa
order = classical.sort_values("macro-F1").index
fig, ax = plt.subplots(figsize=(11, 0.62 * len(order) + 1.8))
ypos = np.arange(len(order))
ax.barh(ypos + 0.19, classical.loc[order, "Accuracy"], height=0.36,
        color="#c7d4ea", label="accuracy")
ax.barh(ypos - 0.19, classical.loc[order, "macro-F1"], height=0.36,
        color="#4c6fff", label="macro-F1")
for i, m in enumerate(order):
    ax.text(classical.loc[m, "Accuracy"] + 0.01, i + 0.19, f"{classical.loc[m, 'Accuracy']:.3f}",
            va="center", fontsize=8.5, color="#3b4b66")
    ax.text(classical.loc[m, "macro-F1"] + 0.01, i - 0.19, f"{classical.loc[m, 'macro-F1']:.3f}",
            va="center", fontsize=8.5, color=INK, fontweight="bold")
ax.set_yticks(ypos, order)
ax.set_xlim(0, 0.72)
ax.set_xlabel("puntuación en test (PrivateTest)")
ax.set_title("Clásicos: qué aporta cada representación")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "07_baselines_clasicos.png")
plt.show()

print(f"\nMejor clásico: {best_name} (macro-F1={classical.loc[best_name, 'macro-F1']:.3f})")
print(classification_report(yte, best_pred, target_names=EMOTIONS, digits=3))
