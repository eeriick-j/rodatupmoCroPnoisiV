# ══════════════════════════════════════════════════════════════════════════
#  2.2 · ANÁLISIS EXPLORATORIO: desbalanceo, muestras y “cara media”
# ══════════════════════════════════════════════════════════════════════════
counts = np.bincount(ytr, minlength=7)
ratio = counts / counts.min()

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
bars = ax.bar(EMOTIONS, counts, color=[EMO_COLOR[e] for e in EMOTIONS], width=0.7)
for b, c, r in zip(bars, counts, ratio):
    ax.text(b.get_x() + b.get_width() / 2, c + 130, f"{c:,}".replace(",", "."),
            ha="center", fontsize=9, color=INK, fontweight="bold")
    ax.text(b.get_x() + b.get_width() / 2, c / 2, f"×{r:.1f}", ha="center",
            fontsize=8.5, color="white", fontweight="bold")
ax.set_ylabel("imágenes de entrenamiento")
ax.set_title("Distribución de clases (FER2013 train)")
ax.set_ylim(0, counts.max() * 1.16)
ax.grid(axis="x", visible=False)

ax = axes[1]
order = np.argsort(counts)
ax.barh([EMOTIONS[i] for i in order], (counts[order] / counts.sum()) * 100,
        color=[EMO_COLOR[EMOTIONS[i]] for i in order], height=0.62)
ax.set_xlabel("% del total")
ax.set_title("Peso relativo · el desbalanceo manda")
ax.grid(axis="y", visible=False)
for i, idx in enumerate(order):
    ax.text((counts[idx] / counts.sum()) * 100 + 0.4, i,
            f"{(counts[idx] / counts.sum()) * 100:.1f}%", va="center", fontsize=9, color=INK)
ax.set_xlim(0, 30)
fig.tight_layout()
save_fig(fig, "04_dataset_distribucion.png")
plt.show()

# ── Muestras aleatorias por clase
rng = np.random.default_rng(CFG["seed"])
rows, row_titles = [], []
for ci, emo in enumerate(EMOTIONS):
    idx = np.where(ytr == ci)[0]
    pick = rng.choice(idx, size=6, replace=False)
    rows.append(np.hstack([Xtr[i] for i in pick]))
    row_titles.append(f"{emo}  ({len(idx)})")
grid = np.vstack(rows)
fig, ax = plt.subplots(figsize=(10, 8.6))
ax.imshow(grid, cmap="gray", vmin=0, vmax=255)
ax.set_yticks([i * 48 + 24 for i in range(7)], row_titles, fontsize=9)
ax.set_xticks(np.arange(6) * 48 + 24, [f"#{i+1}" for i in range(6)], fontsize=8)
for i in range(1, 7):
    ax.axhline(i * 48 - 0.5, color="#f2b134", lw=1.2)
for j in range(1, 6):
    ax.axvline(j * 48 - 0.5, color="#8a99b0", lw=0.35, alpha=0.5)
ax.grid(False)
ax.set_title("Seis muestras por clase · FER2013 (48×48)")
fig.tight_layout()
save_fig(fig, "05_dataset_muestras.png")
plt.show()

# ── “Cara media” por clase: ¿qué señal aprende el modelo?
fig, axes = plt.subplots(1, 7, figsize=(13.5, 2.45))
for ci, (ax, emo) in enumerate(zip(axes, EMOTIONS)):
    idx = np.where(ytr == ci)[0][:400]
    ax.imshow(Xtr[idx].mean(axis=0), cmap="gray", vmin=40, vmax=215)
    ax.set_title(emo, fontsize=9.5, color=EMO_COLOR[emo])
    ax.axis("off")
fig.suptitle("Cara media por clase (400 muestras) · el fondo y la pose también informan",
             fontsize=11, color=INK, y=1.04)
fig.tight_layout()
save_fig(fig, "06_dataset_medias.png")
plt.show()

print("Observaciones:")
print(f"• La clase mayoritaria (happy={counts.max()}) es {ratio.max():.1f}× la minoritaria (disgust={counts.min()}).")
print("• Hay imágenes con marcas de agua, caras giradas y etiquetas dudosas: el techo realista está lejos del 100 %.")
print("• Las caras medias ya se diferencian (sonrisa frente a ceño), señal de que las texturas locales bastan para empezar.")
