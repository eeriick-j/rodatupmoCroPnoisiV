# ══════════════════════════════════════════════════════════════════════════
#  3.3 · CURVAS DE ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════
def _hcol(name):
    for cand in (name, name.replace(" ", "_")):
        if cand in history.columns:
            return cand
    return None


if history is None or _hcol("val loss") is None:
    print("ℹ️  No hay historial (modelo cargado sin CSV). Reentrena con force_train=True para ver curvas.")
else:
    acc, vacc = _hcol("accuracy"), _hcol("val accuracy")
    loss, vloss = _hcol("loss"), _hcol("val loss")
    epochs = np.arange(1, len(history) + 1)
    # El checkpoint se guarda por val_loss (ver 13_cnn.py)
    best = int(np.argmin(history[vloss].values))
    best_epoch = int(history.index[best]) + 1

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    ax.plot(epochs, history[loss], color="#4c6fff", lw=2, label="train")
    ax.plot(epochs, history[vloss], color="#e4572e", lw=2, label="validación")
    ax.scatter([best_epoch], [history[vloss].iloc[best]], s=90, color="#f4b942",
               edgecolor="white", zorder=5, label=f"mejor ({history[vloss].iloc[best]:.3f})")
    ax.axvline(best_epoch, color="#f4b942", ls=":", lw=1.5)
    ax.set_xlabel("época"); ax.set_ylabel("pérdida")
    ax.set_title("Pérdida (con label smoothing)")
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, history[acc], color="#4c6fff", lw=2, label="train")
    ax.plot(epochs, history[vacc], color="#2ec4b6", lw=2.4, label="validación")
    ax.scatter([best_epoch], [history[vacc].iloc[best]], s=90, color="#f4b942",
               edgecolor="white", zorder=5, label=f"mejor ({history[vacc].iloc[best]:.3f})")
    ax.axvline(best_epoch, color="#f4b942", ls=":", lw=1.5)
    ax.set_xlabel("época"); ax.set_ylabel("accuracy")
    ax.set_title("Accuracy por época (checkpoint por val_loss)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "08_cnn_curvas.png")
    plt.show()

    print(f"Mejor época: {best_epoch} · val_loss = {history[vloss].iloc[best]:.4f} · "
          f"val_accuracy = {history[vacc].iloc[best]:.4f}")
    if _hcol("learning rate"):
        lrs = history[_hcol("learning rate")]
        print(f"Learning rate final: {lrs.iloc[-1]:.2e}")
