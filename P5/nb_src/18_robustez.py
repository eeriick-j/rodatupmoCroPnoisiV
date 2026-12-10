# ══════════════════════════════════════════════════════════════════════════
#  3.6 · EXTRA · ROBUSTEZ ANTE DEGRADACIONES (¿aguanta el mundo real?)
# ══════════════════════════════════════════════════════════════════════════
def degrade(images, kind):
    if kind == "clean":
        return images
    out = images.copy()
    if kind == "blur":
        out = np.stack([cv2.GaussianBlur(im, (3, 3), 0.9) for im in out])
    elif kind == "oscura":
        out = np.clip((out.astype(np.float32) / 255.0) ** 1.8 * 255, 0, 255).astype(np.uint8)
    elif kind == "ruido":
        rng = np.random.default_rng(0)
        noisy = out.astype(np.float32) + rng.normal(0, 18, out.shape)
        out = np.clip(noisy, 0, 255).astype(np.uint8)
    elif kind == "baja resolución":
        small = np.stack([cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA) for im in out])
        out = np.stack([cv2.resize(im, (48, 48), interpolation=cv2.INTER_LINEAR) for im in small])
    elif kind == "mascarilla":
        out[:, 30:, :] = 0          # oculta la mitad inferior (boca/mentón)
    return out


conditions = ["clean", "blur", "oscura", "ruido", "baja resolución", "mascarilla"]
rob_rows, examples = [], []
rob_collapsed = False
for cond in conditions:
    Xc_deg = degrade(Xte, cond)
    pr = model.predict(Xc_deg[..., None].astype("float32") / 255.0, batch_size=512, verbose=0).argmax(1)
    n_pred = int(len(np.unique(pr)))
    if n_pred < 2:
        rob_collapsed = True
    rob_rows.append({
        "Condición": cond,
        "Accuracy": accuracy_score(yte, pr),
        "macro-F1": f1_score(yte, pr, average="macro"),
        "clases pred.": n_pred,
        "caída acc.": 0.0,
    })
    examples.append(Xc_deg[0])

rob = pd.DataFrame(rob_rows)
rob["caída acc."] = rob["Accuracy"].iloc[0] - rob["Accuracy"]
display(rob.style.hide(axis="index").format({"Accuracy": "{:.3f}", "macro-F1": "{:.3f}",
                                             "caída acc.": "{:+.3f}"}))
rob.to_csv(RESULTS / "robustez.csv", index=False)
save_json("robustez.json", rob.to_dict(orient="records"))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
ax.bar(rob["Condición"], rob["Accuracy"], color=["#2ec4b6"] + ["#f4b942"] * 5, width=0.65)
for i, v in enumerate(rob["Accuracy"]):
    ax.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=9, color=INK)
ax.set_ylim(0, max(0.8, rob["Accuracy"].max() * 1.2))
ax.set_ylabel("accuracy")
ax.set_title("Rendimiento bajo degradaciones")
ax.tick_params(axis="x", rotation=18)
ax.grid(axis="x", visible=False)

ax = axes[1]
ax.axis("off")
thumbs = [cv2.resize(im, (100, 100), interpolation=cv2.INTER_NEAREST) for im in examples]
strip = np.hstack(thumbs)
ax.imshow(strip, cmap="gray", vmin=0, vmax=255)
for i, cond in enumerate(conditions):
    ax.text(i * 100 + 50, 108, cond, ha="center", fontsize=7.5, color=INK)
ax.set_title("Misma cara, seis condiciones")
fig.tight_layout()
save_fig(fig, "12_robustez.png")
plt.show()

if rob_collapsed:
    print("⚠️ El modelo ha colapsado (predice menos de 2 clases en alguna condición); "
          "la tabla de robustez no es interpretable.")
else:
    print(f"Caída máxima: {rob['caída acc.'].max():.3f} puntos de accuracy "
          f"({rob.loc[rob['caída acc.'].idxmax(), 'Condición']}).")
    # Lectura generada a partir de la propia tabla, no de suposiciones.
    worst_i = int(rob["caída acc."].idxmax())
    worst = rob.iloc[worst_i]
    least_i = int(rob["caída acc."].idxmin())
    least = rob.iloc[least_i]
    print(f"Condición más dañina: {worst['Condición']} "
          f"(acc {worst['Accuracy']:.3f}, caída {worst['caída acc.']:+.3f}).")
    print(f"Condición más benigna: {least['Condición']} "
          f"(acc {least['Accuracy']:.3f}, caída {least['caída acc.']:+.3f}).")
    if rob["caída acc."].max() < 0.02:
        print("No hay una degradación apreciable con estas condiciones: "
              "el modelo es estable, pero tampoco se puede afirmar que gane robustez.")
    else:
        print("La lectura debe acompañarse del intervalo de confianza del test; "
              "las diferencias pequeñas no son concluyentes con n=%d." % len(yte))
