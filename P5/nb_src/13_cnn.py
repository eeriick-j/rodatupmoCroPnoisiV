# ══════════════════════════════════════════════════════════════════════════
#  3.2 · CNN RESIDUAL COMPACTA: definición y entrenamiento (con caché)
#  La primera ejecución entrena; después se carga models/emotion_cnn.keras
# ══════════════════════════════════════════════════════════════════════════
import tensorflow as tf
import keras
from keras import layers

keras.utils.set_random_seed(CFG["seed"])
print(f"TensorFlow {tf.__version__} · Keras {keras.__version__}")
print("Dispositivos:", [d.device_type for d in tf.config.list_physical_devices()])

WIDTH = 20          # canales base; 20 → ~0,13 M parámetros y ~4 min/época en CPU
DENSE = 96
BLOCKS = 3


def build_cnn(width: int = WIDTH, dense: int = DENSE, blocks: int = BLOCKS) -> keras.Model:
    """CNN residual compacta para 48×48 en escala de grises.

    Bloques residuales con atajo identidad/1×1, BN, dropout creciente y
    aumento de datos suave. Pensada para CPU: pocos canales, mucho sesgo inductivo.
    """
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.07),
        layers.RandomBrightness(0.08),
        layers.RandomContrast(0.06),
    ], name="augment")

    def block(x, filters, dropout):
        y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        y = layers.BatchNormalization()(y)
        y = layers.Activation("relu")(y)
        y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
        y = layers.BatchNormalization()(y)
        if x.shape[-1] != filters:                    # atajo 1×1 para igualar canales
            x = layers.Conv2D(filters, 1, use_bias=False)(x)
            x = layers.BatchNormalization()(x)
        y = layers.Add()([x, y])
        y = layers.Activation("relu")(y)
        return layers.Dropout(dropout)(layers.MaxPooling2D()(y))

    inputs = keras.Input((48, 48, 1), name="face")
    x = aug(inputs)
    x = layers.Conv2D(width, 3, padding="same", use_bias=False, name="stem")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for i in range(blocks):
        x = block(x, width * 2 ** i, 0.20 + 0.07 * i)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(7, activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name="emotion_cnn")


class EpochTimer(keras.callbacks.Callback):
    """Guarda el tiempo real de cada época (para el informe y el presupuesto)."""

    def __init__(self):
        super().__init__()
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self._t0)
        if logs is not None:
            logs["seconds"] = self.times[-1]


MODEL_PATH = MODELS / "emotion_cnn.keras"
HISTORY_CSV = RESULTS / "cnn_history.csv"
TRAIN_META = RESULTS / "cnn_training_meta.json"

# Un modelo de un smoke test (p. ej. 2 épocas / 2 000 imágenes) no sirve para
# la entrega: se rechaza el caché por metadatos, no solo por arquitectura.
_meta = {}
if TRAIN_META.exists():
    try:
        _meta = json.loads(TRAIN_META.read_text(encoding="utf-8"))
    except Exception:
        _meta = {}
_cached_epochs = int(_meta.get("epochs_run", 0) or 0)
_min_epochs = 0 if FAST_DEV else int(CFG["cache_min_epochs"])
# En FAST_DEV cualquier caché vale (el objetivo es probar el flujo); para la
# entrega se exige que NO venga de un smoke test y que tenga épocas suficientes.
_meta_ok = True if FAST_DEV else ((not _meta.get("fast_dev", True))
                                  and _cached_epochs >= max(1, _min_epochs))

_cached_ok = False
if MODEL_PATH.exists() and not CFG["force_train"]:
    try:
        with timed("carga del modelo en caché"):
            model = keras.models.load_model(MODEL_PATH)
        # El caché solo vale si coincide con la arquitectura definida arriba
        _expected = int(build_cnn().count_params())
        _arch_ok = (int(model.count_params()) == _expected
                    and tuple(model.input_shape[1:]) == (48, 48, 1)
                    and int(model.output_shape[-1]) == len(EMOTIONS))
        _cached_ok = _arch_ok and _meta_ok
        if _cached_ok:
            print(f"✅ Modelo cargado de {MODEL_PATH.relative_to(ROOT)} "
                  f"({model.count_params():,} parámetros · {_cached_epochs} épocas)"
                  .replace(",", "."))
            print("   (pon CFG['force_train'] = True para reentrenar desde cero)")
        elif not _arch_ok:
            print(f"⚠️  El modelo en caché no coincide con la arquitectura actual "
                  f"({model.count_params():,} ≠ {_expected:,} parámetros). Se reentrena."
                  .replace(",", "."))
        else:
            print(f"⚠️  El modelo en caché no es válido para la entrega: "
                  f"{_cached_epochs} épocas (mínimo {max(1, _min_epochs)}) · "
                  f"fast_dev={_meta.get('fast_dev', 'desconocido')} · "
                  f"train_limit={_meta.get('train_limit', 'desconocido')}. Se reentrena.")
    except Exception as exc:
        print(f"⚠️  No se pudo cargar el modelo en caché ({exc.__class__.__name__}). "
              f"Se reentrena desde cero.")

if not _cached_ok:
    # Sin historial heredado: CSVLogger añade filas al final del archivo.
    if HISTORY_CSV.exists():
        HISTORY_CSV.unlink()
    # Subconjunto opcional (solo para FAST_DEV)
    n_train = int(CFG.get("train_limit") or len(ytr))
    n_val = int(CFG.get("val_limit") or len(yva))
    rng = np.random.default_rng(CFG["seed"])
    tr_idx = rng.permutation(len(ytr))[:n_train]
    va_idx = rng.permutation(len(yva))[:n_val]

    X_train = Xtr[tr_idx][..., None].astype("float32") / 255.0
    X_val = Xva[va_idx][..., None].astype("float32") / 255.0
    y_train, y_val = ytr[tr_idx], yva[va_idx]

    model = build_cnn()
    model.summary(line_length=104)
    # Keras 3 solo admite label_smoothing en la versión categórica (one-hot)
    model.compile(
        optimizer=keras.optimizers.Adam(CFG["learning_rate"]),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    counts = np.bincount(y_train, minlength=7)
    weights = np.clip(len(y_train) / (7 * np.maximum(counts, 1)), 0.5, 5.0)
    class_weight = ({i: float(w) for i, w in enumerate(weights)}
                    if CFG["use_class_weights"] else None)
    print("Pesos de clase:", {k: round(v, 2) for k, v in (class_weight or {}).items()})
    y_train_1h = keras.utils.to_categorical(y_train, len(EMOTIONS))
    y_val_1h = keras.utils.to_categorical(y_val, len(EMOTIONS))

    timer = EpochTimer()
    callbacks = [
        # Con clases desbalanceadas, val_accuracy premia acertar «neutral»;
        # val_loss selecciona el modelo más útil (y el informe usa macro-F1).
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss",
                                        save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2,
                                          min_lr=5e-6, verbose=1),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(HISTORY_CSV),
        timer,
    ]

    print(f"\n▶ Entrenando {n_train:,} imágenes · val {n_val:,} · "
          f"{CFG['epochs']} épocas máx. · batch {CFG['batch_size']}".replace(",", "."))
    print("  La primera época incluye la compilación; las siguientes son más rápidas.\n")
    t0 = time.perf_counter()
    hist = model.fit(
        X_train, y_train_1h,
        validation_data=(X_val, y_val_1h),
        epochs=CFG["epochs"],
        batch_size=CFG["batch_size"],
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    train_minutes = (time.perf_counter() - t0) / 60
    print(f"\n⏱  Entrenamiento: {train_minutes:.1f} min "
          f"({np.mean(timer.times):.0f} s/época de media)")

    model = keras.models.load_model(MODEL_PATH)   # mejor checkpoint por val_loss
    save_json("cnn_training_meta.json", {
        "params": int(model.count_params()),
        "model_mb": MODEL_PATH.stat().st_size / 1e6,
        "width": WIDTH, "dense": DENSE, "blocks": BLOCKS,
        "epochs_configured": CFG["epochs"],
        "epochs_run": int(len(timer.times)),
        "seconds_per_epoch": float(np.mean(timer.times)) if timer.times else None,
        "batch_size": CFG["batch_size"],
        "learning_rate": CFG["learning_rate"],
        "train_minutes": train_minutes,
        "class_weight": class_weight,
        "fast_dev": FAST_DEV,
        "train_limit": CFG.get("train_limit"),
        "val_limit": CFG.get("val_limit"),
        "monitor": "val_loss",
        "keras": keras.__version__, "tensorflow": tf.__version__,
        "input_shape": [48, 48, 1], "classes": EMOTIONS,
    })
    print(f"💾 Modelo guardado en {MODEL_PATH.relative_to(ROOT)} "
          f"({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")

history = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else None
if history is not None:
    print(f"Historial disponible: {len(history)} épocas · columnas: {list(history.columns)}")
