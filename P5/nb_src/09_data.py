# ══════════════════════════════════════════════════════════════════════════
#  2.1 · CARGA DE FER2013  (npz → parquet → csv → descarga)
# ══════════════════════════════════════════════════════════════════════════
FER_CACHE = PROCESSED / "fer2013_oficial.npz"
FER_SPLITS = ["Xtr", "ytr", "Xva", "yva", "Xte", "yte"]


def _pixels_to_array(series) -> np.ndarray:
    return np.stack([
        np.asarray(str(s).split(), dtype=np.uint8).reshape(48, 48)
        for s in series
    ])


def _from_parquet():
    files = sorted((RAW / "fer2013").glob("*.parquet"))
    if len(files) != 3:
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates("sample_id")
    X = _pixels_to_array(df["pixels"].values)
    y = df["emotion"].values.astype(np.int64)
    usage = df["Usage"].values
    masks = {s: usage == s for s in ("Training", "PublicTest", "PrivateTest")}
    return (X[masks["Training"]], y[masks["Training"]],
            X[masks["PublicTest"]], y[masks["PublicTest"]],
            X[masks["PrivateTest"]], y[masks["PrivateTest"]])


def _from_csv(path: Path):
    df = pd.read_csv(path)
    X = _pixels_to_array(df["pixels"].values)
    y = df["emotion"].values.astype(np.int64)
    usage = df["Usage"].values
    masks = {s: usage == s for s in ("Training", "PublicTest", "PrivateTest")}
    return (X[masks["Training"]], y[masks["Training"]],
            X[masks["PublicTest"]], y[masks["PublicTest"]],
            X[masks["PrivateTest"]], y[masks["PrivateTest"]])


def _download_fer():
    """Último recurso: Kaggle vía kagglehub. Requiere internet y ~300 MB."""
    try:
        import kagglehub
    except ImportError:
        print("ℹ️  Sin datos locales y sin kagglehub. Instala con: pip install kagglehub")
        print("   O descarga 'FER-2013' de Kaggle y deja fer2013.csv en data/raw/fer2013/.")
        return None
    try:
        base = Path(kagglehub.dataset_download("deadskull7/fer2013"))
        csv = next(base.rglob("fer2013.csv"))
        return _from_csv(csv)
    except Exception as exc:
        print(f"ℹ️  No se pudo descargar FER2013 automáticamente: {exc}")
        print("   Descárgalo de Kaggle y coloca fer2013.csv en data/raw/fer2013/.")
        return None


def load_fer2013():
    if FER_CACHE.exists():
        d = np.load(FER_CACHE)
        data = {k: d[k] for k in FER_SPLITS}
        source = "npz cacheado"
    else:
        raw = _from_parquet()
        if raw is not None:
            source = "parquet (Usage oficial)"
        else:
            csvs = sorted((RAW / "fer2013").glob("*.csv"))
            raw = _from_csv(csvs[0]) if csvs else _download_fer()
            source = "csv (Usage oficial)"
        if raw is None:
            raise FileNotFoundError(
                "No encuentro FER2013. Coloca train/validation/test.parquet o "
                "fer2013.csv en data/raw/fer2013/ y vuelve a ejecutar esta celda.")
        data = dict(zip(FER_SPLITS, raw))
        np.savez_compressed(FER_CACHE, **data)
    return data, source


FER, FER_SOURCE = load_fer2013()
Xtr, ytr = FER["Xtr"], FER["ytr"]
Xva, yva = FER["Xva"], FER["yva"]
Xte, yte = FER["Xte"], FER["yte"]

print(f"Origen: {FER_SOURCE}")
print(f"train {Xtr.shape} · val {Xva.shape} · test {Xte.shape}")
for name, yy in [("train", ytr), ("val", yva), ("test", yte)]:
    dist = np.bincount(yy, minlength=7)
    print(f"{name:<5}", dict(zip(EMOTIONS, dist.tolist())))

stats = {
    "source": FER_SOURCE,
    "splits": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte))},
    "class_counts": {s: np.bincount(y, minlength=7).tolist()
                     for s, y in [("train", ytr), ("val", yva), ("test", yte)]},
    "pixel_mean_0_1": float(Xtr.mean() / 255),
    "pixel_std_0_1": float(Xtr.std() / 255),
    "image_shape": list(Xtr.shape[1:]),
}
save_json("fer2013_stats.json", stats)
print("Media/desviación de píxeles (train): "
      f"{stats['pixel_mean_0_1']:.3f} / {stats['pixel_std_0_1']:.3f}")
