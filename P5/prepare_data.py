"""Prepara datos y modelos auxiliares de la P5 (no entrena nada).

    python prepare_data.py            # verifica y completa lo que falte
    python prepare_data.py --force-fer  # reconstruye el .npz desde los parquet

Pasos:
  1. Reconstruye la partición OFICIAL de FER2013 (columna ``Usage``) → npz.
  2. Extrae RAVDESS si solo hay .zip.
  3. Copia/descarga MediaPipe, SSD-ResNet10 y las cascadas Haar.
  4. Comprueba que el cuaderno tenga todo lo necesario.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
DATA, RAW, PROCESSED = ROOT / "data", ROOT / "data" / "raw", ROOT / "data" / "processed"
MODELS, MATERIAL = ROOT / "models", ROOT / "material_original"
NPZ = PROCESSED / "fer2013_oficial.npz"

MP_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
           "face_landmarker/float16/1/face_landmarker.task")
DNN_URL = ("https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
           "res10_300x300_ssd_iter_140000.caffemodel")
PROTO_URL = ("https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/"
             "face_detector/deploy.prototxt")
HAAR = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml",
        "haarcascade_profileface.xml", "haarcascade_eye_tree_eyeglasses.xml",
        "haarcascade_eye.xml", "haarcascade_smile.xml"]


def _pixels(series) -> np.ndarray:
    return np.stack([np.asarray(str(s).split(), dtype=np.uint8).reshape(48, 48)
                     for s in series])


def build_fer(force=False) -> bool:
    if NPZ.exists() and not force:
        with np.load(NPZ) as d:
            print(f"✓ FER2013 ya preparado: train {d['Xtr'].shape[0]:,} · "
                  f"val {d['Xva'].shape[0]:,} · test {d['Xte'].shape[0]:,}".replace(",", "."))
        return True

    files = sorted((RAW / "fer2013").glob("*.parquet"))
    csvs = sorted((RAW / "fer2013").glob("*.csv"))
    if files:
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        if "sample_id" in df.columns:
            df = df.drop_duplicates("sample_id")
        src = f"{len(files)} parquet"
    elif csvs:
        df = pd.read_csv(csvs[0])
        src = csvs[0].name
    else:
        print("✗ No hay FER2013 en data/raw/fer2013/.")
        print("  Descarga 'FER-2013' de Kaggle y deja fer2013.csv (o los parquet) ahí.")
        return False

    X, y = _pixels(df["pixels"].values), df["emotion"].values.astype(np.int64)
    if "Usage" in df.columns:
        u = df["Usage"].values
        tr, va, te = u == "Training", u == "PublicTest", u == "PrivateTest"
        print("✓ Partición oficial detectada (Usage)")
    else:
        print("⚠ Sin columna Usage: se usa 80/10/10 aleatorio (no recomendado).")
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(y))
        n_tr, n_va = int(0.8 * len(y)), int(0.1 * len(y))
        mask = np.zeros(len(y), bool)
        tr = mask.copy(); tr[idx[:n_tr]] = True
        va = mask.copy(); va[idx[n_tr:n_tr + n_va]] = True
        te = mask.copy(); te[idx[n_tr + n_va:]] = True

    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, Xtr=X[tr], ytr=y[tr], Xva=X[va], yva=y[va],
                        Xte=X[te], yte=y[te])
    print(f"✓ npz creado desde {src}: train {tr.sum():,} · val {va.sum():,} · "
          f"test {te.sum():,}".replace(",", "."))
    return True


def extract_ravdess() -> None:
    root = RAW / "ravdess"
    if (root / "extracted").exists():
        n = len(list((root / "extracted").glob("Actor_*/*.mp4")))
        print(f"✓ RAVDESS extraído ({n} clips)")
        return
    zips = sorted(root.glob("*.zip")) if root.exists() else []
    if not zips:
        print("⚠ RAVDESS no encontrado: las demos de vídeo se omitirán solas.")
        return
    print(f"… extrayendo {zips[0].name}")
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(root / "extracted")


def _download(url: str, dst: Path, min_bytes: int) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        print(f"… descargando {dst.name}")
        urlretrieve(url, tmp)
        if tmp.stat().st_size < min_bytes:
            raise IOError("archivo incompleto")
        tmp.replace(dst)
        return True
    except Exception as exc:
        print(f"  ⚠ {dst.name}: {exc}")
        tmp.unlink(missing_ok=True)
        return False


def ensure_models() -> None:
    mp = MODELS / "mediapipe" / "face_landmarker.task"
    legacy = ROOT / "face_landmarker.task"
    if not mp.exists() and legacy.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy, mp)
    if not mp.exists():
        _download(MP_URL, mp, 1_000_000)

    dnn = MODELS / "dnn"
    for name, url in [("res10_300x300_ssd_iter_140000.caffemodel", DNN_URL),
                      ("deploy.prototxt.txt", PROTO_URL)]:
        dst, src = dnn / name, MATERIAL / name
        if not dst.exists() and src.exists():
            dnn.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if not dst.exists():
            _download(url, dst, 10_000)

    haar = MODELS / "haarcascades"
    haar.mkdir(parents=True, exist_ok=True)
    import cv2
    for name in HAAR:
        dst = haar / name
        if not dst.exists():
            src = Path(cv2.data.haarcascades) / name
            if src.exists():
                shutil.copy2(src, dst)


def report() -> bool:
    clips = list((RAW / "ravdess" / "extracted").glob("Actor_*/*.mp4"))
    rows = [
        ("FER2013 (npz)", NPZ.exists(), NPZ.name if NPZ.exists() else "falta"),
        ("RAVDESS", bool(clips), f"{len(clips)} clips"),
        ("MediaPipe", (MODELS / "mediapipe" / "face_landmarker.task").exists(), "478 puntos"),
        ("SSD-ResNet10", (MODELS / "dnn" / "res10_300x300_ssd_iter_140000.caffemodel").exists(), "dnn"),
        ("Cascadas Haar", len(list((MODELS / "haarcascades").glob("*.xml"))) >= 6,
         f"{len(list((MODELS / 'haarcascades').glob('*.xml')))} xml"),
    ]
    print("\nEstado:")
    for name, ok, detail in rows:
        print(f"  {'✓' if ok else '✗'} {name:<16} {detail}")
    missing = [n for n, ok, _ in rows if not ok]
    if missing:
        print(f"\nFaltan: {', '.join(missing)}. Revisa README.md → «Datos y modelos».")
        return False
    print("\nTodo listo. Abre P5_biometria_facial.ipynb.")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-fer", action="store_true", help="reconstruir el npz")
    args = ap.parse_args()
    for d in (PROCESSED, MODELS, ROOT / "results"):
        d.mkdir(parents=True, exist_ok=True)
    ok = build_fer(args.force_fer)
    extract_ravdess()
    ensure_models()
    ok = report() and ok
    sys.exit(0 if ok else 1)
