# ══════════════════════════════════════════════════════════════════════════
#  0 · CONFIGURACIÓN GLOBAL, RUTAS Y ESTILO
#  Todo lo que se puede tocar está aquí. El resto del cuaderno lo consume.
# ══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import os
import random
import sys
import time
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import hashlib
import shutil
import tempfile
import unicodedata

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.patches import FancyBboxPatch


# ── Raíz del proyecto (funciona aunque el cuaderno se abra desde otra carpeta)
def _find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "material_original").is_dir() and (p / "faces").is_dir():
            return p
        if (p / "P5" / "material_original").is_dir():
            return p / "P5"
    return start


ROOT = _find_root(Path.cwd().resolve())
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
MATERIAL = ROOT / "material_original"
FACES = ROOT / "faces"
IMAGES = ROOT / "images"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DEMOS = RESULTS / "demos"
for _d in (PROCESSED, MODELS, RESULTS, FIGURES, DEMOS):
    _d.mkdir(parents=True, exist_ok=True)


# ── Interruptor rápido: 2 épocas / 2 000 muestras para probar el flujo
FAST_DEV = False

CFG = {
    "seed": 42,
    "epochs": 18,               # presupuesto de épocas (early stopping decide)
    "batch_size": 128,
    "learning_rate": 1e-3,
    "train_limit": None,        # límite opcional de muestras (solo FAST_DEV)
    "val_limit": None,
    "classical_samples": 12_000,  # subconjunto estratificado para los baselines
    "deepface_samples": 300,      # test para DeepFace (n pequeño → se reporta IC95)
    "ravdess_max_clips": 120,     # clips de RAVDESS evaluados (cross-dataset)
    "cache_min_epochs": 8,        # un .keras con menos épocas se considera smoke test
    "demo_fps": 10,
    "demo_max_seconds": 28,
    "force_train": False,         # True → reentrena aunque exista el .keras
    "use_class_weights": True,
}
if FAST_DEV:
    CFG.update(epochs=2, train_limit=2_000, val_limit=800,
               classical_samples=2_000, deepface_samples=8,
               ravdess_max_clips=16, demo_fps=6)


# ── Semillas: Python, NumPy y (más tarde) Keras
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed(CFG["seed"])


# ── Paleta y taxonomía de emociones (una sola fuente de verdad)
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMO_ES = {
    "angry": "Enfado", "disgust": "Asco", "fear": "Miedo", "happy": "Alegría",
    "sad": "Tristeza", "surprise": "Sorpresa", "neutral": "Neutro",
}
EMO_ICON = {
    "angry": "!", "disgust": "~", "fear": "?", "happy": "^",
    "sad": "v", "surprise": "!!", "neutral": "·",
}
EMO_COLOR = {
    "angry": "#e4572e", "disgust": "#7fa650", "fear": "#7b6cf6",
    "happy": "#f2b134", "sad": "#3f7cac", "surprise": "#e0568a",
    "neutral": "#7d8ca3",
}
REACTION = {
    "angry": "Respira: 4 s dentro · 7 s fuera",
    "disgust": "Algo aquí no sienta bien…",
    "fear": "Tranquilo, solo es una demo",
    "happy": "¡Esa sonrisa ilumina la sala!",
    "sad": "Un abrazo virtual para ti",
    "surprise": "¡No te lo esperabas!",
    "neutral": "Modo zen activado",
}

INK = "#16233d"
MUTED = "#6b7a90"
ACCENT = "#4c6fff"
GOLD = "#f4b942"


def bgr(hex_color: str) -> tuple[int, int, int]:
    """Convierte #RRGGBB a BGR (orden de OpenCV)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


# ── Estilo de figuras
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#c9d3e3",
    "axes.labelcolor": "#243149",
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e3e9f3",
    "grid.linewidth": 0.8,
    "xtick.color": "#5a6b85",
    "ytick.color": "#5a6b85",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


# ── Utilidades transversales
@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    yield
    print(f"⏱  {label}: {time.perf_counter() - t0:.1f} s")


def save_fig(fig, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path


def save_json(name: str, obj: dict) -> Path:
    path = RESULTS / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)
    return path


def imread(path, flags=cv2.IMREAD_COLOR):
    """``cv2.imread`` falla con rutas no ASCII en Windows; ``imdecode`` no."""
    p = Path(path)
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
        if buf.size:
            img = cv2.imdecode(buf, flags)
            if img is not None:
                return img
    except Exception:
        pass
    return cv2.imread(str(p), flags)


def imwrite(path, img) -> bool:
    """Escritura robusta frente a rutas con acentos."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", img)
    if not ok:
        return False
    buf.tofile(str(p))
    return True


# ── Rutas ASCII para APIs C++ (OpenCV FileStorage, MediaPipe) ─────────────
_ASCII_DIR = Path(tempfile.gettempdir()) / "p5_ascii"
_ASCII_CACHE: dict[str, str] = {}
_ASCII_ANNOUNCED = False


def ascii_path(path) -> str:
    """Devuelve una ruta que las APIs C++ puedan abrir.

    En Windows, si la ruta del proyecto contiene caracteres no ASCII (p. ej. «4º»),
    ``CascadeClassifier``, ``readNetFromCaffe`` y MediaPipe fallan aunque el archivo
    exista. Se copia una vez a ``%TEMP%`` y se usa esa ruta.
    """
    global _ASCII_ANNOUNCED
    src = Path(path).resolve()
    key = str(src)
    if key in _ASCII_CACHE:
        return _ASCII_CACHE[key]
    try:
        key.encode("ascii")
        out = key
    except UnicodeEncodeError:
        dst_dir = _ASCII_DIR / hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        if not _ASCII_ANNOUNCED:
            print(f"ℹ️  Ruta con acentos: los modelos C++ se cargan desde {dst_dir}")
            _ASCII_ANNOUNCED = True
        out = str(dst)
    _ASCII_CACHE[key] = out
    return out


def show_images(images, titles=None, cols=3, figsize=None, cmap=None, titlesize=10):
    n = len(images)
    if n == 0:
        print("ℹ️  Sin imágenes que mostrar.")
        return None
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    figsize = figsize or (3.6 * cols, 3.1 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= n:
            continue
        img = images[i]
        if img.ndim == 2:
            ax.imshow(img, cmap=cmap or "gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if titles:
            ax.set_title(titles[i], fontsize=titlesize, color=INK, pad=6)
    fig.tight_layout()
    return fig


# ── Texto ASCII para OpenCV ───────────────────────────────────────────────
# FONT_HERSHEY_* solo pinta ASCII: las tildes y «¡ ¿ … · » salían como «?».
_CHAR_MAP = {
    "…": "...", "·": "-", "¡": "!", "¿": "?", "–": "-", "—": "-",
    "“": '"', "”": '"', "‘": "'", "’": "'", "€": "EUR", "º": "o", "ª": "a",
    "→": "->", "≈": "~", "≥": ">=", "≤": "<=",
}


def ascii_text(text) -> str:
    """Normaliza a ASCII para que OpenCV pueda dibujar el texto completo."""
    text = str(text)
    for bad, good in _CHAR_MAP.items():
        text = text.replace(bad, good)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.encode("ascii", "replace").decode("ascii")


def put_text(img, text, org, size=0.6, color=(255, 255, 255), thickness=2, shadow=True):
    """Texto legible sobre cualquier fondo (sombra + trazo).

    Normaliza a ASCII: ``ALEGRÍA`` → ``ALEGRIA``, ``Colócate…`` → ``Colocate...``.
    """
    text = ascii_text(text)
    if shadow:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, size, (0, 0, 0),
                    thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, size, color,
                thickness, cv2.LINE_AA)


def panel(img, x1, y1, x2, y2, color=(16, 24, 40), alpha=0.72, radius=14):
    """Rectángulo redondeado semitransparente."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    return img


# ── Versiones (sin importar TensorFlow, que tarda ~30-40 s en frío)
from importlib.metadata import PackageNotFoundError, version


def _ver(pkg: str) -> str:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "—"


versions = pd.DataFrame({
    "Componente": ["Python", "NumPy", "pandas", "OpenCV", "scikit-learn",
                   "scikit-image", "Matplotlib", "TensorFlow", "Keras",
                   "MediaPipe", "DeepFace", "MTCNN"],
    "Versión": [sys.version.split()[0], np.__version__, pd.__version__,
                cv2.__version__, _ver("scikit-learn"), _ver("scikit-image"),
                matplotlib.__version__, _ver("tensorflow-cpu"), _ver("keras"),
                _ver("mediapipe"), _ver("deepface"), _ver("mtcnn")],
})

print(f"📁 Proyecto: {ROOT}")
print(f"🧪 Modo: {'FAST_DEV (prueba rápida)' if FAST_DEV else 'COMPLETO (entrega)'}")
display(versions.style.hide(axis="index").set_properties(**{"text-align": "left"}))
