"""Genera P5_compartir.ipynb: el cuaderno de la P5 listo para una máquina limpia.

Uso:
    python scripts/hacer_notebook_compartir.py

El cuaderno resultante es el mismo de la entrega más tres celdas al principio:
  1. Instrucciones de instalación y ejecución.
  2. Comprobación de dependencias (sin importar nada pesado).
  3. Preparación local: crea faces/ con las 3 fotos de prueba embebidas y,
     opcionalmente, descarga RAVDESS.

El resto de recursos ya los baja el propio cuaderno:
  * MediaPipe + SSD-ResNet10 + cascadas Haar → celda 0.1
  * FER2013 (Kaggle vía kagglehub)             → celda 2.1
  * Pesos de DeepFace                          → celda 3.5 (opcional)

Se puede ejecutar también dentro de la carpeta P5: detecta los recursos que ya
existen y no descarga nada.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

try:  # consola Windows en cp1252 → no romper con emojis
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "P5_biometria_facial.ipynb"
OUT = ROOT / "P5_compartir.ipynb"
FACE_FILES = ["face.jpg", "face2.jpg", "happy.jpg"]


def _b64(path: Path, width: int = 96) -> str:
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return "\n".join(raw[i:i + width] for i in range(0, len(raw), width))


def _md(text: str, cid: str) -> dict:
    return {"cell_type": "markdown", "id": cid, "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str, cid: str) -> dict:
    return {"cell_type": "code", "id": cid, "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = r"""
# P5 · Biometría facial — cuaderno autónomo

Este archivo contiene **todo el cuaderno de la P5** y está preparado para ejecutarse en una
máquina limpia: no hace falta la carpeta del proyecto. La primera vez crea `faces/`, descarga
los modelos auxiliares y el corpus, y entrena la CNN.

## Requisitos

| | |
|:--|:--|
| Python | **3.10 – 3.12** (probado con 3.11.9). En 3.13 TensorFlow 2.18 no instala |
| Disco | ~5 GB libres (entorno ~2,5 GB + FER2013 ~0,4 GB + resultados) |
| Red | Solo la primera vez (modelos ~15 MB, FER2013 ~300 MB) |
| Hardware | CPU. No hace falta GPU ni cámara |
| Sistema | Windows / Linux x86_64, o macOS Apple Silicon |

## 1 · Instalar dependencias (una sola vez)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install jupyterlab tensorflow-cpu==2.18.1 keras==3.15.1 mediapipe==1.2.3 opencv-python==4.12.0.88 mtcnn==1.0.0 retina-face==0.0.19 deepface==0.0.105 numpy==2.0.2 pandas==3.1.1 scipy==1.17.1 scikit-learn==1.9.1 scikit-image==0.26.0 pyarrow==26.0.1 matplotlib==3.11.2 seaborn==0.13.2 pillow==13.0.0 imageio==2.38.2 imageio-ffmpeg==0.8.2 kagglehub tqdm requests
```

> En **macOS** sustituye `tensorflow-cpu==2.18.1` por `tensorflow==2.18.1`.
>
> La celda *0.0 · Comprobación de dependencias* te dice exactamente qué falta y te imprime
> el comando con la ruta del Python correcto.

## 2 · Ejecutar

Deja el `.ipynb` en una carpeta **con permisos de escritura**: ahí creará `data/`, `models/`,
`results/` y `faces/`.

```bash
jupyter lab P5_compartir.ipynb
```

`Run → Run All Cells`. Tiempos orientativos en CPU de 4 núcleos:

| Bloque | Primera vez | Siguientes |
|:--|--:|--:|
| Detección, EDA y clásicos | 3–5 min | 3–5 min |
| Entrenamiento CNN (18 épocas máx.) | 60–75 min | 5 s (carga `.keras`) |
| Evaluación, robustez y DeepFace | 3–6 min | 3–6 min |
| Demos (MP4 + GIF) | 2–3 min | 2–3 min |
| **Total** | **≈ 70–90 min** | **≈ 10 min** |

La segunda vez reutiliza `models/emotion_cnn.keras`. Un modelo de `FAST_DEV` (2 épocas) se
rechaza solo: si lo pruebas en rápido, la siguiente ejecución completa reentrena.

> **Atajo:** si recibes además `emotion_cnn.keras`, colócalo en `models/` (junto al cuaderno)
> antes de ejecutar. El cuaderno lo cargará y se saltará el entrenamiento (~10 min en total).
> Solo acepta modelos con ≥ 8 épocas; uno de prueba se rechaza y reentrena.

## 3 · Qué se descarga y qué puedes desactivar

- **FER2013** (~300 MB): automático con `kagglehub`. Si falla, descarga `fer2013.csv` de
  Kaggle y déjalo en `data/raw/fer2013/`.
- **MediaPipe + SSD-ResNet10 + Haar** (~15 MB): automático en la celda `0.1`.
- **DeepFace** (~40 MB): opcional; sin internet la sección `3.5` se omite sola.
- **RAVDESS** (~527 MB): **no** se descarga por defecto. Para generar los vídeos, pon
  `DESCARGAR_RAVDESS = True` en la celda `0.0.1`. Sin RAVDESS las demos de vídeo se omiten
  y el resto del cuaderno funciona igual.
- **`FAST_DEV = True`** en la celda `0 · Configuración global`: prueba de ~5 min con
  métricas malas. Vuelve a `False` para la ejecución buena.

> Los vídeos de la entrega ya están generados en `results/demos/` si ejecutas esto dentro
> de la carpeta original del proyecto.
"""

DEPS = r"""
# ══════════════════════════════════════════════════════════════════════════
#  0.0 · COMPROBACIÓN DE DEPENDENCIAS  (ejecuta esta celda la primera vez)
#  No importa nada pesado: solo comprueba que los paquetes estén instalados.
# ══════════════════════════════════════════════════════════════════════════
import importlib.util
import sys

REQUIRED = {
    "tensorflow": "tensorflow-cpu==2.18.1",
    "keras": "keras==3.15.1",
    "cv2": "opencv-python==4.12.0.88",
    "mediapipe": "mediapipe==1.2.3",
    "mtcnn": "mtcnn==1.0.0",
    "numpy": "numpy==2.0.2",
    "pandas": "pandas==3.1.1",
    "sklearn": "scikit-learn==1.9.1",
    "skimage": "scikit-image==0.26.0",
    "matplotlib": "matplotlib==3.11.2",
    "seaborn": "seaborn==0.13.2",
    "PIL": "pillow==13.0.0",
    "kagglehub": "kagglehub",
}
OPTIONAL = {
    "deepface": "deepface==0.0.105",
}

missing = [pkg for mod, pkg in REQUIRED.items()
           if importlib.util.find_spec(mod) is None]
optional = [pkg for mod, pkg in OPTIONAL.items()
            if importlib.util.find_spec(mod) is None]

print(f"Python {sys.version.split()[0]} · {sys.executable}")
if sys.version_info >= (3, 13):
    print("⚠️  TensorFlow 2.18 no soporta Python 3.13: usa 3.11 o 3.12.")

if missing:
    print("\n❌ Faltan dependencias obligatorias:")
    for pkg in missing:
        print("   -", pkg)
    print("\nEjecuta esto en una terminal (mismo Python) y reinicia el kernel:\n")
    print(f'"{sys.executable}" -m pip install ' + " ".join(missing))
    raise RuntimeError("Instala las dependencias y vuelve a ejecutar el cuaderno.")

if optional:
    print("ℹ️  Opcionales que faltan (el cuaderno sigue sin ellos):",
          ", ".join(optional))
print("✅ Dependencias obligatorias presentes.")
"""

BOOT_MD = r"""
## 0.0.1 · Preparación local (automática)

Crea `faces/` con las tres fotos de prueba que usan el benchmark y los prototipos, para que
el cuaderno no dependa de la carpeta original. Si ya existen, no las toca.

Aquí también está el interruptor de RAVDESS:

```python
DESCARGAR_RAVDESS = False   # True → baja Actor_01 (~527 MB) y permite generar los vídeos
```

Los modelos auxiliares (MediaPipe, SSD, Haar) se descargan en la celda siguiente, y FER2013
en la sección 2.1.
"""

BOOT = r"""
# ══════════════════════════════════════════════════════════════════════════
#  0.0.1 · PREPARACIÓN LOCAL: faces/ + (opcional) RAVDESS
# ══════════════════════════════════════════════════════════════════════════
import base64
import urllib.request
from pathlib import Path

DESCARGAR_RAVDESS = False      # True → baja Actor_01 (~527 MB) para generar los vídeos


def _project_root() -> Path:
    start = Path.cwd().resolve()
    for p in [start, *start.parents]:
        if (p / "material_original").is_dir() and (p / "faces").is_dir():
            return p
        if (p / "P5" / "material_original").is_dir():
            return p / "P5"
    return start


ROOT = _project_root()
(ROOT / "faces").mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "raw" / "ravdess").mkdir(parents=True, exist_ok=True)

# Tres fotos de prueba embebidas (las mismas de faces/ en el proyecto original).
FACES_B64 = {
__FACES__
}

print(f"📁 Proyecto: {ROOT}")
for _name, _b64 in FACES_B64.items():
    _p = ROOT / "faces" / _name
    if _p.exists():
        print(f"   · faces/{_name} ya existe")
    else:
        _p.write_bytes(base64.b64decode(_b64))
        print(f"   ✓ faces/{_name}")

_RAV_ZIP = ROOT / "data" / "raw" / "ravdess" / "Video_Speech_Actor_01.zip"
if DESCARGAR_RAVDESS and not _RAV_ZIP.exists():
    _url = ("https://zenodo.org/records/1188976/files/"
            "Video_Speech_Actor_01.zip?download=1")
    print("… descargando RAVDESS Actor_01 (~527 MB)")
    urllib.request.urlretrieve(_url, _RAV_ZIP)
    print(f"   ✓ {_RAV_ZIP.name}")
elif not DESCARGAR_RAVDESS:
    print("ℹ️  RAVDESS no se descarga: las demos de vídeo se omitirán.")
    print("   Pon DESCARGAR_RAVDESS = True si quieres generarlas.")

print("\n✅ Preparación local lista.")
"""


def _patch_env_check(cells: list[dict]) -> None:
    """En el cuaderno autónomo, FER2013 aún no está: lo baja la sección 2.1.

    Se acepta también el CSV local y se evita el aviso de «falta un recurso
    imprescindible» cuando el corpus simplemente está pendiente de descarga.
    """
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "AUDITORÍA DEL ENTORNO" not in src:
            continue
        src = src.replace(
            'fer_npz = PROCESSED / "fer2013_oficial.npz"',
            'fer_npz = PROCESSED / "fer2013_oficial.npz"\n'
            'fer_csv = list((RAW / "fer2013").glob("*.csv"))',
        )
        src = src.replace(
            '    ("FER2013 (parquet)", len(fer_parquet) == 3 or fer_npz.exists(),\n'
            '     f"{len(fer_parquet)} parquet" if not fer_npz.exists() else "npz cacheado"),',
            '    ("FER2013", len(fer_parquet) == 3 or fer_npz.exists() or bool(fer_csv),\n'
            '     "npz cacheado" if fer_npz.exists()\n'
            '     else (f"{len(fer_parquet)} parquet" if fer_parquet\n'
            '           else ("csv local" if fer_csv else "se descarga en 2.1"))),',
        )
        src = src.replace(
            'faltan = status[(~status["OK"]) & (~status["Recurso"].isin(opcionales))]',
            'faltan = status[(~status["OK"]) & (~status["Recurso"].isin(opcionales))\n'
            '                & (status["Recurso"] != "FER2013")]',
        )
        cell["source"] = src.splitlines(keepends=True)
        return
    print("⚠️  No encontré la celda de auditoría del entorno; no se parchea.")


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"No encuentro {SRC}")
    for name in FACE_FILES:
        if not (ROOT / "faces" / name).exists():
            raise SystemExit(f"Falta faces/{name} para embeberlo")

    faces = ",\n".join(
        f'    "{name}": """\n{_b64(ROOT / "faces" / name)}\n"""'
        for name in FACE_FILES
    )
    boot = BOOT.replace("__FACES__", faces)

    nb = json.loads(SRC.read_text(encoding="utf-8"))
    nb["cells"] = [
        _md(INTRO, "pre00"),
        _code(DEPS, "pre01"),
        _md(BOOT_MD, "pre02"),
        _code(boot, "pre03"),
        *nb["cells"],
    ]
    nb.setdefault("metadata", {})["title"] = (
        "P5 · Biometría facial · cuaderno autónomo (MoodMirror y Careto Vivo)"
    )
    _patch_env_check(nb["cells"])

    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ {OUT.name}: {len(nb['cells'])} celdas "
          f"({sum(c['cell_type'] == 'code' for c in nb['cells'])} de código) · "
          f"{OUT.stat().st_size / 1e6:.2f} MB")

    try:
        import nbformat
        nbformat.validate(nbformat.read(OUT, as_version=4))
        print("✅ nbformat: cuaderno válido")
    except ImportError:
        print("ℹ️  nbformat no instalado; se omite la validación.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
