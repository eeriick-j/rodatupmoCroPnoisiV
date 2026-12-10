"""Crea un ZIP de entrega limpio de P5.

Uso:
    python scripts/empaquetar_entrega.py

Deja fuera lo que no debe entregarse:
  * .venv/            (entorno virtual, ~2,6 GB)
  * data/raw/         (datos originales, ~1,2 GB)
  * tmp_frames/       (fotogramas temporales de las demos)
  * _smoke_exec.ipynb (ejecución de prueba)
  * __pycache__/, *.pyc, .ipynb_checkpoints/

El ZIP se escribe FUERA de P5 para no incluirse a sí mismo.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # .../P5
OUT = ROOT.parent / "P5_entrega.zip"

EXCLUDED_DIRS = {".venv", "__pycache__", ".ipynb_checkpoints", "tmp_frames", ".git"}
EXCLUDED_FILES = {"_smoke_exec.ipynb", ".DS_Store", "Thumbs.db"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def included(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if any(p in EXCLUDED_DIRS for p in parts):
        return False
    # Solo se excluye data/raw, no cualquier carpeta llamada «raw».
    if len(parts) >= 2 and parts[0] == "data" and parts[1] == "raw":
        return False
    if path.name in EXCLUDED_FILES or path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if path.name == OUT.name:
        return False
    return True


def main() -> int:
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p))
    if not files:
        print("No hay archivos que empaquetar.")
        return 1

    total = sum(p.stat().st_size for p in files)
    print(f"Empaquetando {len(files)} archivos ({total / 1e6:.1f} MB sin comprimir)…")
    OUT.unlink(missing_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, arcname=(Path("P5") / p.relative_to(ROOT)).as_posix())

    size = OUT.stat().st_size
    print(f"✅ {OUT}  ({size / 1e6:.1f} MB)")
    print("   Incluye cuaderno, nb_src/, scripts/, modelos, results/ y datos procesados.")
    print("   Excluye .venv/, data/raw/, tmp_frames/ y _smoke_exec.ipynb.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
