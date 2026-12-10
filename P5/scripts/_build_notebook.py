"""Ensambla el cuaderno de entrega a partir de las celdas de nb_src/.

Uso:
    python scripts/_build_notebook.py

Convención: los archivos se ordenan por nombre. ``*.md`` → celda markdown,
``*.py`` → celda de código. Un archivo puede dividirse en varias celdas con
marcadores ``# %% [markdown]`` y ``# %%``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "nb_src"
OUT = ROOT / "P5_biometria_facial.ipynb"

try:  # consola Windows en cp1252 → no romper con emojis
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def split_source(text: str, suffix: str):
    """Devuelve [(cell_type, source)] para un archivo."""
    if suffix == ".md":
        return [("markdown", text.strip("\n"))]
    if "# %%" not in text:
        return [("code", text.strip("\n"))]

    cells, kind, buf = [], "code", []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if buf:
                cells.append((kind, "\n".join(buf).strip("\n")))
                buf = []
            kind = "markdown" if "[markdown]" in line else "code"
            continue
        buf.append(line)
    if buf:
        cells.append((kind, "\n".join(buf).strip("\n")))
    return cells


def build() -> Path:
    files = sorted(p for p in SRC.iterdir() if p.suffix in {".md", ".py"})
    if not files:
        raise SystemExit(f"No hay celdas en {SRC}")

    cells = []
    for path in files:
        for kind, source in split_source(path.read_text(encoding="utf-8"), path.suffix):
            if not source:
                continue
            cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
            if kind == "code":
                cell["execution_count"] = None
                cell["outputs"] = []
            cells.append(cell)

    for i, cell in enumerate(cells):
        cell["id"] = f"c{i:02d}"

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.9",
                              "mimetype": "text/x-python",
                              "codemirror_mode": {"name": "ipython", "version": 3},
                              "pygments_lexer": "ipython3",
                              "nbconvert_exporter": "python",
                              "file_extension": ".py"},
            "title": "P5 · Biometría facial · MoodMirror y Careto Vivo",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ {OUT.name}: {len(cells)} celdas "
          f"({sum(c['cell_type'] == 'code' for c in cells)} de código)")
    return OUT


def validate(path: Path) -> None:
    try:
        import nbformat
    except ImportError:
        print("ℹ️  nbformat no instalado; se omite la validación.")
        return
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    print("✅ nbformat: cuaderno válido")


if __name__ == "__main__":
    p = build()
    validate(p)
    sys.exit(0)
