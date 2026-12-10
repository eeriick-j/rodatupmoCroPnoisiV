"""Comprueba que la ejecución del cuaderno es válida antes de empaquetar.

Uso:
    python scripts/verificar_entrega.py

Devuelve código 0 si todo lo imprescindible está bien y 1 si algo falla.
No modifica nada.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DEMOS = RESULTS / "demos"
NOTEBOOK = ROOT / "P5_biometria_facial.ipynb"

rows: list[tuple[str, str, str]] = []   # (estado, comprobación, detalle)


def ok(name: str, detail: str = "") -> None:
    rows.append(("OK", name, detail))


def warn(name: str, detail: str = "") -> None:
    rows.append(("AVISO", name, detail))


def fail(name: str, detail: str = "") -> None:
    rows.append(("FALLO", name, detail))


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(path.name, f"no se pudo leer: {exc}")
        return None


# ── 1 · Entrenamiento
meta_path = RESULTS / "cnn_training_meta.json"
meta = load_json(meta_path) if meta_path.exists() else None
if meta is None:
    if not meta_path.exists():
        fail("cnn_training_meta.json", "no existe: el cuaderno no llegó al entrenamiento")
else:
    fast_dev = meta.get("fast_dev")
    epochs = int(meta.get("epochs_run") or 0)
    limit = meta.get("train_limit")
    detail = f"fast_dev={fast_dev} · epochs_run={epochs} · train_limit={limit}"
    if fast_dev is False and epochs >= 8 and limit is None:
        ok("Entrenamiento completo", detail)
    else:
        fail("Entrenamiento completo", detail + " (se exige fast_dev=false, epochs>=8, train_limit=null)")

# ── 2 · Métricas de test
metrics_path = RESULTS / "cnn_metrics.json"
metrics = load_json(metrics_path) if metrics_path.exists() else None
if metrics is None:
    if not metrics_path.exists():
        fail("cnn_metrics.json", "no existe")
else:
    n_cls = int(metrics.get("n_classes_pred") or 0)
    bal = float(metrics.get("balanced_accuracy") or 0)
    acc = float(metrics.get("accuracy") or 0)
    sanity = bool(metrics.get("sanity_ok"))
    detail = f"clases={n_cls}/7 · balanced={bal:.3f} · accuracy={acc:.3f}"
    if sanity and n_cls >= 3 and bal >= 0.20:
        ok("Sanity check del modelo", detail)
    else:
        fail("Sanity check del modelo", detail + " (mínimo: sanity_ok, 3 clases y balanced>=0.20)")
    if acc < 0.40:
        warn("Accuracy de test", f"{acc:.3f}: por debajo de 0.40; revisa que no sea FAST_DEV")

# ── 3 · Informe y extras
informe = RESULTS / "INFORME.md"
bloqueado = RESULTS / "INFORME_BLOQUEADO.md"
if bloqueado.exists():
    fail("INFORME.md", "existe INFORME_BLOQUEADO.md: el modelo colapsó y no se generó el informe")
elif not informe.exists():
    fail("INFORME.md", "no existe")
else:
    text = informe.read_text(encoding="utf-8", errors="replace")
    problems = []
    if "modo **completo**" not in text:
        problems.append("no dice modo completo")
    if "DeepFace" not in text:
        problems.append("no incluye DeepFace")
    if "mascarilla" not in text:
        problems.append("no incluye las 6 condiciones de robustez")
    if problems:
        warn("INFORME.md", "; ".join(problems))
    else:
        ok("INFORME.md", "modo completo, DeepFace y robustez presentes")

for name, label in [("deepface_comparison.json", "DeepFace"),
                    ("ravdess_metrics.json", "RAVDESS"),
                    ("robustez.json", "Robustez")]:
    path = RESULTS / name
    if path.exists():
        data = load_json(path)
        if data is not None:
            if isinstance(data, dict):
                n = data.get("n") or data.get("n_clips") or "?"
            else:
                n = len(data)
            ok(label, f"{name} (n={n})")
    else:
        warn(label, f"falta {name}: esa sección se omitió")

# ── 4 · Figuras y demos
pngs = sorted(FIGURES.glob("*.png")) if FIGURES.exists() else []
if len(pngs) >= 18:
    ok("Figuras", f"{len(pngs)} PNG en results/figures/")
else:
    fail("Figuras", f"solo {len(pngs)} PNG (se esperan ~20)")

expected_demos = {"01_moodmirror.gif", "01_moodmirror.mp4",
                  "02_caretovivo.gif", "02_caretovivo.mp4"}
present = {p.name for p in DEMOS.glob("*")} if DEMOS.exists() else set()
missing = sorted(expected_demos - present)
if not missing:
    ok("Demos", "4 archivos (2 GIF + 2 MP4)")
else:
    fail("Demos", f"faltan: {', '.join(missing)}")

# ── 5 · Cuaderno ejecutado y guardado
if not NOTEBOOK.exists():
    fail("Cuaderno", "no encuentro P5_biometria_facial.ipynb")
else:
    try:
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        ran = [c for c in code if c.get("execution_count") is not None]
        with_out = [c for c in code if c.get("outputs")]
        detail = f"{len(ran)}/{len(code)} celdas ejecutadas · {len(with_out)} con salida"
        if len(ran) == len(code):
            ok("Cuaderno ejecutado y guardado", detail)
        else:
            fail("Cuaderno ejecutado y guardado",
                 detail + " (guarda con Ctrl+S tras el Run All)")
    except Exception as exc:
        fail("Cuaderno", f"no se pudo leer: {exc}")

# ── 6 · Modelo
model = ROOT / "models" / "emotion_cnn.keras"
if model.exists():
    ok("Modelo entrenado", f"models/emotion_cnn.keras ({model.stat().st_size / 1e6:.1f} MB)")
else:
    fail("Modelo entrenado", "no existe models/emotion_cnn.keras")

# ── Resumen
print("\n" + "=" * 72)
print("VERIFICACIÓN DE LA ENTREGA P5")
print("=" * 72)
for state, name, detail in rows:
    mark = {"OK": "✅", "AVISO": "⚠️ ", "FALLO": "❌"}[state]
    print(f"{mark} {name:<30} {detail}")
print("-" * 72)
n_fail = sum(1 for s, _, _ in rows if s == "FALLO")
n_warn = sum(1 for s, _, _ in rows if s == "AVISO")
print(f"{len(rows) - n_fail - n_warn} correctas · {n_warn} avisos · {n_fail} fallos")
if n_fail:
    print("\nNO empaquetes todavía: corrige los fallos o avisa antes de continuar.")
    sys.exit(1)
print("\nTodo lo imprescindible está bien. Revisa a ojo los dos GIF y empaqueta:")
print("    python scripts/empaquetar_entrega.py")
sys.exit(0)
