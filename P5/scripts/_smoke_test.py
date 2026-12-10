"""Ejecuta el cuaderno en modo FAST_DEV para cazar errores (no es la entrega)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "P5_biometria_facial.ipynb"
DST = ROOT / "_smoke_exec.ipynb"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

nb = json.loads(SRC.read_text(encoding="utf-8"))
patched = 0
for cell in nb["cells"]:
    src = "".join(cell["source"])
    if "FAST_DEV = False" in src:
        cell["source"] = src.replace("FAST_DEV = False", "FAST_DEV = True").splitlines(keepends=True)
        patched += 1
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"FAST_DEV parcheado en {patched} celda(s) → {DST.name}")

cmd = [str(ROOT / ".venv" / "Scripts" / "jupyter.exe"), "nbconvert",
       "--to", "notebook", "--execute", "--inplace",
       "--ExecutePreprocessor.timeout=1200",
       "--ExecutePreprocessor.kernel_name=python3",
       DST.name]
res = subprocess.run(cmd, cwd=ROOT)
print("exit:", res.returncode)
sys.exit(res.returncode)
