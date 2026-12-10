# P5 · Biometría facial — instrucciones para ejecutar la entrega

Hola. Te paso la práctica **P5** preparada para que la ejecutes de principio a fin y me
devuelvas el ZIP con los resultados. No hace falta que programes nada: solo instalar,
abrir el cuaderno y pulsar **Run All**. La mayor parte del tiempo es entrenamiento
desatendido (**70–90 min** en CPU).

> **Lo importante:** el cuaderno ya viene en modo entrega (`FAST_DEV = False`), sin
> modelo entrenado y con la carpeta `results/` vacía. **No cambies ninguna celda.**

---

## 0 · Qué te ha llegado

Un ZIP con la carpeta `P5/` completa. Dentro va todo lo necesario:

| Archivo / carpeta | Para qué sirve |
|:--|:--|
| `P5_biometria_facial.ipynb` | El cuaderno que hay que ejecutar (es la entrega). |
| `requirements.txt` | Dependencias de Python. |
| `prepare_data.py` | Comprueba datos y modelos (no entrena). |
| `data/processed/fer2013_oficial.npz` | FER2013 ya procesado (~78 MB). |
| `data/raw/ravdess/extracted/Actor_01/` | 120 clips para generar los vídeos. |
| `models/` | MediaPipe, Haar y SSD. El `.keras` se crea al entrenar. |
| `scripts/verificar_entrega.py` | Comprueba que la ejecución es válida antes de empaquetar. |
| `scripts/empaquetar_entrega.py` | Genera el ZIP final para devolverme. |

> Ignora `P5_compartir.ipynb` y la carpeta `nb_src/`: son copias de trabajo. El cuaderno
> que hay que ejecutar es siempre **`P5_biometria_facial.ipynb`**.

**No hay que descargar FER2013 ni RAVDESS de internet.** Solo DeepFace descargará
~40 MB de pesos la primera vez que se use (si no hay internet, esa sección se omite sola).

> Los clips de RAVDESS van reescalados a 640×360 para que el ZIP pese ~130 MB en vez de
> ~650 MB. Es la misma resolución a la que el cuaderno los redimensiona al leerlos, así
> que no afecta al resultado.

---

## 1 · Requisitos de la máquina

- **Windows 10/11**, 64 bits.
- **Python 3.11** (probado con 3.11.9). **No uses 3.13**: TensorFlow 2.18 no lo soporta.
- **~6 GB libres** en disco (entorno ~3 GB + datos + resultados).
- **8 GB de RAM mínimo**; 16 GB recomendable.
- **Internet la primera vez** (instalar dependencias y pesos de DeepFace).
- Ruta **sin acentos ni º** y **fuera de OneDrive**. Descomprime en `C:\VC\P5`.

> Descomprime de forma que el cuaderno quede en `C:\VC\P5\P5_biometria_facial.ipynb`.
> Si al abrir la carpeta ves `C:\VC\P5\P5\...`, has creado un nivel de más: mueve el
> contenido para que `P5` cuelgue directamente de `C:\VC`.

Antes de empezar, pon el equipo a **no suspender** durante la ejecución
(Configuración → Sistema → Inicio/apagado → Suspensión: "Nunca").

---

## 2 · Instalación (una sola vez)

Abre **PowerShell** y ejecuta, línea a línea:

```powershell
cd C:\VC\P5
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name p5 --display-name "Python (P5)"
```

Al final debe aparecer `Successfully installed ...`. Si `py` no existe, usa `python`
(comprueba antes con `python --version` que es 3.11.x).

> Instala **exactamente** las versiones de `requirements.txt` (no las actualices). Si al
> terminar `pip check` muestra algún aviso de metadatos, no bloquea la ejecución. Si
> `import cv2` fallara, mira la sección 7.

---

## 3 · Comprobar datos y modelos (1 min)

```powershell
python prepare_data.py
```

Debe terminar con:

```text
Todo listo. Abre P5_biometria_facial.ipynb.
```

Si dice que falta algo, **para y avísame**; no lances el cuaderno a medias.

---

## 4 · Ejecutar el cuaderno

```powershell
python -m jupyter lab P5_biometria_facial.ipynb
```

1. Arriba a la derecha, selecciona el kernel **“Python (P5)”**. Si no aparece, elige
   **“Python 3 (ipykernel)”** (el que se lanzó desde `.venv`).
2. Menú **Kernel → Restart Kernel and Clear All Outputs**.
3. Menú **Cell → Run All**.
4. **No toques nada mientras entrena.** No ejecutes celdas sueltas ni canceles.
5. Al terminar, **Ctrl+S** para guardar el cuaderno con las salidas.

Tiempos orientativos en CPU de 4 núcleos:

| Bloque | Tiempo |
|:--|--:|
| Detección, EDA, clásicos | 3–5 min |
| Entrenamiento CNN (18 épocas máx.) | 60–75 min |
| Evaluación + DeepFace + robustez | 3–6 min |
| Demos (MP4 + GIF) | 2–3 min |
| **Total** | **70–90 min** |

El *early stopping* puede parar antes de las 18 épocas: es normal y correcto.

Si aparece un error y se detiene el Run All, **apunta el nombre de la celda y el mensaje**,
y no vuelvas a lanzar todo a ciegas. Mándame una captura.

---

## 5 · Verificación antes de empaquetar

Ejecuta el verificador automático:

```powershell
python scripts/verificar_entrega.py
```

Debe terminar con **0 fallos**. Los AVISOS no bloquean la entrega. El script comprueba los
puntos 1–4 y 6; el punto 5 (los GIF) hay que mirarlo a ojo.

Si algún punto falla, no empaquetes: avísame.

1. **`results/cnn_training_meta.json`**

   ```json
   "fast_dev": false,
   "epochs_run": 12,          // debe ser >= 8
   "train_limit": null
   ```

2. **`results/cnn_metrics.json`**

   ```json
   "sanity_ok": true,
   "n_classes_pred": 7,
   "balanced_accuracy": 0.4x,  // mínimo 0.20
   "accuracy": 0.5x            // ~0.45–0.60 es lo esperable
   ```

3. **`results/INFORME.md` existe** y dice modo **completo** (no FAST_DEV), con DeepFace
   `n=300` y robustez con 6 condiciones de valores distintos.

   Si en su lugar aparece `INFORME_BLOQUEADO.md`, el modelo ha colapsado: para y avísame.

4. **`results/figures/`** tiene ~20 PNG y **`results/demos/`** tiene los 4 archivos
   (`01_moodmirror.gif/.mp4` y `02_caretovivo.gif/.mp4`).

5. **Abre los dos GIF y míralos:**
   - `01_moodmirror.gif`: debe verse reacción (aura, partículas, accesorio, frase), no
     “ANALIZANDO…” todo el rato.
   - `02_caretovivo.gif`: el clip de sorpresa debe salir como **SORPRESA**, no como ENFADO.

6. **El cuaderno tiene salidas en todas las celdas.** Baja hasta el final; no debe haber
   celdas de código vacías.

---

## 6 · Empaquetar y devolver

Con el cuaderno guardado y el verificador en **0 fallos**:

```powershell
python scripts/empaquetar_entrega.py
```

Genera **`C:\VC\P5_entrega.zip`** (en la carpeta padre de `P5`, no dentro), de unos
**120–140 MB**. Mándamelo por **Google Drive o WeTransfer** (no por correo).

> **No ejecutes** `scripts/_build_notebook.py` ni `scripts/hacer_notebook_compartir.py`
> después de la ejecución: reconstruyen el cuaderno desde `nb_src/` y **borran todas las
> salidas**. Solo `empaquetar_entrega.py` es seguro a posteriori.

---

## 7 · Problemas típicos

| Síntoma | Solución |
|:--|:--|
| `python` no se reconoce | Usa `py -3.11` en todos los comandos. |
| `Activate.ps1` bloqueado | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` y repite. |
| `ModuleNotFoundError: tf_keras` | `pip install --no-deps tf-keras==2.18.0` y reinicia el kernel. |
| Error al importar `cv2` / DLL | `pip install --force-reinstall --no-deps opencv-python==4.12.0.88 opencv-contrib-python==4.12.0.88 opencv-contrib-python-headless==4.12.0.88` y reinicia el kernel. |
| `MediaPipe: Unable to open file` | Mueve el proyecto a una ruta sin acentos (`C:\VC\P5`). |
| El kernel muere entrenando | Cierra navegador/apps pesadas y vuelve a lanzar el Run All. |
| DeepFace tarda o falla | Necesita internet la primera vez; si falla, la sección 3.5 se omite sola. |
| “No se encontró cámara” | Normal: las demos usan RAVDESS, no webcam. |
| `jupyter` no se reconoce | `python -m jupyter lab P5_biometria_facial.ipynb`. |
| Sale accuracy ~0,17 y 1 sola clase | No ha entrenado en modo completo: avísame antes de empaquetar. |

---

## 8 · Resumen rápido

```powershell
cd C:\VC\P5
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python prepare_data.py
python -m jupyter lab P5_biometria_facial.ipynb   # Run All y Ctrl+S
python scripts/verificar_entrega.py                # debe dar 0 fallos
python scripts/empaquetar_entrega.py               # devuélveme P5_entrega.zip
```

¡Gracias! Con eso me vale: el ZIP incluye el cuaderno ejecutado, las figuras, los vídeos,
las métricas y el modelo entrenado.
