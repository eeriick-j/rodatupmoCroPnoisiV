# ══════════════════════════════════════════════════════════════════════════
#  0.1 · AUDITORÍA DEL ENTORNO  (¿está todo lo que necesitamos?)
#  Descarga lo que falte y deja un informe legible. No entrena nada.
# ══════════════════════════════════════════════════════════════════════════
import shutil
import zipfile
from urllib.request import urlretrieve

ASSETS = {
    "mediapipe/face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    "dnn/res10_300x300_ssd_iter_140000.caffemodel": (
        "https://github.com/opencv/opencv_3rdparty/raw/"
        "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    ),
    "dnn/deploy.prototxt.txt": (
        "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/"
        "face_detector/deploy.prototxt"
    ),
}

HAAR_NEEDED = [
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_profileface.xml",
    "haarcascade_eye_tree_eyeglasses.xml",
    "haarcascade_eye.xml",
    "haarcascade_smile.xml",
]


def _download(url: str, dest: Path, min_bytes: int = 10_000) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        print(f"   ↓ {dest.relative_to(ROOT)}")
        urlretrieve(url, tmp)
        if tmp.stat().st_size < min_bytes:
            raise IOError("descarga incompleta")
        tmp.replace(dest)
        return True
    except Exception as exc:  # sin internet, proxy, etc.
        print(f"   ⚠ no se pudo descargar {dest.name}: {exc}")
        tmp.unlink(missing_ok=True)
        return False


def ensure_assets() -> None:
    # 1) Modelo de MediaPipe
    mp_dst = MODELS / "mediapipe" / "face_landmarker.task"
    legacy_mp = ROOT / "face_landmarker.task"
    if not mp_dst.exists() and legacy_mp.exists():
        shutil.copy2(legacy_mp, mp_dst)
    if not mp_dst.exists():
        _download(ASSETS["mediapipe/face_landmarker.task"], mp_dst, 1_000_000)

    # 2) Detector DNN: se reutiliza el material original si existe
    dnn_dir = MODELS / "dnn"
    dnn_dir.mkdir(parents=True, exist_ok=True)
    for name, key in [("res10_300x300_ssd_iter_140000.caffemodel",
                       "dnn/res10_300x300_ssd_iter_140000.caffemodel"),
                      ("deploy.prototxt.txt", "dnn/deploy.prototxt.txt")]:
        dst = dnn_dir / name
        src = MATERIAL / name
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
        if not dst.exists():
            _download(ASSETS[key], dst)

    # 3) Cascadas Haar: están en OpenCV, las copiamos para que el proyecto sea autocontenido
    haar_dir = MODELS / "haarcascades"
    haar_dir.mkdir(parents=True, exist_ok=True)
    for name in HAAR_NEEDED:
        dst = haar_dir / name
        if not dst.exists():
            src = Path(cv2.data.haarcascades) / name
            if src.exists():
                shutil.copy2(src, dst)

    # 4) RAVDESS: si solo está el zip, lo extraemos una vez
    rav_root = RAW / "ravdess"
    extracted = rav_root / "extracted"
    if not extracted.exists():
        zips = sorted(rav_root.glob("*.zip")) if rav_root.exists() else []
        if zips:
            print(f"   📦 extrayendo {zips[0].name} (una sola vez)…")
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(extracted)


ensure_assets()

# ── Informe de estado
rav_clips = list((RAW / "ravdess" / "extracted").glob("Actor_*/*.mp4"))
fer_parquet = list((RAW / "fer2013").glob("*.parquet"))
fer_npz = PROCESSED / "fer2013_oficial.npz"
deepface_dir = Path(os.environ.get("DEEPFACE_HOME", Path.home() / ".deepface"))

checks = [
    ("Python ≥ 3.10", sys.version_info >= (3, 10), sys.version.split()[0]),
    ("OpenCV", True, cv2.__version__),
    ("Cascadas Haar", len(list((MODELS / "haarcascades").glob("*.xml"))) >= 6,
     f"{len(list((MODELS / 'haarcascades').glob('*.xml')))} xml"),
    ("SSD-ResNet10 (DNN)", (MODELS / "dnn" / "res10_300x300_ssd_iter_140000.caffemodel").exists(),
     "models/dnn"),
    ("MediaPipe landmarker", (MODELS / "mediapipe" / "face_landmarker.task").exists(),
     "3.6 MB, 478 puntos"),
    ("FER2013 (parquet)", len(fer_parquet) == 3 or fer_npz.exists(),
     f"{len(fer_parquet)} parquet" if not fer_npz.exists() else "npz cacheado"),
    ("RAVDESS", len(rav_clips) > 0, f"{len(rav_clips)} clips"),
    ("DeepFace (pesos)", deepface_dir.exists(),
     "se descargan al usarlo" if not deepface_dir.exists() else "caché local"),
    ("ffmpeg (vídeo)", shutil.which("ffmpeg") is not None or _ver("imageio-ffmpeg") != "—",
     "imageio-ffmpeg"),
]

status = pd.DataFrame(checks, columns=["Recurso", "OK", "Detalle"])
status["Estado"] = np.where(status["OK"], "✅ listo", "⚠️ pendiente")
display(status[["Recurso", "Estado", "Detalle"]].style.hide(axis="index"))

opcionales = {"DeepFace (pesos)"}
faltan = status[(~status["OK"]) & (~status["Recurso"].isin(opcionales))]
if len(faltan):
    print("\n⚠️  Falta algún recurso imprescindible. Revisa README.md → «Datos y modelos».")
else:
    print("\n✅ Entorno completo: puedes ejecutar el cuaderno de principio a fin.")
print("   (Los pesos de DeepFace son opcionales: la sección 3.5 se omite sola sin ellos.)")
