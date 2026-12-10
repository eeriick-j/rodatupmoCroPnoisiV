# ══════════════════════════════════════════════════════════════════════════
#  1.1 · ENVOLTORIOS DE DETECCIÓN  (API común para los cuatro detectores)
# ══════════════════════════════════════════════════════════════════════════
from dataclasses import dataclass, field

import mediapipe as mp
from mtcnn import MTCNN

import shutil
import tempfile


@dataclass
class Face:
    box: tuple[int, int, int, int]                 # x1, y1, x2, y2
    conf: float = 1.0
    landmarks: np.ndarray | None = None            # (478, 2) float32
    blendshapes: dict[str, float] | None = None    # 52 acciones faciales
    keypoints: dict[str, tuple[float, float]] | None = None
    detector: str = "?"

    @property
    def w(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def h(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def center(self) -> tuple[int, int]:
        return (self.box[0] + self.box[2]) // 2, (self.box[1] + self.box[3]) // 2


# ── Cascadas Haar ─────────────────────────────────────────────────────────
HAAR_FACE = cv2.CascadeClassifier(ascii_path(MODELS / "haarcascades" / "haarcascade_frontalface_default.xml"))
HAAR_ALT2 = cv2.CascadeClassifier(ascii_path(MODELS / "haarcascades" / "haarcascade_frontalface_alt2.xml"))
HAAR_EYES = cv2.CascadeClassifier(ascii_path(MODELS / "haarcascades" / "haarcascade_eye_tree_eyeglasses.xml"))
HAAR_SMILE = cv2.CascadeClassifier(ascii_path(MODELS / "haarcascades" / "haarcascade_smile.xml"))


def _clip_box(x1, y1, x2, y2, w, h):
    return int(max(0, x1)), int(max(0, y1)), int(min(w - 1, x2)), int(min(h - 1, y2))


def detect_haar(img, min_size=40, with_eyes=True, with_smile=False) -> list[Face]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    boxes = HAAR_FACE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                       minSize=(min_size, min_size))
    faces: list[Face] = []
    for (x, y, w, h) in boxes:
        f = Face((x, y, x + w, y + h), 1.0, detector="Viola–Jones")
        if with_eyes or with_smile:
            kp = {}
            if with_eyes:
                roi = gray[y:y + int(h * 0.55), x:x + w]
                eyes = HAAR_EYES.detectMultiScale(roi, 1.1, 5, minSize=(12, 12))
                eyes = sorted(eyes, key=lambda e: e[0])[:2]
                for i, (ex, ey, ew, eh) in enumerate(eyes):
                    kp[f"eye_{i}"] = (x + ex + ew / 2, y + ey + eh / 2)
            if with_smile:
                roi = gray[y + int(h * 0.55):y + h, x:x + w]
                smiles = HAAR_SMILE.detectMultiScale(roi, 1.7, 22, minSize=(18, 10))
                if len(smiles):
                    sx, sy, sw, sh = smiles[0]
                    kp["smile"] = (x + sx + sw / 2, y + int(h * 0.55) + sy + sh / 2)
            f.keypoints = kp or None
        faces.append(f)
    return sorted(faces, key=lambda f: f.w * f.h, reverse=True)


# ── SSD-ResNet10 (DNN de OpenCV) ──────────────────────────────────────────
_DNN_NET = None


def _dnn_net():
    global _DNN_NET
    if _DNN_NET is None:
        _DNN_NET = cv2.dnn.readNetFromCaffe(
            ascii_path(MODELS / "dnn" / "deploy.prototxt.txt"),
            ascii_path(MODELS / "dnn" / "res10_300x300_ssd_iter_140000.caffemodel"),
        )
    return _DNN_NET


def detect_dnn(img, conf_threshold=0.5) -> list[Face]:
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300),
                                 (104.0, 177.0, 123.0), swapRB=False)
    net = _dnn_net()
    net.setInput(blob)
    det = net.forward()
    faces = []
    for i in range(det.shape[2]):
        conf = float(det[0, 0, i, 2])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        faces.append(Face(_clip_box(x1, y1, x2, y2, w, h), conf, detector="SSD-ResNet10"))
    return sorted(faces, key=lambda f: f.w * f.h, reverse=True)


# ── MTCNN (se inicializa de forma perezosa: importar TF es caro) ──────────
_MTCNN = None


def _mtcnn():
    global _MTCNN
    if _MTCNN is None:
        _MTCNN = MTCNN()
    return _MTCNN


def detect_mtcnn(img, conf_threshold=0.90) -> list[Face]:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    out = _mtcnn().detect_faces(rgb)
    faces = []
    for r in out:
        if r["confidence"] < conf_threshold:
            continue
        x, y, bw, bh = r["box"]
        box = _clip_box(x, y, x + bw, y + bh, w, h)
        faces.append(Face(box, float(r["confidence"]),
                          keypoints={k: (float(v[0]), float(v[1])) for k, v in r["keypoints"].items()},
                          detector="MTCNN"))
    return sorted(faces, key=lambda f: f.w * f.h, reverse=True)


# ── MediaPipe Face Landmarker (478 puntos + 52 blendshapes) ───────────────
_MP_BASE = mp.tasks.BaseOptions
_MP_OPTIONS = mp.tasks.vision.FaceLandmarkerOptions
_MP_VISION = mp.tasks.vision.FaceLandmarker
_MP_RUNNING = mp.tasks.vision.RunningMode
_MP_IMAGE = mp.Image
_MP_FORMAT = mp.ImageFormat.SRGB
_MP_PATHS: dict[str, str] = {}


def _mp_model_path() -> str:
    """MediaPipe (C++) no abre rutas con caracteres no ASCII en Windows."""
    src = (MODELS / "mediapipe" / "face_landmarker.task").resolve()
    if not src.exists():
        raise FileNotFoundError(
            f"Falta {src}. Ejecuta 'python prepare_data.py' o la celda 0.1.")
    return ascii_path(src)


class Landmarker:
    """Envoltorio de FaceLandmarker para imagen o vídeo (timestamps monótonos)."""

    def __init__(self, mode: str = "IMAGE", num_faces: int = 1):
        self.mode = mode
        options = _MP_OPTIONS(
            base_options=_MP_BASE(model_asset_path=_mp_model_path()),
            running_mode=_MP_RUNNING.IMAGE if mode == "IMAGE" else _MP_RUNNING.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.impl = _MP_VISION.create_from_options(options)
        self._ts = 0

    def detect(self, img, timestamp_ms: int | None = None) -> list[Face]:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = _MP_IMAGE(image_format=_MP_FORMAT, data=rgb)
        if self.mode == "IMAGE":
            res = self.impl.detect(mp_img)
        else:
            self._ts = max(self._ts + 1, int(timestamp_ms or self._ts + 1))
            res = self.impl.detect_for_video(mp_img, self._ts)

        h, w = img.shape[:2]
        faces = []
        for i, lm in enumerate(res.face_landmarks):
            pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            # Un pequeño margen hace la caja comparable con los otros detectores
            mx, my = 0.04 * (x2 - x1), 0.04 * (y2 - y1)
            box = _clip_box(x1 - mx, y1 - my, x2 + mx, y2 + my, w, h)
            shapes = None
            if res.face_blendshapes and i < len(res.face_blendshapes):
                shapes = {c.category_name: float(c.score) for c in res.face_blendshapes[i]}
            faces.append(Face(box, 1.0, pts, shapes, detector="MediaPipe"))
        return faces

    def close(self):
        self.impl.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def detect_mediapipe(img) -> list[Face]:
    """Atajo para una imagen suelta (crea y destruye el landmarker)."""
    with Landmarker("IMAGE") as lm:
        return lm.detect(img)


DETECTORS = {
    "Viola–Jones": lambda im: detect_haar(im, 40),
    "SSD-ResNet10": lambda im: detect_dnn(im),
    "MTCNN": lambda im: detect_mtcnn(im),
    "MediaPipe": lambda im: detect_mediapipe(im),
}

print("✅ Detectores cargados:", ", ".join(DETECTORS))
