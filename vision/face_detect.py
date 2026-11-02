"""
vision/face_detect.py
=====================
InsightFace-backed face detector for the V2 Premium Robot.
Drop-in replacement for the previous DNN/Haar detector.

Public API (unchanged — BehaviourManager calls these):
    detector = FaceDetector(config)
    faces    = detector.detect(frame)          → list[FaceBox]
    count    = detector.face_count             → int
    detector.release()

FaceBox fields (unchanged):
    .x, .y, .w, .h    — bounding box (int, pixel coords)
    .confidence        — float 0–1
    .bbox              — (x, y, w, h) tuple helper

Why InsightFace here instead of DNN/Haar:
  - Single model handles detection + alignment for the recogniser.
  - Shares the FaceAnalysis app instance with FaceRecogniser
    (passed in via config or set_app()) so the model loads once.
  - Works on Jetson via CUDAExecutionProvider.

Config keys read from config.py (all optional — sensible defaults):
    INSIGHTFACE_MODEL      = "buffalo_l"
    INSIGHTFACE_DET_SIZE   = (640, 640)
    FACE_CONFIDENCE_THRESH = 0.5
    CAMERA_DISPLAY_WIDTH   = 640
    CAMERA_DISPLAY_HEIGHT  = 480
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# FaceBox  (same public shape as old detector — nothing breaks)
# ──────────────────────────────────────────────────────────────
@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0
    # InsightFace extras — used by FaceRecogniser, ignored elsewhere
    _normed_embedding: Optional[np.ndarray] = field(default=None, repr=False)
    _kps: Optional[np.ndarray]              = field(default=None, repr=False)

    @property
    def bbox(self):
        return (self.x, self.y, self.w, self.h)

    @property
    def normed_embedding(self) -> Optional[np.ndarray]:
        return self._normed_embedding

    @property
    def kps(self) -> Optional[np.ndarray]:
        return self._kps

    @property
    def is_large_enough(self) -> bool:
        """
        True when the face is large enough for reliable recognition.
        Faces smaller than FACE_MIN_SIZE px on the shorter side are too
        far away or blurry for a good embedding match.
        Threshold: 80px (override via config.FACE_MIN_SIZE).
        """
        try:
            import config
            min_size = getattr(config, "FACE_MIN_SIZE", 80)
        except ImportError:
            min_size = 80
        return self.w >= min_size and self.h >= min_size

    def crop(self, frame: np.ndarray, padding: float = 0.15) -> np.ndarray:
        """
        Return a padded BGR crop of this face from `frame`.
        Padding adds context around the face edges for better recognition.

        Parameters
        ----------
        frame   : np.ndarray  full BGR frame
        padding : float       fractional padding (0.15 = 15% each side)

        Returns
        -------
        np.ndarray  cropped BGR image, always non-empty
        """
        fh, fw = frame.shape[:2]
        pad_x  = int(self.w * padding)
        pad_y  = int(self.h * padding)
        x1 = max(0,      self.x - pad_x)
        y1 = max(0,      self.y - pad_y)
        x2 = min(fw - 1, self.x + self.w + pad_x)
        y2 = min(fh - 1, self.y + self.h + pad_y)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = frame[self.y:self.y + self.h, self.x:self.x + self.w]
        return crop


class FaceDetector:
    """
    Wraps InsightFace FaceAnalysis for detection.

    The FaceAnalysis app is created here and also handed to
    FaceRecogniser via get_app() so the heavy model loads only once.

    Usage
    -----
        from vision.face_detect import FaceDetector
        detector = FaceDetector(config)          # loads model
        faces = detector.detect(frame)           # list[FaceBox]
        app   = detector.get_app()               # share with recogniser
    """

    def __init__(self, config=None):
        self._config     = config
        self._app        = None          # insightface FaceAnalysis
        self._det_size   = (640, 640)
        self._conf_thresh = 0.5
        self._last_faces: List[FaceBox] = []

        self._read_config()
        self._load_model()

    # ── config ──────────────────────────────────────────────
    def _read_config(self):
        cfg = self._config
        if cfg is None:
            return
        self._model_name  = getattr(cfg, "INSIGHTFACE_MODEL",      "buffalo_l")
        det               = getattr(cfg, "INSIGHTFACE_DET_SIZE",    (640, 640))
        self._det_size    = tuple(det)
        self._conf_thresh = getattr(cfg, "FACE_CONFIDENCE_THRESH",  0.5)

    # ── model load ──────────────────────────────────────────
    def _load_model(self):
        model_name = getattr(self._config, "INSIGHTFACE_MODEL", "buffalo_l")
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            log.critical(
                "[FaceDetector] insightface not installed. "
                "Run:  pip3 install insightface onnxruntime-gpu"
            )
            raise

        log.info(f"[FaceDetector] Loading InsightFace model '{model_name}' ...")
        self._app = FaceAnalysis(
            name=model_name,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=0, det_size=self._det_size)
        log.info("[FaceDetector] InsightFace ready")

    # ── public API ──────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> List[FaceBox]:
        """
        Run detection on a BGR frame.
        Returns list[FaceBox] — empty list if no faces found.
        Stores normed_embedding + kps on each FaceBox so
        FaceRecogniser can use them without re-running the model.
        """
        if self._app is None or frame is None:
            return []

        try:
            raw_faces = self._app.get(frame)
        except Exception as e:
            log.warning(f"[FaceDetector] inference error: {e}")
            return []

        boxes: List[FaceBox] = []
        for f in raw_faces:
            det_score = float(getattr(f, "det_score", 1.0))
            if det_score < self._conf_thresh:
                continue

            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            x1 = max(0, x1); y1 = max(0, y1)
            w  = max(1, x2 - x1)
            h  = max(1, y2 - y1)

            emb = getattr(f, "normed_embedding", None)
            kps = getattr(f, "kps",             None)

            boxes.append(FaceBox(
                x=x1, y=y1, w=w, h=h,
                confidence=det_score,
                _normed_embedding=emb.copy() if emb is not None else None,
                _kps=kps.copy()             if kps is not None else None,
            ))

        self._last_faces = boxes
        return boxes

    @property
    def face_count(self) -> int:
        return len(self._last_faces)

    def get_app(self):
        """Return the FaceAnalysis app so FaceRecogniser can share it."""
        return self._app

    def release(self):
        """No-op — InsightFace has no explicit close. Mirrors old API."""
        self._app = None
        log.info("[FaceDetector] released")

# """
# vision/face_detect.py
# =====================
# InsightFace-backed face detector for the V2 Premium Robot.
# Drop-in replacement for the previous DNN/Haar detector.

# Public API (unchanged — BehaviourManager calls these):
#     detector = FaceDetector(config)
#     faces    = detector.detect(frame)          → list[FaceBox]
#     count    = detector.face_count             → int
#     detector.release()

# FaceBox fields (unchanged):
#     .x, .y, .w, .h    — bounding box (int, pixel coords)
#     .confidence        — float 0–1
#     .bbox              — (x, y, w, h) tuple helper

# Why InsightFace here instead of DNN/Haar:
#   - Single model handles detection + alignment for the recogniser.
#   - Shares the FaceAnalysis app instance with FaceRecogniser
#     (passed in via config or set_app()) so the model loads once.
#   - Works on Jetson via CUDAExecutionProvider.

# Config keys read from config.py (all optional — sensible defaults):
#     INSIGHTFACE_MODEL      = "buffalo_l"
#     INSIGHTFACE_DET_SIZE   = (640, 640)
#     FACE_CONFIDENCE_THRESH = 0.5
#     CAMERA_DISPLAY_WIDTH   = 640
#     CAMERA_DISPLAY_HEIGHT  = 480
# """

# from __future__ import annotations
# from dataclasses import dataclass, field
# from typing import List, Optional
# import numpy as np

# from utils.logger import get_logger

# log = get_logger(__name__)


# # ──────────────────────────────────────────────────────────────
# # FaceBox  (same public shape as old detector — nothing breaks)
# # ──────────────────────────────────────────────────────────────
# @dataclass
# class FaceBox:
#     x: int
#     y: int
#     w: int
#     h: int
#     confidence: float = 1.0
#     # InsightFace extras — used by FaceRecogniser, ignored elsewhere
#     _normed_embedding: Optional[np.ndarray] = field(default=None, repr=False)
#     _kps: Optional[np.ndarray]              = field(default=None, repr=False)

#     @property
#     def bbox(self):
#         return (self.x, self.y, self.w, self.h)

#     @property
#     def normed_embedding(self) -> Optional[np.ndarray]:
#         return self._normed_embedding

#     @property
#     def kps(self) -> Optional[np.ndarray]:
#         return self._kps


# # ──────────────────────────────────────────────────────────────
# # FaceDetector
# # ──────────────────────────────────────────────────────────────
# class FaceDetector:
#     """
#     Wraps InsightFace FaceAnalysis for detection.

#     The FaceAnalysis app is created here and also handed to
#     FaceRecogniser via get_app() so the heavy model loads only once.

#     Usage
#     -----
#         from vision.face_detect import FaceDetector
#         detector = FaceDetector(config)          # loads model
#         faces = detector.detect(frame)           # list[FaceBox]
#         app   = detector.get_app()               # share with recogniser
#     """

#     def __init__(self, config=None):
#         self._config     = config
#         self._app        = None          # insightface FaceAnalysis
#         self._det_size   = (640, 640)
#         self._conf_thresh = 0.5
#         self._last_faces: List[FaceBox] = []

#         self._read_config()
#         self._load_model()

#     # ── config ──────────────────────────────────────────────
#     def _read_config(self):
#         cfg = self._config
#         if cfg is None:
#             return
#         self._model_name  = getattr(cfg, "INSIGHTFACE_MODEL",      "buffalo_l")
#         det               = getattr(cfg, "INSIGHTFACE_DET_SIZE",    (640, 640))
#         self._det_size    = tuple(det)
#         self._conf_thresh = getattr(cfg, "FACE_CONFIDENCE_THRESH",  0.5)

#     # ── model load ──────────────────────────────────────────
#     def _load_model(self):
#         model_name = getattr(self._config, "INSIGHTFACE_MODEL", "buffalo_l")
#         try:
#             from insightface.app import FaceAnalysis
#         except ImportError:
#             log.critical(
#                 "[FaceDetector] insightface not installed. "
#                 "Run:  pip3 install insightface onnxruntime-gpu"
#             )
#             raise

#         log.info(f"[FaceDetector] Loading InsightFace model '{model_name}' ...")
#         self._app = FaceAnalysis(
#             name=model_name,
#             providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
#         )
#         self._app.prepare(ctx_id=0, det_size=self._det_size)
#         log.info("[FaceDetector] InsightFace ready")

#     # ── public API ──────────────────────────────────────────
#     def detect(self, frame: np.ndarray) -> List[FaceBox]:
#         """
#         Run detection on a BGR frame.
#         Returns list[FaceBox] — empty list if no faces found.
#         Stores normed_embedding + kps on each FaceBox so
#         FaceRecogniser can use them without re-running the model.
#         """
#         if self._app is None or frame is None:
#             return []

#         try:
#             raw_faces = self._app.get(frame)
#         except Exception as e:
#             log.warning(f"[FaceDetector] inference error: {e}")
#             return []

#         boxes: List[FaceBox] = []
#         for f in raw_faces:
#             det_score = float(getattr(f, "det_score", 1.0))
#             if det_score < self._conf_thresh:
#                 continue

#             x1, y1, x2, y2 = [int(v) for v in f.bbox]
#             x1 = max(0, x1); y1 = max(0, y1)
#             w  = max(1, x2 - x1)
#             h  = max(1, y2 - y1)

#             emb = getattr(f, "normed_embedding", None)
#             kps = getattr(f, "kps",             None)

#             boxes.append(FaceBox(
#                 x=x1, y=y1, w=w, h=h,
#                 confidence=det_score,
#                 _normed_embedding=emb.copy() if emb is not None else None,
#                 _kps=kps.copy()             if kps is not None else None,
#             ))

#         self._last_faces = boxes
#         return boxes

#     @property
#     def face_count(self) -> int:
#         return len(self._last_faces)

#     def get_app(self):
#         """Return the FaceAnalysis app so FaceRecogniser can share it."""
#         return self._app

#     def release(self):
#         """No-op — InsightFace has no explicit close. Mirrors old API."""
#         self._app = None
#         log.info("[FaceDetector] released")