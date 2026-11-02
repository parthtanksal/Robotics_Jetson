"""
vision/face_recognition.py
===========================
InsightFace-backed face recogniser for the V2 Premium Robot.
Replaces the previous DeepFace-based recogniser.

Public API (unchanged — BehaviourManager / Controller call these):
    recogniser = FaceRecogniser(config, face_detector)
    result     = recogniser.identify(face_box)   → RecognitionResult
    recogniser.reload()                           → force cache rebuild

RecognitionResult fields (unchanged):
    .name          — str  ("Unknown" if below threshold)
    .confidence    — float 0–1  (cosine similarity)
    .is_known      — bool

Smart cache
-----------
  Embeddings are encoded once from faces/ and cached to .face_cache.pkl.
  Cache auto-invalidates when any photo is added / removed / modified.
  On warm runs: loads in milliseconds.
  Press R (handled in BehaviourManager) or call reload() to force rebuild.

Faces folder structure (same as before):
    faces/
    ├── parth/
    │   ├── photo1.jpg
    │   └── photo2.jpg
    └── john/
        └── selfie.png

Config keys read from config.py:
    INSIGHTFACE_MODEL      = "buffalo_l"
    FACE_SIM_THRESHOLD     = 0.45      # 0.35 lenient | 0.45 recommended | 0.55 strict
    FACES_DIR              = "./faces"
    FACE_CACHE_FILE        = ".face_cache.pkl"
    SUPPORTED_IMG_EXTS     = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

Integration note
----------------
  FaceDetector creates the InsightFace FaceAnalysis app.
  FaceRecogniser receives it via face_detector.get_app() so the
  heavy model is never loaded twice.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)

# ──────────────────────────────────────────────────────────────
# RecognitionResult  (same public shape as old DeepFace result)
# ──────────────────────────────────────────────────────────────
@dataclass
class RecognitionResult:
    name: str
    confidence: float       # cosine similarity 0–1
    is_known: bool

    @classmethod
    def unknown(cls, similarity: float = 0.0) -> "RecognitionResult":
        return cls(name="Unknown", confidence=similarity, is_known=False)


# ──────────────────────────────────────────────────────────────
# FaceRecogniser
# ──────────────────────────────────────────────────────────────
class FaceRecogniser:
    """
    Identifies faces using InsightFace normed embeddings + cosine similarity.

    Designed to be called from BehaviourManager in the RECOGNIZE state.

    Usage
    -----
        recogniser = FaceRecogniser(config, face_detector)
        result = recogniser.identify(face_box)
        if result.is_known:
            speak(f"Hello {result.name}")
    """

    # Default fallbacks (overridden by config)
    _DEFAULT_MODEL     = "buffalo_l"
    _DEFAULT_THRESHOLD = 0.45
    _DEFAULT_FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", "faces")
    _DEFAULT_CACHE     = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", ".face_cache.pkl")
    _DEFAULT_EXTS      = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, config=None, face_detector=None):
        self._config         = config
        self._app            = None          # InsightFace FaceAnalysis (shared)
        self._lock           = threading.Lock()

        self._model_name     = self._DEFAULT_MODEL
        self._threshold      = self._DEFAULT_THRESHOLD
        self._faces_dir      = self._DEFAULT_FACES_DIR
        self._cache_file     = self._DEFAULT_CACHE
        self._supported_exts = self._DEFAULT_EXTS

        self._known_embeddings: List[np.ndarray] = []
        self._known_names:      List[str]        = []

        self._read_config()

        # Share the already-loaded FaceAnalysis app from FaceDetector
        if face_detector is not None:
            self._app = face_detector.get_app()
            log.info("[FaceRecogniser] Sharing InsightFace app from FaceDetector")
        else:
            self._load_model_standalone()

        self._load_known_faces()

    # ── config ───────────────────────────────────────────────
    def _read_config(self):
        cfg = self._config
        if cfg is None:
            return
        self._model_name     = getattr(cfg, "INSIGHTFACE_MODEL",    self._DEFAULT_MODEL)
        self._threshold      = getattr(cfg, "FACE_SIM_THRESHOLD",   self._DEFAULT_THRESHOLD)
        self._faces_dir      = getattr(cfg, "FACES_DIR",            self._DEFAULT_FACES_DIR)
        self._cache_file     = getattr(cfg, "FACE_CACHE_FILE",      self._DEFAULT_CACHE)
        self._supported_exts = getattr(cfg, "SUPPORTED_IMG_EXTS",   self._DEFAULT_EXTS)

    # ── standalone model load (only if no FaceDetector passed) ──
    def _load_model_standalone(self):
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            log.critical(
                "[FaceRecogniser] insightface not installed. "
                "Run:  pip3 install insightface onnxruntime-gpu"
            )
            raise

        log.info(f"[FaceRecogniser] Loading InsightFace model '{self._model_name}' ...")
        self._app = FaceAnalysis(
            name=self._model_name,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=0, det_size=(640, 640))
        log.info("[FaceRecogniser] InsightFace ready (standalone)")

    # ──────────────────────────────────────────────────────────
    # CACHE FINGERPRINT
    # Hash (path + size + mtime) of every image → auto-invalidates
    # whenever faces/ changes.
    # ──────────────────────────────────────────────────────────
    def _compute_fingerprint(self) -> str:
        entries = []
        faces_dir = os.path.abspath(self._faces_dir)
        if not os.path.isdir(faces_dir):
            return "empty"
        for person in sorted(os.listdir(faces_dir)):
            person_dir = os.path.join(faces_dir, person)
            if not os.path.isdir(person_dir):
                continue
            for fname in sorted(os.listdir(person_dir)):
                if os.path.splitext(fname)[1].lower() not in self._supported_exts:
                    continue
                fpath = os.path.join(person_dir, fname)
                stat  = os.stat(fpath)
                entries.append(f"{person}/{fname}:{stat.st_size}:{stat.st_mtime:.2f}")
        raw = "\n".join(entries).encode()
        return hashlib.md5(raw).hexdigest()

    # ──────────────────────────────────────────────────────────
    # CACHE LOAD / SAVE
    # ──────────────────────────────────────────────────────────
    def _load_from_cache(self, fingerprint: str
                         ) -> Tuple[Optional[List], Optional[List]]:
        cache = os.path.abspath(self._cache_file)
        if not os.path.isfile(cache):
            log.info("[FaceRecogniser] No cache — will encode from disk.")
            return None, None
        try:
            with open(cache, "rb") as f:
                data = pickle.load(f)
            if data.get("fingerprint") != fingerprint:
                log.info("[FaceRecogniser] faces/ changed — rebuilding cache.")
                return None, None
            if data.get("model") != self._model_name:
                log.info("[FaceRecogniser] Model changed — rebuilding cache.")
                return None, None
            embs  = data["embeddings"]
            names = data["names"]
            log.info(
                f"[FaceRecogniser] Cache HIT — "
                f"{len(names)} encoding(s) for {len(set(names))} person(s)"
            )
            return embs, names
        except Exception as e:
            log.warning(f"[FaceRecogniser] Cache read failed ({e}) — rebuilding.")
            return None, None

    def _save_to_cache(self, fingerprint: str,
                       embeddings: List, names: List):
        cache = os.path.abspath(self._cache_file)
        try:
            payload = {
                "fingerprint": fingerprint,
                "model":       self._model_name,
                "embeddings":  embeddings,
                "names":       names,
            }
            with open(cache, "wb") as f:
                pickle.dump(payload, f)
            log.info(f"[FaceRecogniser] Cache saved — {len(names)} encoding(s)")
        except Exception as e:
            log.warning(f"[FaceRecogniser] Cache save failed: {e}")

    # ──────────────────────────────────────────────────────────
    # ENCODE FROM DISK  (runs only on cache miss)
    # ──────────────────────────────────────────────────────────
    def _encode_from_disk(self) -> Tuple[List, List]:
        embeddings: List[np.ndarray] = []
        names:      List[str]        = []

        faces_dir = os.path.abspath(self._faces_dir)
        if not os.path.isdir(faces_dir):
            os.makedirs(faces_dir, exist_ok=True)
            log.warning(f"[FaceRecogniser] Created empty faces/ at {faces_dir}")
            return embeddings, names

        person_folders = sorted([
            d for d in os.listdir(faces_dir)
            if os.path.isdir(os.path.join(faces_dir, d)) and not d.startswith(".")
        ])

        if not person_folders:
            log.warning(f"[FaceRecogniser] No person folders in {faces_dir}")
            return embeddings, names

        log.info(f"[FaceRecogniser] Encoding: {', '.join(person_folders)}")

        for person in person_folders:
            person_dir  = os.path.join(faces_dir, person)
            image_files = [
                f for f in sorted(os.listdir(person_dir))
                if os.path.splitext(f)[1].lower() in self._supported_exts
            ]
            if not image_files:
                log.warning(f"  [{person}] No images — skipping")
                continue

            loaded = 0
            for img_file in image_files:
                img_path = os.path.join(person_dir, img_file)
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        log.warning(f"  [{person}] Cannot read {img_file}")
                        continue
                    faces = self._app.get(img)
                    if not faces:
                        log.warning(f"  [{person}] No face detected in {img_file}")
                        continue
                    # Largest face wins (most prominent in the photo)
                    face = max(faces, key=lambda fv: (
                        (fv.bbox[2] - fv.bbox[0]) * (fv.bbox[3] - fv.bbox[1])
                    ))
                    embeddings.append(face.normed_embedding.copy())
                    names.append(person.strip())
                    loaded += 1
                except Exception as e:
                    log.error(f"  [{person}] Error on {img_file}: {e}")

            log.info(f"  [{person}] {loaded}/{len(image_files)} photo(s) encoded")

        log.info(
            f"[FaceRecogniser] Total: {len(embeddings)} encoding(s), "
            f"{len(set(names))} person(s)"
        )
        return embeddings, names

    # ──────────────────────────────────────────────────────────
    # LOAD KNOWN FACES  (cache → disk fallback)
    # ──────────────────────────────────────────────────────────
    def _load_known_faces(self):
        fingerprint = self._compute_fingerprint()
        embs, names = self._load_from_cache(fingerprint)

        if embs is None:
            embs, names = self._encode_from_disk()
            if embs:
                self._save_to_cache(fingerprint, embs, names)
            else:
                embs, names = [], []

        with self._lock:
            self._known_embeddings = embs
            self._known_names      = names

    # ──────────────────────────────────────────────────────────
    # PUBLIC: identify
    # ──────────────────────────────────────────────────────────
    def identify(self, face_box) -> RecognitionResult:
        """
        Identify a face from a FaceBox returned by FaceDetector.detect().

        FaceBox already carries the normed_embedding (computed during
        detection — free, no extra inference).  If for some reason it's
        missing (e.g. called with a bare bbox), returns Unknown.

        Parameters
        ----------
        face_box : FaceBox
            Output of FaceDetector.detect().

        Returns
        -------
        RecognitionResult
        """
        emb = getattr(face_box, "normed_embedding", None)
        if emb is None:
            log.warning("[FaceRecogniser] FaceBox has no embedding — skipping")
            return RecognitionResult.unknown()

        with self._lock:
            known_embs  = self._known_embeddings
            known_names = self._known_names

        if not known_embs:
            return RecognitionResult.unknown()

        # Cosine similarity — both vectors are L2-normalised by InsightFace
        B      = np.stack(known_embs)           # (N, 512)
        sims   = B @ emb                        # (N,)
        best_i = int(np.argmax(sims))
        best_s = float(sims[best_i])

        if best_s >= self._threshold:
            name = known_names[best_i].strip().capitalize()
            log.debug(f"[FaceRecogniser] {name} matched (sim={best_s:.3f})")
            return RecognitionResult(name=name, confidence=best_s, is_known=True)

        log.debug(f"[FaceRecogniser] Unknown (best_sim={best_s:.3f})")
        return RecognitionResult.unknown(similarity=best_s)

    # ──────────────────────────────────────────────────────────
    # PUBLIC: reload  (called on 'R' keypress or hot-add of photos)
    # ──────────────────────────────────────────────────────────
    def reload(self):
        """
        Force-rebuild the embedding cache and reload known faces.
        Thread-safe — safe to call from BehaviourManager at any time.
        """
        log.info("[FaceRecogniser] Force reload triggered")
        cache = os.path.abspath(self._cache_file)
        if os.path.exists(cache):
            try:
                os.remove(cache)
            except OSError as e:
                log.warning(f"[FaceRecogniser] Could not delete cache: {e}")
        self._load_known_faces()
        log.info(
            f"[FaceRecogniser] Reload done — "
            f"{len(self._known_names)} encoding(s), "
            f"{len(set(self._known_names))} person(s)"
        )

    # ── convenience properties ───────────────────────────────
    @property
    def known_people(self) -> List[str]:
        with self._lock:
            return sorted(set(self._known_names))

    @property
    def encoding_count(self) -> int:
        with self._lock:
            return len(self._known_embeddings)