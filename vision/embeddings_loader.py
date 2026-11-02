"""
vision/embeddings_loader.py
===========================
Load and manage known face embeddings for the V2 Premium Robot.

Face enrollment workflow:
  1. Run the enroll script (enroll_face.py — separate tool) which:
       - captures N photos of a person
       - computes DeepFace embeddings
       - saves to  data/faces/<name>/embedding.json
  2. EmbeddingsLoader loads all of these at startup into memory.
  3. FaceRecognizer compares live embeddings against this database.

Directory structure:
  data/
    faces/
      Alice/
        embedding.json      ← {"name": "Alice", "embedding": [...], "enrolled_at": "..."}
        photo_0.jpg         ← (optional, not used at runtime)
      Bob/
        embedding.json
      ...

JSON schema (embedding.json):
  {
    "name":        "Alice",
    "embedding":   [0.123, -0.456, ...],   ← 512-dim VGG-Face vector
    "model":       "VGG-Face",
    "enrolled_at": "2025-01-01T12:00:00",
    "notes":       ""                       ← optional
  }
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from utils.logger import get_logger
import config

log = get_logger(__name__)


# ── Data class ───────────────────────────────────────────────────────

@dataclass
class KnownFace:
    name:        str
    embedding:   np.ndarray          # shape (D,) — e.g. 512-dim for VGG-Face
    model:       str = "VGG-Face"
    enrolled_at: str = ""
    notes:       str = ""

    def __repr__(self):
        return f"KnownFace(name={self.name!r}, dim={len(self.embedding)})"


# ── Loader ───────────────────────────────────────────────────────────

class EmbeddingsLoader:
    """
    Scans FACES_DIR for subdirectories containing embedding.json files
    and loads all known faces into memory.

    Parameters
    ----------
    faces_dir : str
        Root directory containing one subdirectory per person.
        Default: config.FACES_DIR
    auto_reload : bool
        If True, re-scans the directory every `reload_interval_sec` seconds
        so new faces enrolled at runtime are picked up automatically.
    reload_interval_sec : float
        How often to check for new faces when auto_reload is True.
    """

    EMBEDDING_FILE = "embedding.json"

    def __init__(
        self,
        faces_dir:          str   = None,
        auto_reload:        bool  = False,
        reload_interval_sec: float = 30.0,
    ):
        self.faces_dir           = faces_dir or config.FACES_DIR
        self.auto_reload         = auto_reload
        self.reload_interval_sec = reload_interval_sec

        self._known: List[KnownFace] = []
        self._last_load: float = 0.0
        self._lock = __import__("threading").Lock()

        os.makedirs(self.faces_dir, exist_ok=True)
        self.load()

    # ── Public API ───────────────────────────────────────────────────

    def load(self) -> int:
        """
        (Re)scan faces_dir and load all embeddings.
        Returns number of faces loaded.
        """
        loaded = []
        errors = 0

        if not os.path.isdir(self.faces_dir):
            log.warning(f"[Embeddings] faces_dir not found: {self.faces_dir}")
            return 0

        for person_dir in sorted(os.listdir(self.faces_dir)):
            full_path = os.path.join(self.faces_dir, person_dir)
            if not os.path.isdir(full_path):
                continue

            emb_file = os.path.join(full_path, self.EMBEDDING_FILE)
            if not os.path.isfile(emb_file):
                log.debug(f"[Embeddings] no embedding.json in {person_dir} — skipping")
                continue

            face = self._load_one(emb_file)
            if face is not None:
                loaded.append(face)
            else:
                errors += 1

        with self._lock:
            self._known = loaded
            self._last_load = time.monotonic()

        log.info(
            f"[Embeddings] loaded {len(loaded)} known face(s) "
            f"from {self.faces_dir}"
            + (f"  ({errors} errors)" if errors else "")
        )
        return len(loaded)

    def maybe_reload(self) -> None:
        """Call periodically. Reloads if auto_reload is on and interval passed."""
        if not self.auto_reload:
            return
        if time.monotonic() - self._last_load >= self.reload_interval_sec:
            self.load()

    def all_faces(self) -> List[KnownFace]:
        """Return a snapshot of all known faces."""
        with self._lock:
            return list(self._known)

    def names(self) -> List[str]:
        """List of enrolled person names."""
        with self._lock:
            return [f.name for f in self._known]

    def count(self) -> int:
        with self._lock:
            return len(self._known)

    def is_empty(self) -> bool:
        return self.count() == 0

    def get(self, name: str) -> Optional[KnownFace]:
        """Return a KnownFace by name (case-insensitive), or None."""
        name_lower = name.lower()
        with self._lock:
            for f in self._known:
                if f.name.lower() == name_lower:
                    return f
        return None

    def save_new(
        self,
        name:      str,
        embedding: np.ndarray,
        model:     str = "VGG-Face",
        notes:     str = "",
    ) -> bool:
        """
        Save a newly enrolled face to disk and reload.
        Used by the enrollment script / interactive enrollment flow.
        """
        person_dir = os.path.join(self.faces_dir, name)
        os.makedirs(person_dir, exist_ok=True)
        emb_file = os.path.join(person_dir, self.EMBEDDING_FILE)

        data = {
            "name":        name,
            "embedding":   embedding.tolist(),
            "model":       model,
            "enrolled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "notes":       notes,
        }

        try:
            with open(emb_file, "w") as f:
                json.dump(data, f, indent=2)
            log.info(f"[Embeddings] saved new face: {name!r} → {emb_file}")
            self.load()   # refresh
            return True
        except Exception as e:
            log.error(f"[Embeddings] failed to save {name!r}: {e}")
            return False

    def delete(self, name: str) -> bool:
        """Remove a face from disk and reload."""
        person_dir = os.path.join(self.faces_dir, name)
        emb_file = os.path.join(person_dir, self.EMBEDDING_FILE)
        if not os.path.isfile(emb_file):
            log.warning(f"[Embeddings] no face found to delete: {name!r}")
            return False
        try:
            os.remove(emb_file)
            log.info(f"[Embeddings] deleted face: {name!r}")
            self.load()
            return True
        except Exception as e:
            log.error(f"[Embeddings] delete error for {name!r}: {e}")
            return False

    # ── Internal ─────────────────────────────────────────────────────

    def _load_one(self, path: str) -> Optional[KnownFace]:
        try:
            with open(path, "r") as f:
                data = json.load(f)

            name = data.get("name", "").strip()
            raw  = data.get("embedding")

            if not name:
                log.warning(f"[Embeddings] missing 'name' in {path}")
                return None
            if not raw:
                log.warning(f"[Embeddings] missing 'embedding' in {path}")
                return None

            embedding = np.array(raw, dtype=np.float32)

            # L2-normalise so cosine distance = Euclidean distance / 2
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            return KnownFace(
                name        = name,
                embedding   = embedding,
                model       = data.get("model", "VGG-Face"),
                enrolled_at = data.get("enrolled_at", ""),
                notes       = data.get("notes", ""),
            )

        except json.JSONDecodeError:
            log.error(f"[Embeddings] JSON parse error in {path}")
            return None
        except Exception as e:
            log.error(f"[Embeddings] error loading {path}: {e}")
            return None

    def __repr__(self):
        return f"EmbeddingsLoader(count={self.count()}, dir={self.faces_dir!r})"