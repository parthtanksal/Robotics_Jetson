# """
# roboeyes_face_fixed.py — robot eyes + face tracking, rebuilt to run smoothly.
# =============================================================================
# Drop-in replacement for the single-loop script (same keys, same look, same
# vision/face_detect.py + vision/face_recognition.py + config.py).

# WHY THE OLD VERSION WAS LAGGY            WHAT THIS VERSION DOES
# -----------------------------------------------------------------------------
# capture+detect+recognise+draw in ONE     capture thread  -> always the NEWEST frame
# loop (frame time = sum of all)           tracker thread  -> detect / smooth / recognise
#                                          render thread   -> eyes at a steady 60 fps
# appsink had no max-buffers=1, so old     appsink drop=true max-buffers=1: only the
# frames queued up (seconds of delay)      newest frame is kept, never stale video
# InsightFace app.get() = detector +       detector ONLY per frame (FastDetector); the
# 2 landmark models + gender/age +         512-d embedding is computed lazily, on the
# recognition EVERY frame                  recognition thread, only when needed
# 640x480 squeezed from a 16:9 sensor     640x360 (true 16:9) scaled by the Jetson's
# mode (stretched faces)                   hardware (nvvidconv), no CPU resize
# animation moved a fixed step per FRAME   animation is time-based (dt) -> same speed at
# (slow motion when fps drops)             any fps; eye position uses a spring
# double 60fps clock + inline cv2 window   one clock, debug window off by default

# GREETING RULES (time-boxing)
# -----------------------------------------------------------------------------
# * Every face in the frame is recognised and followed (not just the biggest one).
# * Each person is greeted ONCE, then time-boxed for GREET_COOLDOWN_SEC (3 min).
#   The remaining time is remembered even if the person leaves the frame and comes
#   back (GREET_PERSIST=True also remembers across restarts).
# * In a group the eyes go to whoever still needs greeting, hold on them while
#   greeting, then move to the next one. When everyone present has been greeted
#   they simply look around at the people in the frame.

# Run:   python trail2nov.py     (--demo  --fullscreen  --debug  --greet-cooldown 20)
# Keys:  1-8 emotion   D debug window   F fullscreen   H info overlay   ESC quit
# All tweakable values are in the SETTINGS block just below.
# """
# from __future__ import annotations

# import argparse
# import math
# import os
# import random
# import sys
# import threading
# import time

# import numpy as np
# import pygame

# ROOT = os.path.dirname(os.path.abspath(__file__))
# if ROOT not in sys.path:
#     sys.path.insert(0, ROOT)

# try:
#     import cv2
#     _HAS_CV2 = True
# except ImportError:
#     cv2 = None
#     _HAS_CV2 = False
#     print("[eyes] OpenCV not found — demo mode only")

# try:
#     import config as _config
# except ImportError:
#     _config = None

# # ════════════════════════════════════════════════════════════════════════════
# #                                SETTINGS
# # ════════════════════════════════════════════════════════════════════════════
# # ── Camera ──────────────────────────────────────────────────────────────────
# CAMERA_BACKEND   = "auto"   # auto (Jetson -> gstreamer, then opencv) | gstreamer | opencv
# CAM_W, CAM_H     = 1280, 720 # capture size. KEEP 16:9 (IMX219 mode is 1280x720; 4:3 would
#                             # stretch faces). FULL resolution is what gives you RANGE: faces
#                             # are recognised from THIS frame, so a far-away face has 2x the pixels.
# DETECT_W         = 640      # face DETECTION runs on a copy shrunk to this width (fast); boxes
#                             # are scaled back up. 0 = detect on the full frame (slower)
# CAM_FPS          = 30
# CAM_FLIP         = 2        # 0 none | 2 rotate-180 | 4 h-flip | 6 v-flip
# CAM_INDEX        = 0        # only for the "opencv" backend (USB webcam)
# CAMERA_WARMUP_SEC = 8.0     # wait this long for the first frame per backend

# # ── Face detection / recognition (InsightFace, via your vision/ modules) ────
# FACE_MODEL         = None   # None = config.py value ("buffalo_l"); "buffalo_s" = faster
# FACE_DET_SIZE      = None   # None = auto: frame size rounded up to x32 -> (640,384)
# FACE_DETECT_CONF   = 0.35   # lower = catches more/side faces
# FACE_MATCH_THRESHOLD = 0.40 # cosine similarity needed to accept a match. Far faces score lower:
#                             # 0.35 lenient | 0.40 range-friendly | 0.45 normal | 0.55 strict.
#                             # (None = use config.py.) GREET_CONFIRMATIONS guards against mistakes
# FACE_MIN_SIZE_PX   = 60     # smallest face (px wide, measured in the CAM_W-wide frame) that is
#                             # recognised. This is your RANGE limit: roughly 60px ~ 2.5 m / 8 ft,
#                             # 100px ~ 1.5 m / 5 ft on a ~65 deg lens. The HUD shows each face's
#                             # px width, so you can read the real numbers off your camera
# DETECT_MAX_FPS     = 30     # cap on detection rate (0 = unlimited). Camera is 30 fps anyway
# RECOGNITION_INTERVAL = 0.8  # sec between recognition attempts
# LOST_FACE_GRACE    = 4      # missed detections before "face lost"
# CENTER_SMOOTH_TAU  = 0.04   # smoothing of detected face centre (sec)

# # ── Eye behaviour ───────────────────────────────────────────────────────────
# EYE_TRAVEL_X       = 190     # max px the eyes move horizontally
# EYE_TRAVEL_Y       = 15     # ... vertically (set 0 to track left/right only)
# DEAD_ZONE          = 0.04   # fraction of half-frame where eyes stay still
# INVERT_X           = True  # flip if the eyes follow the wrong way
# INVERT_Y           = False
# GAZE_SMOOTH_TIME   = 0.12   # sec for eyes to reach target. lower = snappier, higher = silkier
# LERP_POS           = 0.20   # idle-wander glide (tracking uses the spring instead)
# LERP_LID           = 0.12   # (unused now: expression changes morph with the springs in the EYES section)
# EYE_SCALE          = 1.0    # size of the eyes (1.0 = the emotion-guide size on the 640 px canvas)
# MORPH_SPEED        = 1.0    # how fast one expression morphs into the next (0.5 slower, 2 faster)

# # ── Greeting / group behaviour (time-boxing) ────────────────────────────────
# GREET_COOLDOWN_SEC = 180    # greet each person ONCE, then not again for this long (3 min)
# GREET_HOLD_SEC     = 3.0    # eyes stay on a person while greeting them, then move on
# GREET_CONFIRMATIONS = 2     # matching recognitions in a row before greeting (avoids wrong greets)
# GREET_EMOTION      = "happy"  # eye emotion during a greeting (None = leave emotion alone)
# GREET_PERSIST      = False  # True = remember cooldowns across program restarts
# GREET_PERSIST_FILE = ".greet_log.json"
# SIZE_SMOOTH_TAU     = 0.5   # sec: face size is averaged this long before judging who is closest
# FOCUS_SWITCH_MARGIN = 1.25  # someone else must look this many times bigger (area) to take over focus
#                             # (0 = always look at the biggest / closest face)
# CONFIRM_RETRY_SEC  = 0.3    # retry delay while confirming a first match
# REVERIFY_SEC       = 6.0    # re-check identified faces (catches people swapping places)
# TRACK_EXPIRE_SEC   = 1.0    # forget a face that has been missing this long

# # ── Window ──────────────────────────────────────────────────────────────────
# SCREEN_W, SCREEN_H = 640, 240
# INFO_H             = 90     # HUD height (extra line: group / cooldown status)
# RENDER_FPS         = 60
# EYE_COLOR          = (0, 229, 255)
# NAME_HOLD          = 4.0
# SHOW_DEBUG_AT_START = False  # cv2 window costs time; press D to toggle
# START_FULLSCREEN   = False  # True = open fullscreen (same as --fullscreen). F toggles anytime
# FULLSCREEN_HIDE_HUD = True  # fullscreen shows only the eyes; H toggles the info overlay
# FULLSCREEN_SMOOTH  = True   # smooth scaling to the screen (False = a little faster, blockier)

# _DET_W = DETECT_W or CAM_W                               # size detection runs at
# _DET_H = int(round(CAM_H * _DET_W / CAM_W))               # (boxes are scaled back to CAM_W x CAM_H)

# BLACK = (0, 0, 0)
# CYAN = EYE_COLOR

# EMOTION_TO_MOOD = {
#     "happy": "HAPPY", "playful": "HAPPY", "warm": "HAPPY",
#     "confident": "DEFAULT", "curious": "CURIOUS", "calm": "TIRED",
#     "neutral": "DEFAULT", "angry": "ANGRY", "tired": "TIRED",
#     # the rest of the eye set, reachable with eyes_set_emotion("sad") etc.
#     "sad": "SAD", "surprised": "SURPRISED", "sleepy": "SLEEPY",
# }
# EMOTION_TO_ANIM = {"happy": "laugh", "playful": "laugh", "curious": "confused"}
# KEY_EMOTIONS = {pygame.K_1: "neutral", pygame.K_2: "happy", pygame.K_3: "curious",
#                 pygame.K_4: "calm", pygame.K_5: "confident", pygame.K_6: "playful",
#                 pygame.K_7: "warm", pygame.K_8: "angry"}


# # ════════════════════════════════════════════════════════════════════════════
# #                       CAMERA  (threaded, newest frame only)
# # ════════════════════════════════════════════════════════════════════════════
# class CameraStream:
#     """
#     A background thread keeps pulling frames and stores ONLY the newest one.
#     read(last_id) blocks until a frame newer than last_id exists, so the
#     consumer never processes a stale or duplicate frame.
#     Backends: gstreamer (Jetson CSI camera via nvargus), opencv (USB webcam fallback).
#     """

#     def __init__(self):
#         self._frame = None
#         self._id = 0
#         self._cond = threading.Condition()
#         self._running = False
#         self._thread = None
#         self._grab = None
#         self._close = None
#         self.backend = ""

#     # ── backends ─────────────────────────────────────────────────────────
#     def _sw_flip(self, f):
#         if CAM_FLIP == 2: return cv2.flip(f, -1)
#         if CAM_FLIP == 4: return cv2.flip(f, 1)
#         if CAM_FLIP == 6: return cv2.flip(f, 0)
#         return f

#     def _open_gstreamer(self):
#         if not _HAS_CV2:
#             raise RuntimeError("OpenCV missing")
#         pipe = (
#             f"nvarguscamerasrc sensor-id=0 ! "
#             f"video/x-raw(memory:NVMM), width=1280, height=720, format=NV12, framerate={CAM_FPS}/1 ! "
#             f"nvvidconv flip-method={CAM_FLIP} ! "
#             f"video/x-raw, width={CAM_W}, height={CAM_H}, format=BGRx ! "
#             f"videoconvert ! video/x-raw, format=BGR ! "
#             # max-buffers=1 drop=true: keep ONLY the newest frame (no growing delay)
#             f"appsink drop=true max-buffers=1 sync=false")
#         cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
#         if not cap.isOpened():
#             raise RuntimeError("GStreamer/nvargus pipeline failed to open")
#         self._grab = cap.read
#         self._close = cap.release

#     def _open_opencv(self):
#         if not _HAS_CV2:
#             raise RuntimeError("OpenCV missing")
#         cap = cv2.VideoCapture(CAM_INDEX)
#         if not cap.isOpened():
#             raise RuntimeError(f"cv2.VideoCapture({CAM_INDEX}) failed")
#         cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # cheaper than raw YUYV
#         cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
#         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
#         cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
#         cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                              # don't queue old frames
#         def grab():
#             ok, f = cap.read()
#             return ok, (self._sw_flip(f) if ok and f is not None else f)
#         self._grab = grab
#         self._close = cap.release

#     # ── lifecycle ────────────────────────────────────────────────────────
#     def _order(self):
#         if CAMERA_BACKEND != "auto":
#             return [CAMERA_BACKEND]
#         return ["gstreamer", "opencv"]              # Jetson CSI first, USB webcam as fallback

#     def open(self) -> bool:
#         for name in self._order():
#             print(f"[camera] trying backend: {name}")
#             try:
#                 getattr(self, f"_open_{name}")()
#             except Exception as e:
#                 print(f"[camera]   {name} unavailable: {e}")
#                 self._stop()
#                 continue
#             self.backend = name
#             self._running = True
#             self._thread = threading.Thread(target=self._loop, daemon=True)
#             self._thread.start()
#             t0 = time.time()
#             while time.time() - t0 < CAMERA_WARMUP_SEC:
#                 if self._frame is not None:
#                     h, w = self._frame.shape[:2]
#                     print(f"[camera]   {name} OK — {w}x{h}, brightness={self._frame.mean():.0f}")
#                     return True
#                 time.sleep(0.05)
#             print(f"[camera]   {name} opened but gave no frames")
#             self._stop()
#         return False

#     def _loop(self):
#         while self._running:
#             try:
#                 ok, f = self._grab()
#             except Exception:
#                 ok, f = False, None
#             if not ok or f is None:
#                 time.sleep(0.01)
#                 continue
#             with self._cond:
#                 self._frame = f
#                 self._id += 1
#                 self._cond.notify_all()

#     def read(self, last_id: int, timeout: float = 0.3):
#         """Block until a frame newer than last_id arrives. -> (id, frame|None).
#         The frame is shared: treat it as read-only (copy before drawing on it)."""
#         with self._cond:
#             if self._id <= last_id:
#                 self._cond.wait(timeout)
#             if self._frame is None or self._id <= last_id:
#                 return last_id, None
#             return self._id, self._frame

#     def _stop(self):
#         self._running = False
#         if self._thread:
#             self._thread.join(timeout=1.0)
#             self._thread = None
#         if self._close:
#             try: self._close()
#             except Exception: pass
#         self._grab = self._close = None
#         self._frame = None

#     def release(self):
#         self._stop()


# # ════════════════════════════════════════════════════════════════════════════
# #                      DETECTION  (fast, detector-only)
# # ════════════════════════════════════════════════════════════════════════════
# class _Cfg:
#     """Your config module + overrides from SETTINGS (None = keep config.py)."""
#     def __init__(self, base, **over):
#         self._base = base
#         self._over = {k: v for k, v in over.items() if v is not None}

#     def __getattr__(self, name):
#         if name in self._over:
#             return self._over[name]
#         if self._base is None:
#             raise AttributeError(name)
#         return getattr(self._base, name)


# class _Box:
#     """Face box compatible with FaceRecogniser.identify(); the 512-d embedding is
#     computed on first access (on the recognition thread), not every frame."""

#     def __init__(self, x, y, w, h, conf, kps, frame, rec, raw):
#         self.x, self.y, self.w, self.h = x, y, w, h
#         self.confidence = conf
#         self.kps = kps
#         self._frame, self._rec, self._raw = frame, rec, raw
#         self._emb = None

#     @property
#     def bbox(self):
#         return (self.x, self.y, self.w, self.h)

#     @property
#     def is_large_enough(self):
#         return self.w >= FACE_MIN_SIZE_PX and self.h >= FACE_MIN_SIZE_PX

#     @property
#     def normed_embedding(self):
#         if self._emb is None and self._rec is not None and self.kps is not None:
#             try:
#                 from insightface.app.common import Face
#                 face = Face(bbox=self._raw[:4], kps=self.kps, det_score=float(self._raw[4]))
#                 self._rec.get(self._frame, face)
#                 self._emb = face.normed_embedding
#             except Exception as e:
#                 print(f"[detect] embedding failed: {e}")
#         return self._emb


# class FastDetector:
#     """Runs ONLY InsightFace's detection model per frame (no landmarks/age/embedding)."""

#     def __init__(self, app, conf):
#         self._det = app.det_model
#         self._rec = app.models.get("recognition")
#         self._conf = conf
#         self.last_ms = 0.0

#     def detect(self, frame, full=None, scale=1.0):
#         """frame = the (shrunk) image detection runs on. full = the original full-resolution
#         frame: boxes/landmarks are scaled by `scale` back to it, and the face embedding is
#         later computed FROM IT, so a distant face keeps its extra pixels."""
#         if frame is None:
#             return []
#         src = frame if full is None else full
#         t0 = time.perf_counter()
#         try:
#             bboxes, kpss = self._det.detect(frame, max_num=0, metric="default")
#         except Exception as e:
#             print(f"[detect] inference error: {e}")
#             return []
#         out = []
#         if bboxes is not None:
#             for i in range(bboxes.shape[0]):
#                 score = float(bboxes[i, 4])
#                 if score < self._conf:
#                     continue
#                 raw = bboxes[i].copy()
#                 raw[:4] *= scale
#                 x1, y1, x2, y2 = [int(v) for v in raw[:4]]
#                 x1, y1 = max(0, x1), max(0, y1)
#                 kps = (kpss[i] * scale) if kpss is not None else None
#                 out.append(_Box(x1, y1, max(1, x2 - x1), max(1, y2 - y1), score,
#                                 kps, src, self._rec, raw))
#         ms = (time.perf_counter() - t0) * 1000.0
#         self.last_ms = ms if not self.last_ms else self.last_ms * 0.9 + ms * 0.1
#         return out

#     def release(self):
#         pass


# def build_vision():
#     """Create the fast detector + your FaceRecogniser. Returns (detector, recogniser, on_gpu)."""
#     from vision.face_detect import FaceDetector
#     from vision.face_recognition import FaceRecogniser

#     on_gpu = False
#     try:
#         import onnxruntime as ort
#         on_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
#     except Exception:
#         pass
#     if not on_gpu:
#         print("[detect] WARNING: CUDAExecutionProvider NOT available — InsightFace is on the "
#               "CPU and will be slow. Install the JetPack build of onnxruntime-gpu in this venv. "
#               "(Using a smaller detector input meanwhile.)")
#     ceil32 = lambda v: (int(v) + 31) // 32 * 32
#     full = (ceil32(_DET_W), ceil32(_DET_H))                # matches the detection frame: no padding
#     det_size = FACE_DET_SIZE or (full if on_gpu else (ceil32(_DET_W // 2), ceil32(_DET_H // 2)))

#     cfg = _Cfg(_config, INSIGHTFACE_MODEL=FACE_MODEL, INSIGHTFACE_DET_SIZE=det_size,
#                FACE_CONFIDENCE_THRESH=FACE_DETECT_CONF,
#                FACE_SIM_THRESHOLD=FACE_MATCH_THRESHOLD, FACE_MIN_SIZE=FACE_MIN_SIZE_PX)
#     inner = FaceDetector(cfg)                  # loads InsightFace once
#     inner._conf_thresh = FACE_DETECT_CONF
#     try:
#         inner._app.prepare(ctx_id=0, det_size=det_size)
#         print(f"[detect] detector input {det_size}")
#     except Exception:
#         pass
#     recogniser = FaceRecogniser(cfg, inner)    # needs the full app to encode your photos
#     return FastDetector(inner._app, FACE_DETECT_CONF), recogniser, on_gpu


# # ── demo stand-ins (no camera / no InsightFace) ─────────────────────────────
# class _StubBox:
#     def __init__(self, x, y, w, h, name=None):
#         self.x, self.y, self.w, self.h = x, y, w, h
#         self.confidence = 0.99
#         self.is_large_enough = True
#         self.normed_embedding = None
#         self.demo_name = name

# class _StubDetector:
#     """Three people come and go in a 30 s loop so you can watch the greeting rules:
#          Parth  2-12 s, steps out 12-18 s, back 18-28 s   (cooldown is remembered)
#          Asha   5-22 s        Ravi  9-15 s
#        Try:  python trail2nov.py --demo --greet-cooldown 20"""
#     last_ms = 0.0
#     SCRIPT = [  # name, [(enter, leave), ...], x position (0..1), face size px
#         ("Parth", [(2, 12), (18, 28)], 0.30, 130),
#         ("Asha",  [(5, 22)],           0.62, 115),
#         ("Ravi",  [(9, 15)],           0.82, 100),
#     ]
#     def __init__(self): self._start = time.time()
#     def detect(self, frame, full=None, scale=1.0):
#         t = time.time() - self._start
#         c = t % 30.0
#         k = CAM_W / 640.0                                  # demo layout was designed at 640 wide
#         out = []
#         for i, (name, spans, xf, size) in enumerate(self.SCRIPT):
#             if any(a <= c < b for a, b in spans):
#                 size = int(size * k)
#                 sway = math.sin(t * 0.8 + i * 2.0) * 22 * k
#                 cx = xf * CAM_W + sway
#                 cy = CAM_H * 0.45 + math.sin(t * 0.6 + i) * 8 * k
#                 out.append(_StubBox(int(cx - size / 2), int(cy - size / 2), size, size, name))
#         return out
#     def release(self): pass

# class _StubResult:
#     def __init__(self, name):
#         self.name, self.confidence, self.is_known = name, 0.91, name is not None

# class _StubRecogniser:
#     def identify(self, box): return _StubResult(getattr(box, "demo_name", None))
#     def reload(self): pass


# # ════════════════════════════════════════════════════════════════════════════
# #                  GREETING BOOK  (who was greeted, and when)
# # ════════════════════════════════════════════════════════════════════════════
# class GreetingBook:
#     """Remembers when each person was last greeted, so the time-box survives people
#     leaving the frame and coming back. Keyed by lower-cased name. With a path it also
#     survives program restarts. Uses wall-clock time (time.time())."""

#     def __init__(self, cooldown, path=None):
#         self.cooldown = float(cooldown)
#         self._t = {}            # key -> epoch seconds of the last greeting
#         self._names = {}        # key -> display name
#         self._lock = threading.Lock()
#         self._path = path
#         self._load()

#     @staticmethod
#     def _key(name): return name.strip().lower()

#     def remaining(self, name, now=None):
#         """Seconds until this person may be greeted again (0 = greet now)."""
#         now = time.time() if now is None else now
#         with self._lock:
#             t = self._t.get(self._key(name))
#         return 0.0 if t is None else max(0.0, self.cooldown - (now - t))

#     def is_due(self, name, now=None):
#         return self.remaining(name, now) <= 0.0

#     def mark(self, name, now=None):
#         now = time.time() if now is None else now
#         with self._lock:
#             k = self._key(name)
#             self._t[k], self._names[k] = now, name
#             self._save_locked()

#     def active(self, now=None):
#         """[(display name, seconds left)] for everyone currently time-boxed."""
#         now = time.time() if now is None else now
#         with self._lock:
#             out = [(self._names[k], self.cooldown - (now - t)) for k, t in self._t.items()
#                    if now - t < self.cooldown]
#         return sorted(out, key=lambda x: -x[1])

#     # ── optional persistence ─────────────────────────────────────────────
#     def _load(self):
#         if not self._path or not os.path.isfile(self._path):
#             return
#         try:
#             import json
#             now = time.time()
#             with open(self._path) as f:
#                 for k, v in json.load(f).items():
#                     if 0 <= now - v["t"] < self.cooldown:       # still time-boxed
#                         self._t[k], self._names[k] = v["t"], v.get("name", k)
#             if self._t:
#                 print(f"[greet] restored cooldowns: "
#                       f"{[(self._names[k], int(self.cooldown - (now - t))) for k, t in self._t.items()]}")
#         except Exception as e:
#             print(f"[greet] could not read {self._path}: {e}")

#     def _save_locked(self):
#         if not self._path:
#             return
#         try:
#             import json
#             tmp = self._path + ".tmp"
#             with open(tmp, "w") as f:
#                 json.dump({k: {"t": t, "name": self._names[k]} for k, t in self._t.items()}, f)
#             os.replace(tmp, self._path)
#         except Exception as e:
#             print(f"[greet] could not save {self._path}: {e}")


# class GreetEvent:
#     """'Greet this person now.' Consumed by the render loop (visuals + on_greet hook)."""
#     def __init__(self, name, track_id, t):
#         self.name, self.track_id, self.t = name, track_id, t


# # ════════════════════════════════════════════════════════════════════════════
# #             PEOPLE MANAGER  (tracks, identities, who gets attention)
# # ════════════════════════════════════════════════════════════════════════════
# class _Track:
#     """One face followed across frames."""
#     def __init__(self, tid, box, now):
#         self.id = tid
#         self.cx, self.cy = box.x + box.w / 2.0, box.y + box.h / 2.0
#         self.sx, self.sy = self.cx, self.cy          # smoothed centre
#         self.w, self.h = box.w, box.h
#         self.sa = float(box.w * box.h)
#         self.first_seen = self.last_seen = self.last_t = now
#         self.box = box
#         self.name = None                             # confirmed identity
#         self.pending, self.pending_n = None, 0       # a match awaiting confirmation
#         self.fails = 0
#         self.last_recog = 0.0


# class PeopleManager:
#     """
#     Pure logic (no threads, no camera) so it is easy to test:
#       update()             match detections to tracks, smooth their centres
#       next_to_recognise()  which face should be identified next
#       on_recognised()      apply a recognition result (with confirmation)
#       choose_attention()   who the eyes look at, and who gets greeted now
#     The caller (FaceTracker) serialises access with its own lock.
#     """
#     VISIBLE_SEC = 0.5

#     def __init__(self, book):
#         self.book = book
#         self.tracks = {}
#         self._next_id = 1
#         self.attention_id = None
#         self._att_since = 0.0
#         self._lock_until = 0.0
#         self._after_greet = False

#     # ── tracking ─────────────────────────────────────────────────────────
#     def update(self, boxes, now):
#         pairs = []
#         for t in self.tracks.values():
#             for bi, b in enumerate(boxes):
#                 d = math.hypot(b.x + b.w / 2.0 - t.cx, b.y + b.h / 2.0 - t.cy)
#                 if d <= 0.9 * max(t.w, t.h, b.w, b.h):
#                     pairs.append((d, t.id, bi))
#         pairs.sort()
#         used_t, used_b = set(), set()
#         for d, tid, bi in pairs:                          # greedy nearest-first matching
#             if tid in used_t or bi in used_b:
#                 continue
#             used_t.add(tid); used_b.add(bi)
#             self._apply(self.tracks[tid], boxes[bi], now)
#         for bi, b in enumerate(boxes):
#             if bi not in used_b:
#                 self.tracks[self._next_id] = _Track(self._next_id, b, now)
#                 self._next_id += 1
#         for tid in [i for i, t in self.tracks.items() if now - t.last_seen > TRACK_EXPIRE_SEC]:
#             del self.tracks[tid]
#             if self.attention_id == tid:
#                 self.attention_id = None

#     @staticmethod
#     def _apply(t, b, now):
#         dt = max(1e-3, min(now - t.last_t, 0.5))
#         a = 1.0 - math.exp(-dt / max(1e-4, CENTER_SMOOTH_TAU))
#         t.cx, t.cy = b.x + b.w / 2.0, b.y + b.h / 2.0
#         t.sx += (t.cx - t.sx) * a
#         t.sy += (t.cy - t.sy) * a
#         t.sa += (b.w * b.h - t.sa) * (1.0 - math.exp(-dt / max(1e-3, SIZE_SMOOTH_TAU)))
#         t.w, t.h = b.w, b.h
#         t.last_seen = t.last_t = now
#         t.box = b

#     def visible(self, now):
#         return [t for t in self.tracks.values() if now - t.last_seen <= self.VISIBLE_SEC]

#     # ── identification ───────────────────────────────────────────────────
#     def next_to_recognise(self, now):
#         """Unidentified faces first, then the longest-unchecked identified one."""
#         best, best_key = None, None
#         for t in self.visible(now):
#             if not getattr(t.box, "is_large_enough", True):
#                 continue                                   # too small/far to recognise
#             if t.name is None:
#                 gap = CONFIRM_RETRY_SEC if t.pending else RECOGNITION_INTERVAL
#             else:
#                 gap = REVERIFY_SEC
#             if now - t.last_recog < gap:
#                 continue
#             key = (0 if t.name is None else 1, t.last_recog)
#             if best is None or key < best_key:
#                 best, best_key = t, key
#         return best

#     def on_recognised(self, tid, name, now=None):
#         """name = matched person, or None if unknown / below threshold."""
#         t = self.tracks.get(tid)
#         if t is None:
#             return
#         if name:
#             if t.name == name:                             # re-verified
#                 t.pending, t.pending_n, t.fails = None, 0, 0
#             else:
#                 if t.pending == name:
#                     t.pending_n += 1
#                 else:
#                     t.pending, t.pending_n = name, 1
#                 if t.pending_n >= max(1, GREET_CONFIRMATIONS):
#                     t.name, t.pending, t.pending_n, t.fails = name, None, 0, 0
#         else:
#             t.pending, t.pending_n = None, 0
#             if t.name is not None:
#                 t.fails += 1
#                 if t.fails >= 3:                           # was wrong, or people swapped
#                     t.name, t.fails = None, 0

#     # ── attention + greeting ─────────────────────────────────────────────
#     def _set_attention(self, t, now):
#         self.attention_id, self._att_since = t.id, now

#     def choose_attention(self, now):
#         """-> (track to look at | None, GreetEvent | None)"""
#         vis = self.visible(now)
#         if not vis:
#             self.attention_id = None
#             return None, None
#         cur = self.tracks.get(self.attention_id)
#         if cur is not None and cur not in vis:
#             cur = None

#         # 1. finish greeting the person we are already looking at
#         if cur is not None and now < self._lock_until:
#             return cur, None

#         # 2. someone present who is identified and NOT time-boxed -> greet them now
#         due = [t for t in vis if t.name and self.book.is_due(t.name, now)]
#         if due:
#             t = max(due, key=lambda x: x.w * x.h)          # closest first
#             self.book.mark(t.name, now)
#             self._set_attention(t, now)
#             self._lock_until = now + GREET_HOLD_SEC
#             self._after_greet = True
#             return t, GreetEvent(t.name, t.id, now)

#         # 3. everyone here has been greeted (or is unknown): just look at the people
#         closest = max(vis, key=lambda x: x.sa)
#         if cur is None or self._after_greet:
#             target = closest                       # first pick / right after the greetings
#         elif closest is not cur and closest.sa > cur.sa * FOCUS_SWITCH_MARGIN:
#             target = closest                       # someone clearly closer walked up
#         else:
#             target = cur                           # hold: no ping-pong
#         self._after_greet = False
#         if target is not cur:
#             self._set_attention(target, now)
#         return target, None


# # ════════════════════════════════════════════════════════════════════════════
# #                         TRACKER THREAD
# # ════════════════════════════════════════════════════════════════════════════
# class FaceTracker(threading.Thread):
#     """capture -> detect -> track people -> recognise (async) -> greet / attention."""

#     def __init__(self, cam, detector, recogniser, book, show_debug=False):
#         super().__init__(daemon=True)
#         self.cam, self.detector, self.recogniser = cam, detector, recogniser
#         self.book = book
#         self.people = PeopleManager(book)
#         self.show_debug = show_debug
#         self._lock = threading.Lock()
#         self._running = True
#         self.start_gate = threading.Event()
#         self.cam_w, self.cam_h = CAM_W, CAM_H

#         self._dz_x = self._dz_y = False
#         self._offset = (0.0, 0.0)
#         self._present = False
#         self._count = 0
#         self._miss = LOST_FACE_GRACE          # start as "no face" (no phantom wake-up at startup)
#         self._stall = 0
#         self._events = []
#         self._recog_busy = False
#         self._debug_was_on = False

#     def stop(self):
#         self._running = False
#         self.start_gate.set()

#     @staticmethod
#     def _dz(v, active):
#         thresh = DEAD_ZONE * (0.5 if active else 1.0)       # hysteresis: no flicker at the edge
#         if abs(v) < thresh:
#             return 0.0, False
#         s = 1.0 if v > 0 else -1.0
#         return s * (abs(v) - thresh) / (1.0 - thresh), True

#     def _recognise_async(self, tid, box):
#         def work():
#             name, ok = None, True
#             try:
#                 r = self.recogniser.identify(box)
#                 name = r.name if getattr(r, "is_known", False) else None
#             except Exception:
#                 ok = False
#             with self._lock:
#                 if ok:
#                     self.people.on_recognised(tid, name, time.time())
#                 self._recog_busy = False
#         threading.Thread(target=work, daemon=True).start()

#     def run(self):
#         last_id = 0
#         min_dt = 1.0 / DETECT_MAX_FPS if DETECT_MAX_FPS > 0 else 0.0
#         while self._running:
#             if not self.start_gate.wait(timeout=0.05):
#                 continue
#             t_loop = time.time()
#             frame = None
#             if self.cam is not None:
#                 last_id, frame = self.cam.read(last_id, 0.3)
#                 if frame is None:
#                     # no NEW frame yet. Only treat a long stall as "no face".
#                     self._stall += 1
#                     if self._stall < 6:
#                         continue
#                 else:
#                     self._stall = 0
#                     self.cam_h, self.cam_w = frame.shape[:2]

#             if frame is not None and _HAS_CV2 and frame.shape[1] != _DET_W:
#                 # detect on a small copy (fast); boxes come back in full-resolution
#                 # coordinates and recognition reads the face from the FULL frame
#                 small = cv2.resize(frame, (_DET_W, _DET_H), interpolation=cv2.INTER_AREA)
#                 faces = self.detector.detect(small, full=frame,
#                                              scale=frame.shape[1] / float(_DET_W))
#             else:
#                 faces = self.detector.detect(frame)
#             has = len(faces) > 0
#             self._miss = 0 if has else self._miss + 1
#             present = has or self._miss < LOST_FACE_GRACE   # debounce one dropped detection
#             now = time.time()

#             job, offset, labels = None, None, None
#             with self._lock:
#                 self.people.update(faces, now)
#                 target, ev = self.people.choose_attention(now)
#                 if ev is not None:
#                     self._events.append(ev)

#                 if has and target is not None:               # eyes follow the ATTENTION person
#                     nx = (target.sx - self.cam_w / 2.0) / (self.cam_w / 2.0)
#                     ny = (target.sy - self.cam_h / 2.0) / (self.cam_h / 2.0)
#                     if INVERT_X: nx = -nx
#                     if INVERT_Y: ny = -ny
#                     nx, self._dz_x = self._dz(nx, self._dz_x)
#                     ny, self._dz_y = self._dz(ny, self._dz_y)
#                     offset = (max(-1.0, min(1.0, nx)) * EYE_TRAVEL_X,
#                               max(-1.0, min(1.0, ny)) * EYE_TRAVEL_Y)

#                 if has and not self._recog_busy:             # identify the next face (one at a time)
#                     tr = self.people.next_to_recognise(now)
#                     if tr is not None:
#                         tr.last_recog = now
#                         self._recog_busy = True
#                         job = (tr.id, tr.box)

#                 if not present:
#                     self._dz_x = self._dz_y = False
#                 if offset is not None:
#                     self._offset = offset
#                 elif not present:
#                     self._offset = (0.0, 0.0)
#                 self._present, self._count = present, len(faces)
#                 if self.show_debug:
#                     labels = {id(t.box): f"{t.name or '?'}{'*' if t.id == self.people.attention_id else ''} {t.w}px"
#                               for t in self.people.visible(now)}

#             if job is not None:
#                 self._recognise_async(*job)
#             self._debug(frame, faces, labels)

#             if self.cam is None:
#                 time.sleep(1 / 30)
#             elif min_dt:
#                 time.sleep(max(0.0, min_dt - (time.time() - t_loop)))

#     def _debug(self, frame, faces, labels):
#         if not _HAS_CV2:
#             return
#         try:
#             if self.show_debug and frame is not None:
#                 d = frame.copy()                         # never draw on the shared frame
#                 for f in faces:
#                     cv2.rectangle(d, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 80), 2)
#                     cv2.putText(d, (labels or {}).get(id(f), f"{f.confidence:.2f}"),
#                                 (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 80), 1)
#                 cv2.imshow("Camera debug (D to hide)", d)
#                 cv2.waitKey(1)
#                 self._debug_was_on = True
#             elif not self.show_debug and self._debug_was_on:
#                 cv2.destroyAllWindows()
#                 self._debug_was_on = False
#         except Exception as e:                           # headless / no display
#             print(f"[debug] window disabled: {e}")
#             self.show_debug = False

#     def pop_events(self):
#         """Greetings that fired since the last call (consumed by the render loop)."""
#         with self._lock:
#             ev, self._events = self._events, []
#         return ev

#     def get_state(self):
#         now = time.time()
#         with self._lock:
#             people = [dict(id=t.id, name=t.name, px=t.w,
#                            remaining=self.book.remaining(t.name, now) if t.name else 0.0,
#                            attention=(t.id == self.people.attention_id))
#                       for t in sorted(self.people.visible(now), key=lambda t: t.sx)]
#             return dict(present=self._present, count=self._count, offset=self._offset,
#                         people=people, cooldowns=self.book.active(now))


# # ════════════════════════════════════════════════════════════════════════════
# #                              EYES  (time-based)
# # ════════════════════════════════════════════════════════════════════════════
# # Expressions of the eye set (Neon Robo Eyes Emotion Guide). DEFAULT and TIRED are the
# # old mood names: they stay as aliases so the rest of the program is unchanged.
# NEUTRAL = "NEUTRAL"; HAPPY = "HAPPY"; SAD = "SAD"; ANGRY = "ANGRY"
# SURPRISED = "SURPRISED"; SLEEPY = "SLEEPY"; CURIOUS = "CURIOUS"
# DEFAULT = NEUTRAL; TIRED = SLEEPY
# N = "N"; NE = "NE"; E = "E"; SE = "SE"; S = "S"; SW = "SW"; W = "W"; NW = "NW"
# ON = True; OFF = False
# _MOOD_ALIAS = {"DEFAULT": NEUTRAL, "TIRED": SLEEPY}

# # ── Eye shapes ───────────────────────────────────────────────────────────────
# # Every eye is ONE rounded polygon with five corner points (top-outer, top-inner,
# # bottom-inner, bottom-centre, bottom-outer). An expression is just a set of numbers:
# #   w / h       eye width / height          (guide pixels, see EYE_SCALE)
# #   gap         empty space between the eyes
# #   slant       tilts the top edge, as a fraction of the eye height
# #               +  inner side high (SAD  /  \ )      -  outer side high (ANGRY  \  / )
# #   r_to r_ti   roundness of the top-outer / top-inner corner       (0 sharp .. 1 round)
# #   r_bo r_bi   roundness of the bottom-outer / bottom-inner corner
# #   bite        round scoop cut into the bottom edge, as a fraction of the eye width
# #   yoff        vertical offset of both eyes (fraction of the canvas height)
# #   r_w r_h     width / height multiplier of the RIGHT eye only
# #   r_round     extra corner roundness for the RIGHT eye only (CURIOUS: right eye = circle)
# def _P(w, h, gap, slant=0.0, r_to=0.42, r_ti=0.42, r_bo=0.42, r_bi=0.42,
#        bite=0.0, yoff=0.0, l_w=1.0, l_h=1.0, r_w=1.0, r_h=1.0, l_round=0.0, r_round=0.0):
#     return dict(w=w, h=h, gap=gap, slant=slant, r_to=r_to, r_ti=r_ti, r_bo=r_bo,
#                 r_bi=r_bi, bite=bite, yoff=yoff, l_w=l_w, l_h=l_h, r_w=r_w, r_h=r_h, l_round=l_round, r_round=r_round)


# EYE_POSES = {
#     NEUTRAL:   _P(180, 170, 40),                                   # two soft rounded squares
#     HAPPY:     _P(151, 170, 84, r_to=1.0, r_ti=1.0, r_bo=0.0, r_bi=0.0, bite=0.25),
#     SAD:       _P(147, 198, 87, slant=0.44, r_to=0.20, r_ti=0.25, r_bo=1.0, r_bi=1.0, yoff=0.01),
#     ANGRY:     _P(148, 198, 86, slant=-0.44, r_to=0.25, r_ti=0.20, r_bo=1.0, r_bi=1.0),
#     SURPRISED: _P(144, 213, 88, r_to=1.0, r_ti=1.0, r_bo=1.0, r_bi=1.0),          # tall capsules
#     SLEEPY:    _P(196, 125, 37, r_to=1.0, r_ti=1.0, r_bo=1.0, r_bi=1.0, yoff=0.03),  # flat capsules
#     CURIOUS:   _P(170, 164, 53, r_w=1.008, r_h=1.053, r_round=0.57),  # square + circle
# }

# # Spring per parameter: (omega = speed in rad/s, zeta = damping; <1 = tiny overshoot).
# # Different speeds per parameter make an expression change feel staggered and organic.
# EYE_SPRING = {
#     "l_w": (7.0, 0.78), "l_h": (7.0, 0.78),
#     "l_round": (6.5, 0.90),
#     "w": (7.5, 0.78), "h": (7.5, 0.78), "gap": (7.0, 0.85),
#     "slant": (6.0, 0.70),                                   # slant lags a little
#     "r_to": (6.5, 0.90), "r_ti": (6.5, 0.90), "r_bo": (6.5, 0.90), "r_bi": (6.5, 0.90),
#     "bite": (5.5, 0.95),                                    # scoop forms gradually
#     "yoff": (6.5, 0.85), "r_w": (7.0, 0.78), "r_h": (7.0, 0.78), "r_round": (6.5, 0.90),
# }
# EYE_GLOW_LAYERS = ((28, 10), (19, 18), (11, 30), (5, 42))     # (padding px, alpha)
# EYE_GLOW_PAD = EYE_GLOW_LAYERS[0][0]
# EYE_GLOW = (0, 235, 255)          # soft halo colour
# EYE_FILL = (0, 250, 254)          # solid neon-cyan eye body (as in the emotion guide)
# EYE_EDGE_MARGIN = 2               # eyes never slide further than this from the canvas edge
# EYE_BITE_FULL = 0.08              # bite size at which the scoop already spans the bottom edge


# def _clamp(v, lo, hi):
#     return max(lo, min(hi, v))


# def _rounded_polygon(verts, requests, samples=14):
#     """Round the corners of a polygon with exact circular arcs.

#     requests: per corner either a radius in px, or ("t", fraction) = tangent length as a
#     fraction of the shorter neighbouring edge (used for the bottom scoop). Always returns
#     len(verts) * samples points, even for sharp corners, so shapes morph point by point."""
#     n = len(verts)
#     info = []
#     for i in range(n):
#         p, a, b = verts[i], verts[i - 1], verts[(i + 1) % n]
#         d1 = (a[0] - p[0], a[1] - p[1])
#         d2 = (b[0] - p[0], b[1] - p[1])
#         l1, l2 = math.hypot(*d1), math.hypot(*d2)
#         if l1 < 1e-6 or l2 < 1e-6:
#             info.append(None)
#             continue
#         u1 = (d1[0] / l1, d1[1] / l1)
#         u2 = (d2[0] / l2, d2[1] / l2)
#         half = math.acos(_clamp(u1[0] * u2[0] + u1[1] * u2[1], -1.0, 1.0)) / 2.0
#         req = requests[i]
#         t = req[1] * min(l1, l2) if isinstance(req, tuple) else req / max(math.tan(half), 1e-9)
#         info.append([p, u1, u2, t, math.sin(half)])

#     fit = []                                   # neighbouring arcs must fit on their shared edge
#     for i in range(n):
#         j = (i + 1) % n
#         if info[i] is None or info[j] is None:
#             fit.append(1.0)
#             continue
#         length = math.hypot(verts[j][0] - verts[i][0], verts[j][1] - verts[i][1])
#         need = info[i][3] + info[j][3]
#         fit.append(1.0 if need <= length or need <= 1e-9 else length / need)

#     pts = []
#     for i in range(n):
#         if info[i] is None:
#             pts.extend([verts[i]] * samples)
#             continue
#         p, u1, u2, t, weight = info[i]
#         t *= min(fit[i - 1], fit[i])
#         t1 = (p[0] + u1[0] * t, p[1] + u1[1] * t)
#         t2 = (p[0] + u2[0] * t, p[1] + u2[1] * t)
#         for k in range(samples):
#             s_ = k / (samples - 1)
#             b0, b1, b2 = (1 - s_) ** 2, 2 * s_ * (1 - s_) * weight, s_ * s_
#             tot = b0 + b1 + b2
#             pts.append(((b0 * t1[0] + b1 * p[0] + b2 * t2[0]) / tot,
#                         (b0 * t1[1] + b1 * p[1] + b2 * t2[1]) / tot))
#     return pts


# def _eye_outline(w, h, slant, r_to, r_ti, r_bo, r_bi, bite, mirror=False):
#     """Outline of one eye centred on (0, 0). Left-eye orientation, or mirrored for the right."""
#     hw, hh = w / 2.0, h / 2.0
#     drop_out = max(0.0, slant) * h               # how far the outer top corner is lowered
#     drop_in = max(0.0, -slant) * h               # how far the inner top corner is lowered
#     sag = _clamp(bite * w, 0.0, min(0.45 * h, 0.8 * hw))     # depth of the bottom scoop
#     rise = 0.0
#     if sag > 1e-4:                               # where the scoop's tangent lines meet
#         rise = min(2.0 * sag * hw * hw / (hw * hw - sag * sag), 0.95 * h)
#     fade = _clamp(sag / (EYE_BITE_FULL * w), 0.0, 1.0) if w > 1e-6 else 0.0
#     verts = [(-hw, -hh + drop_out), (hw, -hh + drop_in), (hw, hh),
#              (0.0, hh - rise), (-hw, hh)]
#     m = max(0.0, min(w, h)) / 2.0
#     pts = _rounded_polygon(verts, [_clamp(r_to, 0, 1) * m, _clamp(r_ti, 0, 1) * m,
#                                    _clamp(r_bi, 0, 1) * m, ("t", fade),
#                                    _clamp(r_bo, 0, 1) * m])
#     return [(-x if mirror else x, y) for x, y in pts]


# def _build_eye_sprite(w, h, shape, mirror):
#     """Pre-render one eye with its glow. -> (surface, centre_x, centre_y inside the surface).
#     Only rebuilt when the SHAPE changes; moving the eyes around just blits the sprite."""
#     outer = _eye_outline(w + 2 * EYE_GLOW_PAD, h + 2 * EYE_GLOW_PAD, *shape, mirror=mirror)
#     x0 = math.floor(min(p[0] for p in outer)) - 2
#     y0 = math.floor(min(p[1] for p in outer)) - 2
#     sw = math.ceil(max(p[0] for p in outer)) - x0 + 3
#     sh = math.ceil(max(p[1] for p in outer)) - y0 + 3
#     local = lambda pts: [(int(round(x - x0)), int(round(y - y0))) for x, y in pts]
#     spr = pygame.Surface((sw, sh), pygame.SRCALPHA)
#     for pad, alpha in EYE_GLOW_LAYERS:                      # soft halo, outermost first
#         layer = pygame.Surface((sw, sh), pygame.SRCALPHA)
#         pygame.draw.polygon(layer, (*EYE_GLOW, alpha),
#                             local(_eye_outline(w + 2 * pad, h + 2 * pad, *shape, mirror=mirror)))
#         spr.blit(layer, (0, 0))
#     pygame.draw.polygon(spr, EYE_FILL, local(_eye_outline(w, h, *shape, mirror=mirror)))
#     return spr, -x0, -y0


# class RoboEyes:
#     """Neon robot eyes. Same public interface as before (set_mood, set_offset, blink, ...),
#     so the tracking / greeting code is untouched. Each expression is a set of numbers
#     (EYE_POSES) and every number glides to its new value on its own spring, so one
#     expression MORPHS into the next instead of switching. All motion is time-based (dt)."""

#     REF_FPS = 60.0

#     def __init__(self, surface: pygame.Surface):
#         self._surf = surface
#         self._w, self._h = surface.get_size()
#         self._clock = pygame.time.Clock()

#         # Reference layout used ONLY for the idle-wander range (unchanged from before).
#         self.eye_l_width = self.eye_r_width = 110
#         self.eye_l_height = self.eye_r_height = 140
#         self.space_between = 40

#         self._off_x = self._off_y = 0.0        # drawn offset
#         self._toff_x = self._toff_y = 0.0      # target offset
#         self._mood = NEUTRAL
#         self._pose = dict(EYE_POSES[NEUTRAL])  # the shape being drawn right now
#         self._pvel = {k: 0.0 for k in self._pose}
#         self._ptarget = EYE_POSES[NEUTRAL]     # the shape it is morphing towards

#         self._blink_state = "open"; self._blink_lid = 0.0
#         self._blink_left = self._blink_right = True
#         self._lid_l = self._lid_r = 0.0        # how closed each eye is (0 open .. 1 shut)
#         self._laugh_active = False; self._laugh_y = 0.0; self._laugh_dir = 1; self._laugh_count = 0
#         self._conf_active = False; self._conf_x = 0.0; self._conf_dir = 1; self._conf_count = 0

#         self._autoblink = False
#         self._autoblink_timer = time.time()
#         self._autoblink_next = 3.0; self._autoblink_interval = 3.0; self._autoblink_variation = 2.0
#         self._idle = False; self._idle_suppressed = False
#         self._idle_timer = time.time()
#         self._idle_next = 3.5; self._idle_interval = 3.5; self._idle_variation = 2.0

#         self.LERP_LID = LERP_LID               # (unused now: shapes morph with EYE_SPRING)
#         self.LERP_POS = LERP_POS
#         self._cache = {}                       # pre-rendered eye sprites
#         self._build_positions()

#     def begin(self, w, h, fps=60):
#         self._w, self._h = w, h
#         self._build_positions()

#     def set_surface(self, surface):
#         """Draw onto a different surface (entering / leaving fullscreen)."""
#         self._surf = surface
#         self.begin(surface.get_width(), surface.get_height())

#     def _build_positions(self):
#         max_x = self._w // 2 - self.eye_l_width - self.space_between // 2 - 20
#         max_y = self._h // 2 - self.eye_l_height // 2 - 16
#         hx = max_x // 2
#         self._positions = {DEFAULT: (0, 0), N: (0, -max_y), S: (0, max_y),
#                            W: (-hx, 0), E: (hx, 0), NW: (-hx, -max_y), NE: (hx, -max_y),
#                            SW: (-hx, max_y), SE: (hx, max_y)}

#     # ── public API ───────────────────────────────────────────────────────
#     def set_mood(self, mood):
#         """Morph towards an expression: NEUTRAL HAPPY SAD ANGRY SURPRISED SLEEPY CURIOUS
#         (the old names DEFAULT / TIRED still work)."""
#         mood = _MOOD_ALIAS.get(mood, mood)
#         if mood not in EYE_POSES:
#             mood = NEUTRAL
#         self._mood = mood
#         self._ptarget = EYE_POSES[mood]

#     def set_position(self, direction):
#         pos = self._positions.get(direction, (0, 0))
#         self._toff_x, self._toff_y = float(pos[0]), float(pos[1])

#     def set_offset(self, ox, oy, immediate=False):
#         """Set the eye target. immediate=True also jumps the drawn position (use when the
#         value is already smoothed, e.g. by the gaze spring) so no second lag is added."""
#         self._toff_x, self._toff_y = ox, oy
#         if immediate:
#             self._off_x, self._off_y = ox, oy

#     def suppress_idle(self, active): self._idle_suppressed = active

#     def blink(self, left=True, right=True):
#         if self._blink_state != "open": return
#         self._blink_state = "closing"; self._blink_lid = 0.0
#         self._blink_left, self._blink_right = left, right

#     def anim_laugh(self):
#         if self._laugh_active or self._conf_active: return
#         self._laugh_active = True; self._laugh_y = 0.0; self._laugh_dir = 1; self._laugh_count = 0

#     def anim_confused(self):
#         if self._conf_active or self._laugh_active: return
#         self._conf_active = True; self._conf_x = 0.0; self._conf_dir = 1; self._conf_count = 0

#     def set_autoblinker(self, active, interval=3.0, variation=2.0):
#         self._autoblink = active
#         self._autoblink_interval, self._autoblink_variation = interval, variation
#         self._autoblink_timer = time.time()
#         self._autoblink_next = interval + random.random() * variation

#     def set_idle_mode(self, active, interval=3.5, variation=2.0):
#         self._idle = active
#         self._idle_interval, self._idle_variation = interval, variation
#         self._idle_timer = time.time()
#         self._idle_next = interval + random.random() * variation
#         if not active:
#             self._toff_x = self._toff_y = 0.0

#     def update(self, dt=None):
#         """Advance + draw one frame. dt in seconds (pass the render loop's dt)."""
#         if dt is None:
#             dt = self._clock.tick() / 1000.0        # no arg => measures only, never sleeps
#         self._tick(max(0.001, min(dt, 0.25)))

#     # ── internals ────────────────────────────────────────────────────────
#     @staticmethod
#     def _lerp(a, b, t): return a + (b - a) * t

#     def _tick(self, dt):
#         k = dt * self.REF_FPS                      # "how many 60fps frames just passed"
#         now = time.time()

#         if self._autoblink and self._blink_state == "open":
#             if now - self._autoblink_timer >= self._autoblink_next:
#                 self.blink()
#                 self._autoblink_timer = now
#                 self._autoblink_next = self._autoblink_interval + random.random() * self._autoblink_variation

#         if self._idle and not self._idle_suppressed and not self._laugh_active and not self._conf_active:
#             if now - self._idle_timer >= self._idle_next:
#                 self.set_position(random.choice([DEFAULT, N, NE, E, SE, S, SW, W, NW]))
#                 self._idle_timer = now
#                 self._idle_next = self._idle_interval + random.random() * self._idle_variation

#         self._update_blink(k)

#         jx = jy = 0.0
#         if self._laugh_active:
#             self._laugh_y += self._laugh_dir * 5 * k
#             if abs(self._laugh_y) >= 14:
#                 self._laugh_dir *= -1; self._laugh_count += 1
#             if self._laugh_count >= 8:
#                 self._laugh_active = False; self._laugh_y = 0.0
#             jy = self._laugh_y
#         if self._conf_active:
#             self._conf_x += self._conf_dir * 6 * k
#             if abs(self._conf_x) >= 18:
#                 self._conf_dir *= -1; self._conf_count += 1
#             if self._conf_count >= 8:
#                 self._conf_active = False; self._conf_x = 0.0
#             jx = self._conf_x

#         pos_f = 1.0 - (1.0 - self.LERP_POS) ** k
#         self._off_x = self._lerp(self._off_x, self._toff_x, pos_f)
#         self._off_y = self._lerp(self._off_y, self._toff_y, pos_f)
#         self._step_pose(dt)
#         self._draw(jx, jy)

#     def _update_blink(self, k):
#         if self._blink_state == "closing":
#             self._blink_lid = min(self._blink_lid + 0.15 * k, 1.0)
#             if self._blink_lid >= 1.0: self._blink_state = "opening"
#         elif self._blink_state == "opening":
#             self._blink_lid = max(self._blink_lid - 0.12 * k, 0.0)
#             if self._blink_lid <= 0.0: self._blink_state = "open"
#         live = self._blink_state != "open"
#         self._lid_l = self._blink_lid if live and self._blink_left else 0.0
#         self._lid_r = self._blink_lid if live and self._blink_right else 0.0

#     def _step_pose(self, dt):
#         """Move every shape number one step towards the current expression (damped springs,
#         small fixed sub-steps so it is stable and identical at any frame rate)."""
#         dt = min(dt, 0.05)
#         steps = max(1, int(math.ceil(dt * 240.0)))
#         h = dt / steps
#         speed = max(0.01, MORPH_SPEED)
#         for name, (omega, zeta) in EYE_SPRING.items():
#             x, v, target = self._pose[name], self._pvel[name], self._ptarget[name]
#             scale = max(1.0, abs(target))
#             if abs(x - target) <= 0.002 * scale and abs(v) <= 0.01 * scale:
#                 self._pose[name], self._pvel[name] = target, 0.0      # settled: stop exactly
#                 continue
#             w = omega * speed
#             for _ in range(steps):
#                 v += (w * w * (target - x) - 2.0 * zeta * w * v) * h
#                 x += v * h
#             self._pose[name], self._pvel[name] = x, v

#     def _sprite(self, w, h, shape, mirror):
#         key = (round(w * 4), round(h * 4), tuple(round(v * 500) for v in shape), mirror)
#         spr = self._cache.get(key)
#         if spr is None:
#             if len(self._cache) > 64:
#                 self._cache.clear()
#             spr = self._cache[key] = _build_eye_sprite(w, h, shape, mirror)
#         return spr

#     def _draw(self, jx, jy):
#         s = self._surf
#         s.fill(BLACK)
#         p = self._pose
#         unit = EYE_SCALE * self._w / 640.0         # guide pixels -> canvas pixels
#         wl = max(4.0, p["w"] * p["l_w"] * unit)
#         wr = max(4.0, p["w"] * p["r_w"] * unit)
#         base_h = max(4.0, p["h"] * unit)
#         # a blink squeezes the eye itself (no eyelid is drawn)
#         hl = max(4.0, p["h"] * p["l_h"] * max(0.035, 1.0 - self._lid_l * 0.965))
#         hr = max(4.0, p["h"] * p["r_h"] * max(0.035, 1.0 - self._lid_r * 0.965))
#         gap = max(0.0, p["gap"] * unit)

#         cx, cy = self._w / 2.0, self._h / 2.0 + p["yoff"] * self._h
#         ox, oy = int(self._off_x) + int(jx), int(self._off_y) + int(jy)
#         # keep the whole eye pair on the canvas, whatever the expression's width/height
#         lo = EYE_EDGE_MARGIN - (cx - gap / 2 - wl)
#         hi = (self._w - EYE_EDGE_MARGIN) - (cx + gap / 2 + wr)
#         ox = _clamp(ox, lo, hi) if lo <= hi else (lo + hi) / 2.0
#         half_h = max(hl, hr) / 2.0
#         lo = EYE_EDGE_MARGIN - (cy - half_h)
#         hi = (self._h - EYE_EDGE_MARGIN) - (cy + half_h)
#         oy = _clamp(oy, lo, hi) if lo <= hi else (lo + hi) / 2.0

#         el = p["l_round"]
#         left = (
#             p["slant"],
#             p["r_to"] + el,
#             p["r_ti"] + el,
#             p["r_bo"] + el,
#             p["r_bi"] + el,
#             p["bite"],
#         )
#         er = p["r_round"]
#         right = (
#             p["slant"],
#             p["r_to"] + er,
#             p["r_ti"] + er,
#             p["r_bo"] + er,
#             p["r_bi"] + er,
#             p["bite"],
#         )

#         y = cy + oy
#         spr, sx, sy = self._sprite(wl, hl, left, False)
#         s.blit(spr, (int(round(cx - gap / 2 - wl / 2 + ox)) - sx, int(round(y)) - sy))
#         spr, sx, sy = self._sprite(wr, hr, right, True)
#         s.blit(spr, (int(round(cx + gap / 2 + wr / 2 + ox)) - sx, int(round(y)) - sy))


# class GazeSmoother:
#     """Critically-damped spring (SmoothDamp): position AND velocity persist between frames,
#     so late / noisy / missing detections never make the eyes stop, stick or jump."""

#     def __init__(self, smooth_time):
#         self.smooth_time = smooth_time
#         self.x = self.y = self.vx = self.vy = 0.0

#     def snap(self, x, y):
#         self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0

#     def _axis(self, cur, target, vel, dt):
#         omega = 2.0 / max(1e-3, self.smooth_time)
#         k = omega * dt
#         decay = 1.0 / (1.0 + k + 0.48 * k * k + 0.235 * k * k * k)
#         change = cur - target
#         tmp = (vel + omega * change) * dt
#         vel = (vel - omega * tmp) * decay
#         out = target + (change + tmp) * decay
#         if (target - cur > 0) == (out > target):          # never overshoot
#             out, vel = target, 0.0
#         return out, vel

#     def update(self, tx, ty, dt):
#         dt = max(1e-3, min(dt, 0.05))
#         self.x, self.vx = self._axis(self.x, tx, self.vx, dt)
#         self.y, self.vy = self._axis(self.y, ty, self.vy, dt)
#         return self.x, self.y


# # ── BehaviourManager hook ────────────────────────────────────────────────────
# #   from roboeyes_face_fixed import eyes_set_emotion
# #   eyes_set_emotion(result.emotion)
# _global_emotion_ref = {"value": "neutral"}

# def eyes_set_emotion(emotion: str):
#     """Thread-safe hook; the render loop reads it every frame (as do the 1-8 keys)."""
#     _global_emotion_ref["value"] = emotion.lower().strip()


# # ── Greeting hook ────────────────────────────────────────────────────────────
# def on_greet(name: str):
#     """Called once each time a person is greeted (after the time-box check).
#     Put speech here, e.g. your controller_tts_wiring: speak(f"Hello {name}")."""
#     print(f"[greet] Hello, {name}!")


# def _fmt(sec):
#     m, s_ = divmod(int(math.ceil(max(0.0, sec))), 60)
#     return f"{m}:{s_:02d}"


# # ════════════════════════════════════════════════════════════════════════════
# #                                  MAIN
# # ════════════════════════════════════════════════════════════════════════════
# def main(argv=None):
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--demo", action="store_true", help="fake sweeping face, no camera/InsightFace")
#     ap.add_argument("--fullscreen", action="store_true")
#     ap.add_argument("--debug", action="store_true", help="open the camera debug window")
#     ap.add_argument("--greet-cooldown", type=float, default=None,
#                     help="override GREET_COOLDOWN_SEC in seconds (e.g. 20 to test)")
#     ap.add_argument("--run-seconds", type=float, default=0, help=argparse.SUPPRESS)
#     args, _ = ap.parse_known_args(argv)
#     if args.greet_cooldown is not None:
#         globals()["GREET_COOLDOWN_SEC"] = args.greet_cooldown
#     os.chdir(ROOT)                                       # relative faces/ paths just work

#     pygame.init()
#     pygame.display.set_caption("RoboEyes — Face Tracking")
#     fullscreen = args.fullscreen or START_FULLSCREEN
#     display = screen = eye_surf = fs_buf = None
#     canvas_w = canvas_h = eyes_h = 0
#     eyes = RoboEyes(pygame.Surface((SCREEN_W, SCREEN_H)))

#     def apply_layout():
#         """(Re)build the window + drawing surfaces for windowed or fullscreen mode.
#         Fullscreen: the canvas gets the SAME SHAPE as the screen and the eyes fill it
#         (no black bars); it is scaled up to the screen once per frame."""
#         nonlocal display, screen, eye_surf, fs_buf, canvas_w, canvas_h, eyes_h
#         if fullscreen:
#             display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
#             dw, dh = display.get_size()
#             canvas_w = SCREEN_W
#             canvas_h = max(SCREEN_H, int(round(SCREEN_W * dh / dw)))
#             eyes_h = canvas_h
#             fs_buf = pygame.Surface((dw, dh))
#             pygame.mouse.set_visible(False)
#         else:
#             canvas_w, canvas_h, eyes_h = SCREEN_W, SCREEN_H + INFO_H, SCREEN_H
#             display = pygame.display.set_mode((canvas_w, canvas_h))
#             fs_buf = None
#             pygame.mouse.set_visible(True)
#         screen = pygame.Surface((canvas_w, canvas_h))
#         eye_surf = pygame.Surface((SCREEN_W, eyes_h))
#         eyes.set_surface(eye_surf)

#     apply_layout()
#     gaze = GazeSmoother(GAZE_SMOOTH_TIME)

#     # ── camera + vision (fall back to demo on any failure) ───────────
#     cam, detector, recogniser, on_gpu = None, None, None, False
#     demo = args.demo or not _HAS_CV2
#     if not demo:
#         cam = CameraStream()
#         if not cam.open():
#             print("[main] No camera — running DEMO mode (fake sweeping face)")
#             cam, demo = None, True
#     if not demo:
#         try:
#             detector, recogniser, on_gpu = build_vision()
#         except Exception as e:
#             import traceback; traceback.print_exc()
#             print(f"[main] InsightFace load failed ({e}) — running DEMO mode")
#             if cam: cam.release()
#             cam, demo = None, True
#     if demo:
#         detector, recogniser = _StubDetector(), _StubRecogniser()

#     book = GreetingBook(GREET_COOLDOWN_SEC,
#                         os.path.join(ROOT, GREET_PERSIST_FILE) if GREET_PERSIST else None)
#     tracker = FaceTracker(cam, detector, recogniser, book,
#                           show_debug=SHOW_DEBUG_AT_START or args.debug)
#     tracker.start()

#     eyes.set_mood(CURIOUS)
#     eyes.set_autoblinker(ON, 5, 2)
#     eyes.set_idle_mode(ON, 4, 2)
#     eyes_set_emotion("neutral")
    
#     startup_started = time.monotonic()
#     startup_complete = False

#     font = pygame.font.SysFont("monospace", 13)
#     font_b = pygame.font.SysFont("monospace", 13, bold=True)
#     font_h = pygame.font.SysFont("monospace", 24, bold=True)      # greeting caption in fullscreen
#     clock = pygame.time.Clock()
#     mode = "DEMO" if demo else f"{cam.backend}/{'GPU' if on_gpu else 'CPU'}"
#     had_face, last_applied = False, ""
#     hello_name, hello_until, greet_emotion_until = "", 0.0, 0.0
#     hud_on = not (fullscreen and FULLSCREEN_HIDE_HUD)
#     t_start = last_t = time.time()

#     print(f"\nRunning [{mode}] — 1-8 emotion | D debug window | F fullscreen | H info | ESC quit\n")

#     running = True
#     try:
#         while running:
#             now = time.time()
#             dt = now - last_t
#             last_t = now

#             for ev in pygame.event.get():
#                 if ev.type == pygame.QUIT:
#                     running = False
#                 elif ev.type == pygame.KEYDOWN:
#                     if ev.key == pygame.K_ESCAPE: running = False
#                     elif ev.key in KEY_EMOTIONS: eyes_set_emotion(KEY_EMOTIONS[ev.key])
#                     elif ev.key == pygame.K_d: tracker.show_debug = not tracker.show_debug
#                     elif ev.key == pygame.K_h: hud_on = not hud_on
#                     elif ev.key == pygame.K_f:
#                         fullscreen = not fullscreen
#                         apply_layout()
#                         hud_on = not (fullscreen and FULLSCREEN_HIDE_HUD)
#             if args.run_seconds and now - t_start > args.run_seconds:
#                 running = False

#             st = tracker.get_state()
#             present = st["present"]

#             if present and not had_face:                       # wake up
#                 eyes.suppress_idle(True)
#                 eyes.set_idle_mode(OFF)
#                 eyes.set_autoblinker(ON, 3, 1)
#                 eyes.blink()
#                 gaze.snap(eyes._off_x, eyes._off_y)            # start where the eyes really are
#                 eyes_set_emotion("neutral")
#                 last_applied = ""
#                 print("[face] Face detected — tracking")
#             elif not present and had_face:                     # sleep
#                 eyes.suppress_idle(False)
#                 eyes.set_offset(0.0, 0.0)                      # glides back to centre
#                 eyes.set_mood(TIRED)
#                 eyes.set_idle_mode(ON, 4, 2)
#                 eyes.set_autoblinker(ON, 5, 2)
#                 eyes_set_emotion("calm")
#                 greet_emotion_until = 0.0
#                 print("[face] Face lost — standby")
#             had_face = present

#             # ── greetings fired by the tracker (already time-boxed) ──
#             for ev in tracker.pop_events():
#                 hello_name, hello_until = ev.name, now + NAME_HOLD
#                 if GREET_EMOTION:
#                     eyes_set_emotion(GREET_EMOTION)
#                     greet_emotion_until = now + GREET_HOLD_SEC
#                 on_greet(ev.name)
#             if greet_emotion_until and now > greet_emotion_until:
#                 greet_emotion_until = 0.0
#                 if _global_emotion_ref["value"] == GREET_EMOTION:
#                     eyes_set_emotion("neutral")

#             if present:
#                 gx, gy = gaze.update(st["offset"][0], st["offset"][1], dt)
#                 eyes.set_offset(gx, gy, immediate=True)        # already smooth: no 2nd lag

#             emotion = _global_emotion_ref["value"]
#             if present and emotion != last_applied:
#                 eyes.set_mood(EMOTION_TO_MOOD.get(emotion, DEFAULT))
#                 anim = EMOTION_TO_ANIM.get(emotion)
#                 if anim == "laugh": eyes.anim_laugh()
#                 elif anim == "confused": eyes.anim_confused()
#                 last_applied = emotion

#             if not startup_complete:
#                 elapsed = time.monotonic() - startup_started

#                 neutral_pose = dict(EYE_POSES[NEUTRAL])
#                 startup_pose = dict(neutral_pose)

#                 # Each phase lasts 0.75 seconds: right, centre, left, centre.
#                 phase = min(int(elapsed / 0.75), 3)
#                 phase_t = (elapsed - phase * 0.75) / 0.75

#                 # Smoothstep easing avoids abrupt starts/stops.
#                 blend = phase_t * phase_t * (3.0 - 2.0 * phase_t)

#                 # Offset range: use 70% of the normal horizontal gaze range.
#                 gaze_right = eyes._positions[E][0] * 0.70
#                 gaze_left = eyes._positions[W][0] * 0.70
                
#                 if phase == 0:  # centre -> right
#                     eyes.set_offset(gaze_right * blend, 0.0)
#                     startup_pose["w"] = neutral_pose["w"] * (1.0 - 0.06 * blend)
#                     startup_pose["h"] = neutral_pose["h"] * (1.0 - 0.06 * blend)
#                     startup_pose["r_w"] = 1.20
#                     startup_pose["r_h"] = 1.20
#                     startup_pose["r_round"] = 0.57 * blend
                    
#                 elif phase == 1:  # right -> centre
#                     eyes.set_offset(gaze_right * (1.0 - blend), 0.0)
#                     startup_pose["w"] = neutral_pose["w"] * (0.94 + 0.06 * blend)
#                     startup_pose["h"] = neutral_pose["h"] * (0.94 + 0.06 * blend)
#                     startup_pose["r_w"] = 1.08 - 0.08 * blend
#                     startup_pose["r_h"] = 1.08 - 0.08 * blend
#                     startup_pose["r_round"] = 0.57 * (1.0 - blend)
                    
#                 elif phase == 2:  # centre -> left
#                     eyes.set_offset(gaze_left * blend, 0.0)
#                     startup_pose["l_w"] = 1.0 + 0.20 * blend
#                     startup_pose["l_h"] = 1.0 + 0.20 * blend
#                     startup_pose["r_w"] = 1.0 - 0.06 * blend
#                     startup_pose["r_h"] = 1.0 - 0.06 * blend
#                     startup_pose["l_round"] = 0.57 * blend
                    
#                 else:  # left -> centre
#                     eyes.set_offset(gaze_left * (1.0 - blend), 0.0)
#                     startup_pose["l_w"] = 1.08 - 0.08 * blend
#                     startup_pose["l_h"] = 1.08 - 0.08 * blend
#                     startup_pose["r_w"] = 0.94 + 0.06 * blend
#                     startup_pose["r_h"] = 0.94 + 0.06 * blend
#                     startup_pose["l_round"] = 0.57 * (1.0 - blend)
                    
#                 eyes._ptarget = startup_pose
                
#                 if elapsed >= 3.0:
#                     startup_complete = True
#                     eyes._ptarget = EYE_POSES[NEUTRAL]
#                     eyes.set_offset(0.0, 0.0)
#                     tracker.start_gate.set()
#             eyes.update(dt)

#             # ── render ───────────────────────────────────────────────
#             screen.fill((8, 8, 8))
#             screen.blit(eye_surf, (0, 0))

#             hud_top = canvas_h - INFO_H if fullscreen else eyes_h
#             sy = hud_top + 8
#             if hud_on:
#                 if fullscreen:                                   # translucent strip over the eyes
#                     strip = pygame.Surface((canvas_w, INFO_H), pygame.SRCALPHA)
#                     strip.fill((0, 0, 0, 170))
#                     screen.blit(strip, (0, hud_top))
#                 pygame.draw.line(screen, (28, 28, 28), (0, hud_top), (canvas_w, hud_top))
#                 screen.blit(font.render(f"faces: {st['count']}", True,
#                                         (0, 210, 80) if present else (60, 60, 60)), (12, sy))
#                 screen.blit(font.render(
#                     f"offset x:{eyes._toff_x:+.0f}  fps:{clock.get_fps():4.1f}  "
#                     f"det:{getattr(detector, 'last_ms', 0):3.0f}ms  {mode}", True, (60, 60, 80)),
#                     (12, sy + 18))
#                 # who is in frame, who is being looked at (>), time-box left, face width
#                 parts = []
#                 for p in st["people"]:
#                     tag = (_fmt(p["remaining"]) if p["name"] and p["remaining"] > 0
#                            else ("ready" if p["name"] else "..."))
#                     parts.append(f"{'>' if p['attention'] else ''}{p['name'] or '?'} {tag} {p['px']}px")
#                 here = {p["name"] for p in st["people"] if p["name"]}
#                 parts += [f"({n} {_fmt(r)})" for n, r in st["cooldowns"] if n not in here]
#                 if parts:
#                     screen.blit(font.render(("in frame: " + " | ".join(parts))[:82], True,
#                                             (90, 120, 90)), (12, sy + 36))
#                 em = font.render(f"emotion: {emotion}", True, (100, 100, 100))
#                 screen.blit(em, (canvas_w - em.get_width() - 12, sy))
#                 screen.blit(font.render(
#                     "1-8: emotion   D: debug   F: fullscreen   H: info   ESC: quit",
#                     True, (55, 55, 55)), (12, canvas_h - 18))

#             if hello_name and now < hello_until:                 # greeting caption
#                 if hud_on:
#                     t = font_b.render(f"Hello, {hello_name}!", True, CYAN)
#                     screen.blit(t, (canvas_w // 2 - t.get_width() // 2, sy))
#                 else:                                            # fullscreen, info hidden
#                     t = font_h.render(f"Hello, {hello_name}!", True, CYAN)
#                     screen.blit(t, (canvas_w // 2 - t.get_width() // 2, canvas_h - 44))

#             if fullscreen:
#                 if FULLSCREEN_SMOOTH:
#                     pygame.transform.smoothscale(screen, fs_buf.get_size(), fs_buf)
#                 else:
#                     pygame.transform.scale(screen, fs_buf.get_size(), fs_buf)
#                 display.blit(fs_buf, (0, 0))
#             else:
#                 display.blit(screen, (0, 0))
#             pygame.display.flip()
#             clock.tick(RENDER_FPS)                              # the ONLY frame limiter
#     except KeyboardInterrupt:
#         pass
#     finally:
#         tracker.stop()
#         tracker.join(timeout=2.0)
#         if cam: cam.release()
#         if _HAS_CV2:
#             try: cv2.destroyAllWindows()
#             except Exception: pass
#         try: detector.release()
#         except Exception: pass
#         pygame.quit()


# if __name__ == "__main__":
#     main()

#---------------------------------------------------------------------------------------------------------------------------------------
"""
roboeyes_face_fixed.py — robot eyes + face tracking, rebuilt to run smoothly.
=============================================================================
Drop-in replacement for the single-loop script (same keys, same look, same
vision/face_detect.py + vision/face_recognition.py + config.py).

WHY THE OLD VERSION WAS LAGGY            WHAT THIS VERSION DOES
-----------------------------------------------------------------------------
capture+detect+recognise+draw in ONE     capture thread  -> always the NEWEST frame
loop (frame time = sum of all)           tracker thread  -> detect / smooth / recognise
                                         render thread   -> eyes at a steady 60 fps
appsink had no max-buffers=1, so old     appsink drop=true max-buffers=1: only the
frames queued up (seconds of delay)      newest frame is kept, never stale video
InsightFace app.get() = detector +       detector ONLY per frame (FastDetector); the
2 landmark models + gender/age +         512-d embedding is computed lazily, on the
recognition EVERY frame                  recognition thread, only when needed
640x480 squeezed from a 16:9 sensor     640x360 (true 16:9) scaled by the Jetson's
mode (stretched faces)                   hardware (nvvidconv), no CPU resize
animation moved a fixed step per FRAME   animation is time-based (dt) -> same speed at
(slow motion when fps drops)             any fps; eye position uses a spring
double 60fps clock + inline cv2 window   one clock, debug window off by default

GREETING RULES (time-boxing)
-----------------------------------------------------------------------------
* Every face in the frame is recognised and followed (not just the biggest one).
* Each person is greeted ONCE, then time-boxed for GREET_COOLDOWN_SEC (3 min).
  The remaining time is remembered even if the person leaves the frame and comes
  back (GREET_PERSIST=True also remembers across restarts).
* In a group the eyes go to whoever still needs greeting, hold on them while
  greeting, then move to the next one. When everyone present has been greeted
  they simply look around at the people in the frame.

Run:   python trail2nov.py     (--demo  --fullscreen  --debug  --greet-cooldown 20)
Keys:  1-8 emotion   D debug window   F fullscreen   H info overlay   ESC quit
All tweakable values are in the SETTINGS block just below.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import threading
import time

import numpy as np
import pygame

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False
    print("[eyes] OpenCV not found — demo mode only")

try:
    import config as _config
except ImportError:
    _config = None

# ════════════════════════════════════════════════════════════════════════════
#                                SETTINGS
# ════════════════════════════════════════════════════════════════════════════
# ── Camera ──────────────────────────────────────────────────────────────────
CAMERA_BACKEND   = "auto"   # auto (Jetson -> gstreamer, then opencv) | gstreamer | opencv
CAM_W, CAM_H     = 1280, 720 # capture size. KEEP 16:9 (IMX219 mode is 1280x720; 4:3 would
                            # stretch faces). FULL resolution is what gives you RANGE: faces
                            # are recognised from THIS frame, so a far-away face has 2x the pixels.
DETECT_W         = 640      # face DETECTION runs on a copy shrunk to this width (fast); boxes
                            # are scaled back up. 0 = detect on the full frame (slower)
CAM_FPS          = 30
CAM_FLIP         = 2        # 0 none | 2 rotate-180 | 4 h-flip | 6 v-flip
CAM_INDEX        = 0        # only for the "opencv" backend (USB webcam)
CAMERA_WARMUP_SEC = 8.0     # wait this long for the first frame per backend

# ── Face detection / recognition (InsightFace, via your vision/ modules) ────
FACE_MODEL         = None   # None = config.py value ("buffalo_l"); "buffalo_s" = faster
FACE_DET_SIZE      = None   # None = auto: frame size rounded up to x32 -> (640,384)
FACE_DETECT_CONF   = 0.35   # lower = catches more/side faces
FACE_MATCH_THRESHOLD = 0.40 # cosine similarity needed to accept a match. Far faces score lower:
                            # 0.35 lenient | 0.40 range-friendly | 0.45 normal | 0.55 strict.
                            # (None = use config.py.) GREET_CONFIRMATIONS guards against mistakes
FACE_MIN_SIZE_PX   = 60     # smallest face (px wide, measured in the CAM_W-wide frame) that is
                            # recognised. This is your RANGE limit: roughly 60px ~ 2.5 m / 8 ft,
                            # 100px ~ 1.5 m / 5 ft on a ~65 deg lens. The HUD shows each face's
                            # px width, so you can read the real numbers off your camera
DETECT_MAX_FPS     = 30     # cap on detection rate (0 = unlimited). Camera is 30 fps anyway
RECOGNITION_INTERVAL = 0.8  # sec between recognition attempts
LOST_FACE_GRACE    = 4      # missed detections before "face lost"
CENTER_SMOOTH_TAU  = 0.04   # smoothing of detected face centre (sec)

# ── Eye behaviour ───────────────────────────────────────────────────────────
EYE_TRAVEL_X       = 190     # max px the eyes move horizontally
EYE_TRAVEL_Y       = 15     # ... vertically (set 0 to track left/right only)
DEAD_ZONE          = 0.04   # fraction of half-frame where eyes stay still
INVERT_X           = True  # flip if the eyes follow the wrong way
INVERT_Y           = False
GAZE_SMOOTH_TIME   = 0.12   # sec for eyes to reach target. lower = snappier, higher = silkier
LERP_POS           = 0.20   # idle-wander glide (tracking uses the spring instead)
LERP_LID           = 0.12   # (unused now: expression changes morph with the springs in the EYES section)
EYE_SCALE          = 1.0    # size of the eyes (1.0 = the emotion-guide size on the 640 px canvas)
MORPH_SPEED        = 1.0    # how fast one expression morphs into the next (0.5 slower, 2 faster)

# ── Greeting / group behaviour (time-boxing) ────────────────────────────────
GREET_COOLDOWN_SEC = 180    # greet each person ONCE, then not again for this long (3 min)
GREET_HOLD_SEC     = 3.0    # eyes stay on a person while greeting them, then move on
GREET_CONFIRMATIONS = 2     # matching recognitions in a row before greeting (avoids wrong greets)
GREET_EMOTION      = "happy"  # eye emotion during a greeting (None = leave emotion alone)
GREET_PERSIST      = False  # True = remember cooldowns across program restarts
GREET_PERSIST_FILE = ".greet_log.json"
SIZE_SMOOTH_TAU     = 0.5   # sec: face size is averaged this long before judging who is closest
FOCUS_SWITCH_MARGIN = 1.25  # someone else must look this many times bigger (area) to take over focus
                            # (0 = always look at the biggest / closest face)
CONFIRM_RETRY_SEC  = 0.3    # retry delay while confirming a first match
REVERIFY_SEC       = 6.0    # re-check identified faces (catches people swapping places)
TRACK_EXPIRE_SEC   = 1.0    # forget a face that has been missing this long

# ── Window ──────────────────────────────────────────────────────────────────
SCREEN_W, SCREEN_H = 640, 240
INFO_H             = 90     # HUD height (extra line: group / cooldown status)
RENDER_FPS         = 60
EYE_COLOR          = (0, 229, 255)
NAME_HOLD          = 4.0
SHOW_DEBUG_AT_START = False  # cv2 window costs time; press D to toggle
START_FULLSCREEN   = False  # True = open fullscreen (same as --fullscreen). F toggles anytime
FULLSCREEN_HIDE_HUD = True  # fullscreen shows only the eyes; H toggles the info overlay
FULLSCREEN_SMOOTH  = True   # smooth scaling to the screen (False = a little faster, blockier)

_DET_W = DETECT_W or CAM_W                               # size detection runs at
_DET_H = int(round(CAM_H * _DET_W / CAM_W))               # (boxes are scaled back to CAM_W x CAM_H)

BLACK = (0, 0, 0)
CYAN = EYE_COLOR

EMOTION_TO_MOOD = {
    "happy": "HAPPY", "playful": "HAPPY", "warm": "HAPPY",
    "confident": "DEFAULT", "curious": "CURIOUS", "calm": "TIRED",
    "neutral": "DEFAULT", "angry": "ANGRY", "tired": "TIRED",
    # the rest of the eye set, reachable with eyes_set_emotion("sad") etc.
    "sad": "SAD", "surprised": "SURPRISED", "sleepy": "SLEEPY",
}
EMOTION_TO_ANIM = {"happy": "laugh", "playful": "laugh", "curious": "confused"}
KEY_EMOTIONS = {pygame.K_1: "neutral", pygame.K_2: "happy", pygame.K_3: "curious",
                pygame.K_4: "calm", pygame.K_5: "confident", pygame.K_6: "playful",
                pygame.K_7: "warm", pygame.K_8: "angry"}


# ════════════════════════════════════════════════════════════════════════════
#                       CAMERA  (threaded, newest frame only)
# ════════════════════════════════════════════════════════════════════════════
class CameraStream:
    """
    A background thread keeps pulling frames and stores ONLY the newest one.
    read(last_id) blocks until a frame newer than last_id exists, so the
    consumer never processes a stale or duplicate frame.
    Backends: gstreamer (Jetson CSI camera via nvargus), opencv (USB webcam fallback).
    """

    def __init__(self):
        self._frame = None
        self._id = 0
        self._cond = threading.Condition()
        self._running = False
        self._thread = None
        self._grab = None
        self._close = None
        self.backend = ""

    # ── backends ─────────────────────────────────────────────────────────
    def _sw_flip(self, f):
        if CAM_FLIP == 2: return cv2.flip(f, -1)
        if CAM_FLIP == 4: return cv2.flip(f, 1)
        if CAM_FLIP == 6: return cv2.flip(f, 0)
        return f

    def _open_gstreamer(self):
        if not _HAS_CV2:
            raise RuntimeError("OpenCV missing")
        pipe = (
            f"nvarguscamerasrc sensor-id=0 ! "
            f"video/x-raw(memory:NVMM), width=1280, height=720, format=NV12, framerate={CAM_FPS}/1 ! "
            f"nvvidconv flip-method={CAM_FLIP} ! "
            f"video/x-raw, width={CAM_W}, height={CAM_H}, format=BGRx ! "
            f"videoconvert ! video/x-raw, format=BGR ! "
            # max-buffers=1 drop=true: keep ONLY the newest frame (no growing delay)
            f"appsink drop=true max-buffers=1 sync=false")
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            raise RuntimeError("GStreamer/nvargus pipeline failed to open")
        self._grab = cap.read
        self._close = cap.release

    def _open_opencv(self):
        if not _HAS_CV2:
            raise RuntimeError("OpenCV missing")
        cap = cv2.VideoCapture(CAM_INDEX)
        if not cap.isOpened():
            raise RuntimeError(f"cv2.VideoCapture({CAM_INDEX}) failed")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # cheaper than raw YUYV
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                              # don't queue old frames
        def grab():
            ok, f = cap.read()
            return ok, (self._sw_flip(f) if ok and f is not None else f)
        self._grab = grab
        self._close = cap.release

    # ── lifecycle ────────────────────────────────────────────────────────
    def _order(self):
        if CAMERA_BACKEND != "auto":
            return [CAMERA_BACKEND]
        return ["gstreamer", "opencv"]              # Jetson CSI first, USB webcam as fallback

    def open(self) -> bool:
        for name in self._order():
            print(f"[camera] trying backend: {name}")
            try:
                getattr(self, f"_open_{name}")()
            except Exception as e:
                print(f"[camera]   {name} unavailable: {e}")
                self._stop()
                continue
            self.backend = name
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            t0 = time.time()
            while time.time() - t0 < CAMERA_WARMUP_SEC:
                if self._frame is not None:
                    h, w = self._frame.shape[:2]
                    print(f"[camera]   {name} OK — {w}x{h}, brightness={self._frame.mean():.0f}")
                    return True
                time.sleep(0.05)
            print(f"[camera]   {name} opened but gave no frames")
            self._stop()
        return False

    def _loop(self):
        while self._running:
            try:
                ok, f = self._grab()
            except Exception:
                ok, f = False, None
            if not ok or f is None:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame = f
                self._id += 1
                self._cond.notify_all()

    def read(self, last_id: int, timeout: float = 0.3):
        """Block until a frame newer than last_id arrives. -> (id, frame|None).
        The frame is shared: treat it as read-only (copy before drawing on it)."""
        with self._cond:
            if self._id <= last_id:
                self._cond.wait(timeout)
            if self._frame is None or self._id <= last_id:
                return last_id, None
            return self._id, self._frame

    def _stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._close:
            try: self._close()
            except Exception: pass
        self._grab = self._close = None
        self._frame = None

    def release(self):
        self._stop()


# ════════════════════════════════════════════════════════════════════════════
#                      DETECTION  (fast, detector-only)
# ════════════════════════════════════════════════════════════════════════════
class _Cfg:
    """Your config module + overrides from SETTINGS (None = keep config.py)."""
    def __init__(self, base, **over):
        self._base = base
        self._over = {k: v for k, v in over.items() if v is not None}

    def __getattr__(self, name):
        if name in self._over:
            return self._over[name]
        if self._base is None:
            raise AttributeError(name)
        return getattr(self._base, name)


class _Box:
    """Face box compatible with FaceRecogniser.identify(); the 512-d embedding is
    computed on first access (on the recognition thread), not every frame."""

    def __init__(self, x, y, w, h, conf, kps, frame, rec, raw):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.confidence = conf
        self.kps = kps
        self._frame, self._rec, self._raw = frame, rec, raw
        self._emb = None

    @property
    def bbox(self):
        return (self.x, self.y, self.w, self.h)

    @property
    def is_large_enough(self):
        return self.w >= FACE_MIN_SIZE_PX and self.h >= FACE_MIN_SIZE_PX

    @property
    def normed_embedding(self):
        if self._emb is None and self._rec is not None and self.kps is not None:
            try:
                from insightface.app.common import Face
                face = Face(bbox=self._raw[:4], kps=self.kps, det_score=float(self._raw[4]))
                self._rec.get(self._frame, face)
                self._emb = face.normed_embedding
            except Exception as e:
                print(f"[detect] embedding failed: {e}")
        return self._emb


class FastDetector:
    """Runs ONLY InsightFace's detection model per frame (no landmarks/age/embedding)."""

    def __init__(self, app, conf):
        self._det = app.det_model
        self._rec = app.models.get("recognition")
        self._conf = conf
        self.last_ms = 0.0

    def detect(self, frame, full=None, scale=1.0):
        """frame = the (shrunk) image detection runs on. full = the original full-resolution
        frame: boxes/landmarks are scaled by `scale` back to it, and the face embedding is
        later computed FROM IT, so a distant face keeps its extra pixels."""
        if frame is None:
            return []
        src = frame if full is None else full
        t0 = time.perf_counter()
        try:
            bboxes, kpss = self._det.detect(frame, max_num=0, metric="default")
        except Exception as e:
            print(f"[detect] inference error: {e}")
            return []
        out = []
        if bboxes is not None:
            for i in range(bboxes.shape[0]):
                score = float(bboxes[i, 4])
                if score < self._conf:
                    continue
                raw = bboxes[i].copy()
                raw[:4] *= scale
                x1, y1, x2, y2 = [int(v) for v in raw[:4]]
                x1, y1 = max(0, x1), max(0, y1)
                kps = (kpss[i] * scale) if kpss is not None else None
                out.append(_Box(x1, y1, max(1, x2 - x1), max(1, y2 - y1), score,
                                kps, src, self._rec, raw))
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_ms = ms if not self.last_ms else self.last_ms * 0.9 + ms * 0.1
        return out

    def release(self):
        pass


def build_vision():
    """Create the fast detector + your FaceRecogniser. Returns (detector, recogniser, on_gpu)."""
    from vision.face_detect import FaceDetector
    from vision.face_recognition import FaceRecogniser

    on_gpu = False
    try:
        import onnxruntime as ort
        on_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        pass
    if not on_gpu:
        print("[detect] WARNING: CUDAExecutionProvider NOT available — InsightFace is on the "
              "CPU and will be slow. Install the JetPack build of onnxruntime-gpu in this venv. "
              "(Using a smaller detector input meanwhile.)")
    ceil32 = lambda v: (int(v) + 31) // 32 * 32
    full = (ceil32(_DET_W), ceil32(_DET_H))                # matches the detection frame: no padding
    det_size = FACE_DET_SIZE or (full if on_gpu else (ceil32(_DET_W // 2), ceil32(_DET_H // 2)))

    cfg = _Cfg(_config, INSIGHTFACE_MODEL=FACE_MODEL, INSIGHTFACE_DET_SIZE=det_size,
               FACE_CONFIDENCE_THRESH=FACE_DETECT_CONF,
               FACE_SIM_THRESHOLD=FACE_MATCH_THRESHOLD, FACE_MIN_SIZE=FACE_MIN_SIZE_PX)
    inner = FaceDetector(cfg)                  # loads InsightFace once
    inner._conf_thresh = FACE_DETECT_CONF
    # Only detection and recognition are used here: drop the landmark and
    # age/gender models to free their memory.
    for name in list(inner._app.models):
        if name not in ("detection", "recognition"):
            del inner._app.models[name]
    try:
        inner._app.prepare(ctx_id=0, det_size=det_size)
        print(f"[detect] detector input {det_size}")
    except Exception:
        pass
    recogniser = FaceRecogniser(cfg, inner)    # needs the full app to encode your photos
    if not on_gpu:
        # On the CPU, 30 detections a second starves the speech and LLM models.
        globals()["DETECT_MAX_FPS"] = 10
    return FastDetector(inner._app, FACE_DETECT_CONF), recogniser, on_gpu


# ── demo stand-ins (no camera / no InsightFace) ─────────────────────────────
class _StubBox:
    def __init__(self, x, y, w, h, name=None):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.confidence = 0.99
        self.is_large_enough = True
        self.normed_embedding = None
        self.demo_name = name

class _StubDetector:
    """Three people come and go in a 30 s loop so you can watch the greeting rules:
         Parth  2-12 s, steps out 12-18 s, back 18-28 s   (cooldown is remembered)
         Asha   5-22 s        Ravi  9-15 s
       Try:  python trail2nov.py --demo --greet-cooldown 20"""
    last_ms = 0.0
    SCRIPT = [  # name, [(enter, leave), ...], x position (0..1), face size px
        ("Parth", [(2, 12), (18, 28)], 0.30, 130),
        ("Asha",  [(5, 22)],           0.62, 115),
        ("Ravi",  [(9, 15)],           0.82, 100),
    ]
    def __init__(self): self._start = time.time()
    def detect(self, frame, full=None, scale=1.0):
        t = time.time() - self._start
        c = t % 30.0
        k = CAM_W / 640.0                                  # demo layout was designed at 640 wide
        out = []
        for i, (name, spans, xf, size) in enumerate(self.SCRIPT):
            if any(a <= c < b for a, b in spans):
                size = int(size * k)
                sway = math.sin(t * 0.8 + i * 2.0) * 22 * k
                cx = xf * CAM_W + sway
                cy = CAM_H * 0.45 + math.sin(t * 0.6 + i) * 8 * k
                out.append(_StubBox(int(cx - size / 2), int(cy - size / 2), size, size, name))
        return out
    def release(self): pass

class _StubResult:
    def __init__(self, name):
        self.name, self.confidence, self.is_known = name, 0.91, name is not None

class _StubRecogniser:
    def identify(self, box): return _StubResult(getattr(box, "demo_name", None))
    def reload(self): pass


# ════════════════════════════════════════════════════════════════════════════
#                  GREETING BOOK  (who was greeted, and when)
# ════════════════════════════════════════════════════════════════════════════
class GreetingBook:
    """Remembers when each person was last greeted, so the time-box survives people
    leaving the frame and coming back. Keyed by lower-cased name. With a path it also
    survives program restarts. Uses wall-clock time (time.time())."""

    def __init__(self, cooldown, path=None):
        self.cooldown = float(cooldown)
        self._t = {}            # key -> epoch seconds of the last greeting
        self._names = {}        # key -> display name
        self._lock = threading.Lock()
        self._path = path
        self._load()

    @staticmethod
    def _key(name): return name.strip().lower()

    def remaining(self, name, now=None):
        """Seconds until this person may be greeted again (0 = greet now)."""
        now = time.time() if now is None else now
        with self._lock:
            t = self._t.get(self._key(name))
        return 0.0 if t is None else max(0.0, self.cooldown - (now - t))

    def is_due(self, name, now=None):
        return self.remaining(name, now) <= 0.0

    def mark(self, name, now=None):
        now = time.time() if now is None else now
        with self._lock:
            k = self._key(name)
            self._t[k], self._names[k] = now, name
            self._save_locked()

    def active(self, now=None):
        """[(display name, seconds left)] for everyone currently time-boxed."""
        now = time.time() if now is None else now
        with self._lock:
            out = [(self._names[k], self.cooldown - (now - t)) for k, t in self._t.items()
                   if now - t < self.cooldown]
        return sorted(out, key=lambda x: -x[1])

    # ── optional persistence ─────────────────────────────────────────────
    def _load(self):
        if not self._path or not os.path.isfile(self._path):
            return
        try:
            import json
            now = time.time()
            with open(self._path) as f:
                for k, v in json.load(f).items():
                    if 0 <= now - v["t"] < self.cooldown:       # still time-boxed
                        self._t[k], self._names[k] = v["t"], v.get("name", k)
            if self._t:
                print(f"[greet] restored cooldowns: "
                      f"{[(self._names[k], int(self.cooldown - (now - t))) for k, t in self._t.items()]}")
        except Exception as e:
            print(f"[greet] could not read {self._path}: {e}")

    def _save_locked(self):
        if not self._path:
            return
        try:
            import json
            tmp = self._path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({k: {"t": t, "name": self._names[k]} for k, t in self._t.items()}, f)
            os.replace(tmp, self._path)
        except Exception as e:
            print(f"[greet] could not save {self._path}: {e}")


class GreetEvent:
    """'Greet this person now.' Consumed by the render loop (visuals + on_greet hook)."""
    def __init__(self, name, track_id, t):
        self.name, self.track_id, self.t = name, track_id, t


# ════════════════════════════════════════════════════════════════════════════
#             PEOPLE MANAGER  (tracks, identities, who gets attention)
# ════════════════════════════════════════════════════════════════════════════
class _Track:
    """One face followed across frames."""
    def __init__(self, tid, box, now):
        self.id = tid
        self.cx, self.cy = box.x + box.w / 2.0, box.y + box.h / 2.0
        self.sx, self.sy = self.cx, self.cy          # smoothed centre
        self.w, self.h = box.w, box.h
        self.sa = float(box.w * box.h)
        self.first_seen = self.last_seen = self.last_t = now
        self.box = box
        self.name = None                             # confirmed identity
        self.pending, self.pending_n = None, 0       # a match awaiting confirmation
        self.fails = 0
        self.last_recog = 0.0


class PeopleManager:
    """
    Pure logic (no threads, no camera) so it is easy to test:
      update()             match detections to tracks, smooth their centres
      next_to_recognise()  which face should be identified next
      on_recognised()      apply a recognition result (with confirmation)
      choose_attention()   who the eyes look at, and who gets greeted now
    The caller (FaceTracker) serialises access with its own lock.
    """
    VISIBLE_SEC = 0.5

    def __init__(self, book):
        self.book = book
        self.tracks = {}
        self._next_id = 1
        self.attention_id = None
        self._att_since = 0.0
        self._lock_until = 0.0
        self._after_greet = False

    # ── tracking ─────────────────────────────────────────────────────────
    def update(self, boxes, now):
        pairs = []
        for t in self.tracks.values():
            for bi, b in enumerate(boxes):
                d = math.hypot(b.x + b.w / 2.0 - t.cx, b.y + b.h / 2.0 - t.cy)
                if d <= 0.9 * max(t.w, t.h, b.w, b.h):
                    pairs.append((d, t.id, bi))
        pairs.sort()
        used_t, used_b = set(), set()
        for d, tid, bi in pairs:                          # greedy nearest-first matching
            if tid in used_t or bi in used_b:
                continue
            used_t.add(tid); used_b.add(bi)
            self._apply(self.tracks[tid], boxes[bi], now)
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                self.tracks[self._next_id] = _Track(self._next_id, b, now)
                self._next_id += 1
        for tid in [i for i, t in self.tracks.items() if now - t.last_seen > TRACK_EXPIRE_SEC]:
            del self.tracks[tid]
            if self.attention_id == tid:
                self.attention_id = None

    @staticmethod
    def _apply(t, b, now):
        dt = max(1e-3, min(now - t.last_t, 0.5))
        a = 1.0 - math.exp(-dt / max(1e-4, CENTER_SMOOTH_TAU))
        t.cx, t.cy = b.x + b.w / 2.0, b.y + b.h / 2.0
        t.sx += (t.cx - t.sx) * a
        t.sy += (t.cy - t.sy) * a
        t.sa += (b.w * b.h - t.sa) * (1.0 - math.exp(-dt / max(1e-3, SIZE_SMOOTH_TAU)))
        t.w, t.h = b.w, b.h
        t.last_seen = t.last_t = now
        t.box = b

    def visible(self, now):
        return [t for t in self.tracks.values() if now - t.last_seen <= self.VISIBLE_SEC]

    # ── identification ───────────────────────────────────────────────────
    def next_to_recognise(self, now):
        """Unidentified faces first, then the longest-unchecked identified one."""
        best, best_key = None, None
        for t in self.visible(now):
            if not getattr(t.box, "is_large_enough", True):
                continue                                   # too small/far to recognise
            if t.name is None:
                gap = CONFIRM_RETRY_SEC if t.pending else RECOGNITION_INTERVAL
            else:
                gap = REVERIFY_SEC
            if now - t.last_recog < gap:
                continue
            key = (0 if t.name is None else 1, t.last_recog)
            if best is None or key < best_key:
                best, best_key = t, key
        return best

    def on_recognised(self, tid, name, now=None):
        """name = matched person, or None if unknown / below threshold."""
        t = self.tracks.get(tid)
        if t is None:
            return
        if name:
            if t.name == name:                             # re-verified
                t.pending, t.pending_n, t.fails = None, 0, 0
            else:
                if t.pending == name:
                    t.pending_n += 1
                else:
                    t.pending, t.pending_n = name, 1
                if t.pending_n >= max(1, GREET_CONFIRMATIONS):
                    t.name, t.pending, t.pending_n, t.fails = name, None, 0, 0
        else:
            t.pending, t.pending_n = None, 0
            if t.name is not None:
                t.fails += 1
                if t.fails >= 3:                           # was wrong, or people swapped
                    t.name, t.fails = None, 0

    # ── attention + greeting ─────────────────────────────────────────────
    def _set_attention(self, t, now):
        self.attention_id, self._att_since = t.id, now

    def choose_attention(self, now):
        """-> (track to look at | None, GreetEvent | None)"""
        vis = self.visible(now)
        if not vis:
            self.attention_id = None
            return None, None
        cur = self.tracks.get(self.attention_id)
        if cur is not None and cur not in vis:
            cur = None

        # 1. finish greeting the person we are already looking at
        if cur is not None and now < self._lock_until:
            return cur, None

        # 2. someone present who is identified and NOT time-boxed -> greet them now
        due = [t for t in vis if t.name and self.book.is_due(t.name, now)]
        if due:
            t = max(due, key=lambda x: x.w * x.h)          # closest first
            self.book.mark(t.name, now)
            self._set_attention(t, now)
            self._lock_until = now + GREET_HOLD_SEC
            self._after_greet = True
            return t, GreetEvent(t.name, t.id, now)

        # 3. everyone here has been greeted (or is unknown): just look at the people
        closest = max(vis, key=lambda x: x.sa)
        if cur is None or self._after_greet:
            target = closest                       # first pick / right after the greetings
        elif closest is not cur and closest.sa > cur.sa * FOCUS_SWITCH_MARGIN:
            target = closest                       # someone clearly closer walked up
        else:
            target = cur                           # hold: no ping-pong
        self._after_greet = False
        if target is not cur:
            self._set_attention(target, now)
        return target, None


# ════════════════════════════════════════════════════════════════════════════
#                         TRACKER THREAD
# ════════════════════════════════════════════════════════════════════════════
class FaceTracker(threading.Thread):
    """capture -> detect -> track people -> recognise (async) -> greet / attention."""

    def __init__(self, cam, detector, recogniser, book, show_debug=False):
        super().__init__(daemon=True)
        self.cam, self.detector, self.recogniser = cam, detector, recogniser
        self.book = book
        self.people = PeopleManager(book)
        self.show_debug = show_debug
        self._lock = threading.Lock()
        self._running = True
        self.start_gate = threading.Event()
        self.cam_w, self.cam_h = CAM_W, CAM_H

        self._dz_x = self._dz_y = False
        self._offset = (0.0, 0.0)
        self._present = False
        self._count = 0
        self._miss = LOST_FACE_GRACE          # start as "no face" (no phantom wake-up at startup)
        self._stall = 0
        self._events = []
        self._recog_busy = False
        self._debug_was_on = False

    def stop(self):
        self._running = False
        self.start_gate.set()

    @staticmethod
    def _dz(v, active):
        thresh = DEAD_ZONE * (0.5 if active else 1.0)       # hysteresis: no flicker at the edge
        if abs(v) < thresh:
            return 0.0, False
        s = 1.0 if v > 0 else -1.0
        return s * (abs(v) - thresh) / (1.0 - thresh), True

    def _recognise_async(self, tid, box):
        def work():
            name, ok = None, True
            try:
                r = self.recogniser.identify(box)
                name = r.name if getattr(r, "is_known", False) else None
            except Exception:
                ok = False
            with self._lock:
                if ok:
                    self.people.on_recognised(tid, name, time.time())
                self._recog_busy = False
        threading.Thread(target=work, daemon=True).start()

    def run(self):
        last_id = 0
        min_dt = 1.0 / DETECT_MAX_FPS if DETECT_MAX_FPS > 0 else 0.0
        while self._running:
            if not self.start_gate.wait(timeout=0.05):
                continue
            t_loop = time.time()
            frame = None
            if self.cam is not None:
                last_id, frame = self.cam.read(last_id, 0.3)
                if frame is None:
                    # no NEW frame yet. Only treat a long stall as "no face".
                    self._stall += 1
                    if self._stall < 6:
                        continue
                else:
                    self._stall = 0
                    self.cam_h, self.cam_w = frame.shape[:2]

            if frame is not None and _HAS_CV2 and frame.shape[1] != _DET_W:
                # detect on a small copy (fast); boxes come back in full-resolution
                # coordinates and recognition reads the face from the FULL frame
                small = cv2.resize(frame, (_DET_W, _DET_H), interpolation=cv2.INTER_AREA)
                faces = self.detector.detect(small, full=frame,
                                             scale=frame.shape[1] / float(_DET_W))
            else:
                faces = self.detector.detect(frame)
            has = len(faces) > 0
            self._miss = 0 if has else self._miss + 1
            present = has or self._miss < LOST_FACE_GRACE   # debounce one dropped detection
            now = time.time()

            job, offset, labels = None, None, None
            with self._lock:
                self.people.update(faces, now)
                target, ev = self.people.choose_attention(now)
                if ev is not None:
                    self._events.append(ev)

                if has and target is not None:               # eyes follow the ATTENTION person
                    nx = (target.sx - self.cam_w / 2.0) / (self.cam_w / 2.0)
                    ny = (target.sy - self.cam_h / 2.0) / (self.cam_h / 2.0)
                    if INVERT_X: nx = -nx
                    if INVERT_Y: ny = -ny
                    nx, self._dz_x = self._dz(nx, self._dz_x)
                    ny, self._dz_y = self._dz(ny, self._dz_y)
                    offset = (max(-1.0, min(1.0, nx)) * EYE_TRAVEL_X,
                              max(-1.0, min(1.0, ny)) * EYE_TRAVEL_Y)

                if has and not self._recog_busy:             # identify the next face (one at a time)
                    tr = self.people.next_to_recognise(now)
                    if tr is not None:
                        tr.last_recog = now
                        self._recog_busy = True
                        job = (tr.id, tr.box)

                if not present:
                    self._dz_x = self._dz_y = False
                if offset is not None:
                    self._offset = offset
                elif not present:
                    self._offset = (0.0, 0.0)
                self._present, self._count = present, len(faces)
                if self.show_debug:
                    labels = {id(t.box): f"{t.name or '?'}{'*' if t.id == self.people.attention_id else ''} {t.w}px"
                              for t in self.people.visible(now)}

            if job is not None:
                self._recognise_async(*job)
            self._debug(frame, faces, labels)

            if self.cam is None:
                time.sleep(1 / 30)
            elif min_dt:
                time.sleep(max(0.0, min_dt - (time.time() - t_loop)))

    def _debug(self, frame, faces, labels):
        if not _HAS_CV2:
            return
        try:
            if self.show_debug and frame is not None:
                d = frame.copy()                         # never draw on the shared frame
                for f in faces:
                    cv2.rectangle(d, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 80), 2)
                    cv2.putText(d, (labels or {}).get(id(f), f"{f.confidence:.2f}"),
                                (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 80), 1)
                cv2.imshow("Camera debug (D to hide)", d)
                cv2.waitKey(1)
                self._debug_was_on = True
            elif not self.show_debug and self._debug_was_on:
                cv2.destroyAllWindows()
                self._debug_was_on = False
        except Exception as e:                           # headless / no display
            print(f"[debug] window disabled: {e}")
            self.show_debug = False

    def pop_events(self):
        """Greetings that fired since the last call (consumed by the render loop)."""
        with self._lock:
            ev, self._events = self._events, []
        return ev

    def get_state(self):
        now = time.time()
        with self._lock:
            people = [dict(id=t.id, name=t.name, px=t.w,
                           remaining=self.book.remaining(t.name, now) if t.name else 0.0,
                           attention=(t.id == self.people.attention_id))
                      for t in sorted(self.people.visible(now), key=lambda t: t.sx)]
            return dict(present=self._present, count=self._count, offset=self._offset,
                        people=people, cooldowns=self.book.active(now))


# ════════════════════════════════════════════════════════════════════════════
#                              EYES  (time-based)
# ════════════════════════════════════════════════════════════════════════════
# Expressions of the eye set (Neon Robo Eyes Emotion Guide). DEFAULT and TIRED are the
# old mood names: they stay as aliases so the rest of the program is unchanged.
NEUTRAL = "NEUTRAL"; HAPPY = "HAPPY"; SAD = "SAD"; ANGRY = "ANGRY"
SURPRISED = "SURPRISED"; SLEEPY = "SLEEPY"; CURIOUS = "CURIOUS"
DEFAULT = NEUTRAL; TIRED = SLEEPY
N = "N"; NE = "NE"; E = "E"; SE = "SE"; S = "S"; SW = "SW"; W = "W"; NW = "NW"
ON = True; OFF = False
_MOOD_ALIAS = {"DEFAULT": NEUTRAL, "TIRED": SLEEPY}

# ── Eye shapes ───────────────────────────────────────────────────────────────
# Every eye is ONE rounded polygon with five corner points (top-outer, top-inner,
# bottom-inner, bottom-centre, bottom-outer). An expression is just a set of numbers:
#   w / h       eye width / height          (guide pixels, see EYE_SCALE)
#   gap         empty space between the eyes
#   slant       tilts the top edge, as a fraction of the eye height
#               +  inner side high (SAD  /  \ )      -  outer side high (ANGRY  \  / )
#   r_to r_ti   roundness of the top-outer / top-inner corner       (0 sharp .. 1 round)
#   r_bo r_bi   roundness of the bottom-outer / bottom-inner corner
#   bite        round scoop cut into the bottom edge, as a fraction of the eye width
#   yoff        vertical offset of both eyes (fraction of the canvas height)
#   r_w r_h     width / height multiplier of the RIGHT eye only
#   r_round     extra corner roundness for the RIGHT eye only (CURIOUS: right eye = circle)
def _P(w, h, gap, slant=0.0, r_to=0.42, r_ti=0.42, r_bo=0.42, r_bi=0.42,
       bite=0.0, yoff=0.0, l_w=1.0, l_h=1.0, r_w=1.0, r_h=1.0, l_round=0.0, r_round=0.0):
    return dict(w=w, h=h, gap=gap, slant=slant, r_to=r_to, r_ti=r_ti, r_bo=r_bo,
                r_bi=r_bi, bite=bite, yoff=yoff, l_w=l_w, l_h=l_h, r_w=r_w, r_h=r_h, l_round=l_round, r_round=r_round)


EYE_POSES = {
    NEUTRAL:   _P(180, 170, 40),                                   # two soft rounded squares
    HAPPY:     _P(151, 170, 84, r_to=1.0, r_ti=1.0, r_bo=0.0, r_bi=0.0, bite=0.25),
    SAD:       _P(147, 198, 87, slant=0.44, r_to=0.20, r_ti=0.25, r_bo=1.0, r_bi=1.0, yoff=0.01),
    ANGRY:     _P(148, 198, 86, slant=-0.44, r_to=0.25, r_ti=0.20, r_bo=1.0, r_bi=1.0),
    SURPRISED: _P(144, 213, 88, r_to=1.0, r_ti=1.0, r_bo=1.0, r_bi=1.0),          # tall capsules
    SLEEPY:    _P(196, 125, 37, r_to=1.0, r_ti=1.0, r_bo=1.0, r_bi=1.0, yoff=0.03),  # flat capsules
    CURIOUS:   _P(170, 164, 53, r_w=1.008, r_h=1.053, r_round=0.57),  # square + circle
}

# Spring per parameter: (omega = speed in rad/s, zeta = damping; <1 = tiny overshoot).
# Different speeds per parameter make an expression change feel staggered and organic.
EYE_SPRING = {
    "l_w": (7.0, 0.78), "l_h": (7.0, 0.78),
    "l_round": (6.5, 0.90),
    "w": (7.5, 0.78), "h": (7.5, 0.78), "gap": (7.0, 0.85),
    "slant": (6.0, 0.70),                                   # slant lags a little
    "r_to": (6.5, 0.90), "r_ti": (6.5, 0.90), "r_bo": (6.5, 0.90), "r_bi": (6.5, 0.90),
    "bite": (5.5, 0.95),                                    # scoop forms gradually
    "yoff": (6.5, 0.85), "r_w": (7.0, 0.78), "r_h": (7.0, 0.78), "r_round": (6.5, 0.90),
}
EYE_GLOW_LAYERS = ((28, 10), (19, 18), (11, 30), (5, 42))     # (padding px, alpha)
EYE_GLOW_PAD = EYE_GLOW_LAYERS[0][0]
EYE_GLOW = (0, 235, 255)          # soft halo colour
EYE_FILL = (0, 250, 254)          # solid neon-cyan eye body (as in the emotion guide)
EYE_EDGE_MARGIN = 2               # eyes never slide further than this from the canvas edge
EYE_BITE_FULL = 0.08              # bite size at which the scoop already spans the bottom edge


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _rounded_polygon(verts, requests, samples=14):
    """Round the corners of a polygon with exact circular arcs.

    requests: per corner either a radius in px, or ("t", fraction) = tangent length as a
    fraction of the shorter neighbouring edge (used for the bottom scoop). Always returns
    len(verts) * samples points, even for sharp corners, so shapes morph point by point."""
    n = len(verts)
    info = []
    for i in range(n):
        p, a, b = verts[i], verts[i - 1], verts[(i + 1) % n]
        d1 = (a[0] - p[0], a[1] - p[1])
        d2 = (b[0] - p[0], b[1] - p[1])
        l1, l2 = math.hypot(*d1), math.hypot(*d2)
        if l1 < 1e-6 or l2 < 1e-6:
            info.append(None)
            continue
        u1 = (d1[0] / l1, d1[1] / l1)
        u2 = (d2[0] / l2, d2[1] / l2)
        half = math.acos(_clamp(u1[0] * u2[0] + u1[1] * u2[1], -1.0, 1.0)) / 2.0
        req = requests[i]
        t = req[1] * min(l1, l2) if isinstance(req, tuple) else req / max(math.tan(half), 1e-9)
        info.append([p, u1, u2, t, math.sin(half)])

    fit = []                                   # neighbouring arcs must fit on their shared edge
    for i in range(n):
        j = (i + 1) % n
        if info[i] is None or info[j] is None:
            fit.append(1.0)
            continue
        length = math.hypot(verts[j][0] - verts[i][0], verts[j][1] - verts[i][1])
        need = info[i][3] + info[j][3]
        fit.append(1.0 if need <= length or need <= 1e-9 else length / need)

    pts = []
    for i in range(n):
        if info[i] is None:
            pts.extend([verts[i]] * samples)
            continue
        p, u1, u2, t, weight = info[i]
        t *= min(fit[i - 1], fit[i])
        t1 = (p[0] + u1[0] * t, p[1] + u1[1] * t)
        t2 = (p[0] + u2[0] * t, p[1] + u2[1] * t)
        for k in range(samples):
            s_ = k / (samples - 1)
            b0, b1, b2 = (1 - s_) ** 2, 2 * s_ * (1 - s_) * weight, s_ * s_
            tot = b0 + b1 + b2
            pts.append(((b0 * t1[0] + b1 * p[0] + b2 * t2[0]) / tot,
                        (b0 * t1[1] + b1 * p[1] + b2 * t2[1]) / tot))
    return pts


def _eye_outline(w, h, slant, r_to, r_ti, r_bo, r_bi, bite, mirror=False):
    """Outline of one eye centred on (0, 0). Left-eye orientation, or mirrored for the right."""
    hw, hh = w / 2.0, h / 2.0
    drop_out = max(0.0, slant) * h               # how far the outer top corner is lowered
    drop_in = max(0.0, -slant) * h               # how far the inner top corner is lowered
    sag = _clamp(bite * w, 0.0, min(0.45 * h, 0.8 * hw))     # depth of the bottom scoop
    rise = 0.0
    if sag > 1e-4:                               # where the scoop's tangent lines meet
        rise = min(2.0 * sag * hw * hw / (hw * hw - sag * sag), 0.95 * h)
    fade = _clamp(sag / (EYE_BITE_FULL * w), 0.0, 1.0) if w > 1e-6 else 0.0
    verts = [(-hw, -hh + drop_out), (hw, -hh + drop_in), (hw, hh),
             (0.0, hh - rise), (-hw, hh)]
    m = max(0.0, min(w, h)) / 2.0
    pts = _rounded_polygon(verts, [_clamp(r_to, 0, 1) * m, _clamp(r_ti, 0, 1) * m,
                                   _clamp(r_bi, 0, 1) * m, ("t", fade),
                                   _clamp(r_bo, 0, 1) * m])
    return [(-x if mirror else x, y) for x, y in pts]


def _build_eye_sprite(w, h, shape, mirror):
    """Pre-render one eye with its glow. -> (surface, centre_x, centre_y inside the surface).
    Only rebuilt when the SHAPE changes; moving the eyes around just blits the sprite."""
    outer = _eye_outline(w + 2 * EYE_GLOW_PAD, h + 2 * EYE_GLOW_PAD, *shape, mirror=mirror)
    x0 = math.floor(min(p[0] for p in outer)) - 2
    y0 = math.floor(min(p[1] for p in outer)) - 2
    sw = math.ceil(max(p[0] for p in outer)) - x0 + 3
    sh = math.ceil(max(p[1] for p in outer)) - y0 + 3
    local = lambda pts: [(int(round(x - x0)), int(round(y - y0))) for x, y in pts]
    spr = pygame.Surface((sw, sh), pygame.SRCALPHA)
    for pad, alpha in EYE_GLOW_LAYERS:                      # soft halo, outermost first
        layer = pygame.Surface((sw, sh), pygame.SRCALPHA)
        pygame.draw.polygon(layer, (*EYE_GLOW, alpha),
                            local(_eye_outline(w + 2 * pad, h + 2 * pad, *shape, mirror=mirror)))
        spr.blit(layer, (0, 0))
    pygame.draw.polygon(spr, EYE_FILL, local(_eye_outline(w, h, *shape, mirror=mirror)))
    return spr, -x0, -y0


class RoboEyes:
    """Neon robot eyes. Same public interface as before (set_mood, set_offset, blink, ...),
    so the tracking / greeting code is untouched. Each expression is a set of numbers
    (EYE_POSES) and every number glides to its new value on its own spring, so one
    expression MORPHS into the next instead of switching. All motion is time-based (dt)."""

    REF_FPS = 60.0

    def __init__(self, surface: pygame.Surface):
        self._surf = surface
        self._w, self._h = surface.get_size()
        self._clock = pygame.time.Clock()

        # Reference layout used ONLY for the idle-wander range (unchanged from before).
        self.eye_l_width = self.eye_r_width = 110
        self.eye_l_height = self.eye_r_height = 140
        self.space_between = 40

        self._off_x = self._off_y = 0.0        # drawn offset
        self._toff_x = self._toff_y = 0.0      # target offset
        self._mood = NEUTRAL
        self._pose = dict(EYE_POSES[NEUTRAL])  # the shape being drawn right now
        self._pvel = {k: 0.0 for k in self._pose}
        self._ptarget = EYE_POSES[NEUTRAL]     # the shape it is morphing towards

        self._blink_state = "open"; self._blink_lid = 0.0
        self._blink_left = self._blink_right = True
        self._lid_l = self._lid_r = 0.0        # how closed each eye is (0 open .. 1 shut)
        self._laugh_active = False; self._laugh_y = 0.0; self._laugh_dir = 1; self._laugh_count = 0
        self._conf_active = False; self._conf_x = 0.0; self._conf_dir = 1; self._conf_count = 0

        self._autoblink = False
        self._autoblink_timer = time.time()
        self._autoblink_next = 3.0; self._autoblink_interval = 3.0; self._autoblink_variation = 2.0
        self._idle = False; self._idle_suppressed = False
        self._idle_timer = time.time()
        self._idle_next = 3.5; self._idle_interval = 3.5; self._idle_variation = 2.0

        self.LERP_LID = LERP_LID               # (unused now: shapes morph with EYE_SPRING)
        self.LERP_POS = LERP_POS
        self._cache = {}                       # pre-rendered eye sprites
        self._build_positions()

    def begin(self, w, h, fps=60):
        self._w, self._h = w, h
        self._build_positions()

    def set_surface(self, surface):
        """Draw onto a different surface (entering / leaving fullscreen)."""
        self._surf = surface
        self.begin(surface.get_width(), surface.get_height())

    def _build_positions(self):
        max_x = self._w // 2 - self.eye_l_width - self.space_between // 2 - 20
        max_y = self._h // 2 - self.eye_l_height // 2 - 16
        hx = max_x // 2
        self._positions = {DEFAULT: (0, 0), N: (0, -max_y), S: (0, max_y),
                           W: (-hx, 0), E: (hx, 0), NW: (-hx, -max_y), NE: (hx, -max_y),
                           SW: (-hx, max_y), SE: (hx, max_y)}

    # ── public API ───────────────────────────────────────────────────────
    def set_mood(self, mood):
        """Morph towards an expression: NEUTRAL HAPPY SAD ANGRY SURPRISED SLEEPY CURIOUS
        (the old names DEFAULT / TIRED still work)."""
        mood = _MOOD_ALIAS.get(mood, mood)
        if mood not in EYE_POSES:
            mood = NEUTRAL
        self._mood = mood
        self._ptarget = EYE_POSES[mood]

    def set_position(self, direction):
        pos = self._positions.get(direction, (0, 0))
        self._toff_x, self._toff_y = float(pos[0]), float(pos[1])

    def set_offset(self, ox, oy, immediate=False):
        """Set the eye target. immediate=True also jumps the drawn position (use when the
        value is already smoothed, e.g. by the gaze spring) so no second lag is added."""
        self._toff_x, self._toff_y = ox, oy
        if immediate:
            self._off_x, self._off_y = ox, oy

    def suppress_idle(self, active): self._idle_suppressed = active

    def blink(self, left=True, right=True):
        if self._blink_state != "open": return
        self._blink_state = "closing"; self._blink_lid = 0.0
        self._blink_left, self._blink_right = left, right

    def anim_laugh(self):
        if self._laugh_active or self._conf_active: return
        self._laugh_active = True; self._laugh_y = 0.0; self._laugh_dir = 1; self._laugh_count = 0

    def anim_confused(self):
        if self._conf_active or self._laugh_active: return
        self._conf_active = True; self._conf_x = 0.0; self._conf_dir = 1; self._conf_count = 0

    def set_autoblinker(self, active, interval=3.0, variation=2.0):
        self._autoblink = active
        self._autoblink_interval, self._autoblink_variation = interval, variation
        self._autoblink_timer = time.time()
        self._autoblink_next = interval + random.random() * variation

    def set_idle_mode(self, active, interval=3.5, variation=2.0):
        self._idle = active
        self._idle_interval, self._idle_variation = interval, variation
        self._idle_timer = time.time()
        self._idle_next = interval + random.random() * variation
        if not active:
            self._toff_x = self._toff_y = 0.0

    def update(self, dt=None):
        """Advance + draw one frame. dt in seconds (pass the render loop's dt)."""
        if dt is None:
            dt = self._clock.tick() / 1000.0        # no arg => measures only, never sleeps
        self._tick(max(0.001, min(dt, 0.25)))

    # ── internals ────────────────────────────────────────────────────────
    @staticmethod
    def _lerp(a, b, t): return a + (b - a) * t

    def _tick(self, dt):
        k = dt * self.REF_FPS                      # "how many 60fps frames just passed"
        now = time.time()

        if self._autoblink and self._blink_state == "open":
            if now - self._autoblink_timer >= self._autoblink_next:
                self.blink()
                self._autoblink_timer = now
                self._autoblink_next = self._autoblink_interval + random.random() * self._autoblink_variation

        if self._idle and not self._idle_suppressed and not self._laugh_active and not self._conf_active:
            if now - self._idle_timer >= self._idle_next:
                self.set_position(random.choice([DEFAULT, N, NE, E, SE, S, SW, W, NW]))
                self._idle_timer = now
                self._idle_next = self._idle_interval + random.random() * self._idle_variation

        self._update_blink(k)

        jx = jy = 0.0
        if self._laugh_active:
            self._laugh_y += self._laugh_dir * 5 * k
            if abs(self._laugh_y) >= 14:
                self._laugh_dir *= -1; self._laugh_count += 1
            if self._laugh_count >= 8:
                self._laugh_active = False; self._laugh_y = 0.0
            jy = self._laugh_y
        if self._conf_active:
            self._conf_x += self._conf_dir * 6 * k
            if abs(self._conf_x) >= 18:
                self._conf_dir *= -1; self._conf_count += 1
            if self._conf_count >= 8:
                self._conf_active = False; self._conf_x = 0.0
            jx = self._conf_x

        pos_f = 1.0 - (1.0 - self.LERP_POS) ** k
        self._off_x = self._lerp(self._off_x, self._toff_x, pos_f)
        self._off_y = self._lerp(self._off_y, self._toff_y, pos_f)
        self._step_pose(dt)
        self._draw(jx, jy)

    def _update_blink(self, k):
        if self._blink_state == "closing":
            self._blink_lid = min(self._blink_lid + 0.15 * k, 1.0)
            if self._blink_lid >= 1.0: self._blink_state = "opening"
        elif self._blink_state == "opening":
            self._blink_lid = max(self._blink_lid - 0.12 * k, 0.0)
            if self._blink_lid <= 0.0: self._blink_state = "open"
        live = self._blink_state != "open"
        self._lid_l = self._blink_lid if live and self._blink_left else 0.0
        self._lid_r = self._blink_lid if live and self._blink_right else 0.0

    def _step_pose(self, dt):
        """Move every shape number one step towards the current expression (damped springs,
        small fixed sub-steps so it is stable and identical at any frame rate)."""
        dt = min(dt, 0.05)
        steps = max(1, int(math.ceil(dt * 240.0)))
        h = dt / steps
        speed = max(0.01, MORPH_SPEED)
        for name, (omega, zeta) in EYE_SPRING.items():
            x, v, target = self._pose[name], self._pvel[name], self._ptarget[name]
            scale = max(1.0, abs(target))
            if abs(x - target) <= 0.002 * scale and abs(v) <= 0.01 * scale:
                self._pose[name], self._pvel[name] = target, 0.0      # settled: stop exactly
                continue
            w = omega * speed
            for _ in range(steps):
                v += (w * w * (target - x) - 2.0 * zeta * w * v) * h
                x += v * h
            self._pose[name], self._pvel[name] = x, v

    def _sprite(self, w, h, shape, mirror):
        key = (round(w * 4), round(h * 4), tuple(round(v * 500) for v in shape), mirror)
        spr = self._cache.get(key)
        if spr is None:
            if len(self._cache) > 64:
                self._cache.clear()
            spr = self._cache[key] = _build_eye_sprite(w, h, shape, mirror)
        return spr

    def _draw(self, jx, jy):
        s = self._surf
        s.fill(BLACK)
        p = self._pose
        unit = EYE_SCALE * self._w / 640.0         # guide pixels -> canvas pixels
        wl = max(4.0, p["w"] * p["l_w"] * unit)
        wr = max(4.0, p["w"] * p["r_w"] * unit)
        base_h = max(4.0, p["h"] * unit)
        # a blink squeezes the eye itself (no eyelid is drawn)
        hl = max(4.0, p["h"] * p["l_h"] * max(0.035, 1.0 - self._lid_l * 0.965))
        hr = max(4.0, p["h"] * p["r_h"] * max(0.035, 1.0 - self._lid_r * 0.965))
        gap = max(0.0, p["gap"] * unit)

        cx, cy = self._w / 2.0, self._h / 2.0 + p["yoff"] * self._h
        ox, oy = int(self._off_x) + int(jx), int(self._off_y) + int(jy)
        # keep the whole eye pair on the canvas, whatever the expression's width/height
        lo = EYE_EDGE_MARGIN - (cx - gap / 2 - wl)
        hi = (self._w - EYE_EDGE_MARGIN) - (cx + gap / 2 + wr)
        ox = _clamp(ox, lo, hi) if lo <= hi else (lo + hi) / 2.0
        half_h = max(hl, hr) / 2.0
        lo = EYE_EDGE_MARGIN - (cy - half_h)
        hi = (self._h - EYE_EDGE_MARGIN) - (cy + half_h)
        oy = _clamp(oy, lo, hi) if lo <= hi else (lo + hi) / 2.0

        el = p["l_round"]
        left = (
            p["slant"],
            p["r_to"] + el,
            p["r_ti"] + el,
            p["r_bo"] + el,
            p["r_bi"] + el,
            p["bite"],
        )
        er = p["r_round"]
        right = (
            p["slant"],
            p["r_to"] + er,
            p["r_ti"] + er,
            p["r_bo"] + er,
            p["r_bi"] + er,
            p["bite"],
        )

        y = cy + oy
        spr, sx, sy = self._sprite(wl, hl, left, False)
        s.blit(spr, (int(round(cx - gap / 2 - wl / 2 + ox)) - sx, int(round(y)) - sy))
        spr, sx, sy = self._sprite(wr, hr, right, True)
        s.blit(spr, (int(round(cx + gap / 2 + wr / 2 + ox)) - sx, int(round(y)) - sy))


class GazeSmoother:
    """Critically-damped spring (SmoothDamp): position AND velocity persist between frames,
    so late / noisy / missing detections never make the eyes stop, stick or jump."""

    def __init__(self, smooth_time):
        self.smooth_time = smooth_time
        self.x = self.y = self.vx = self.vy = 0.0

    def snap(self, x, y):
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0

    def _axis(self, cur, target, vel, dt):
        omega = 2.0 / max(1e-3, self.smooth_time)
        k = omega * dt
        decay = 1.0 / (1.0 + k + 0.48 * k * k + 0.235 * k * k * k)
        change = cur - target
        tmp = (vel + omega * change) * dt
        vel = (vel - omega * tmp) * decay
        out = target + (change + tmp) * decay
        if (target - cur > 0) == (out > target):          # never overshoot
            out, vel = target, 0.0
        return out, vel

    def update(self, tx, ty, dt):
        dt = max(1e-3, min(dt, 0.05))
        self.x, self.vx = self._axis(self.x, tx, self.vx, dt)
        self.y, self.vy = self._axis(self.y, ty, self.vy, dt)
        return self.x, self.y


# ── BehaviourManager hook ────────────────────────────────────────────────────
#   from roboeyes_face_fixed import eyes_set_emotion
#   eyes_set_emotion(result.emotion)
_global_emotion_ref = {"value": "neutral"}

def eyes_set_emotion(emotion: str):
    """Thread-safe hook; the render loop reads it every frame (as do the 1-8 keys)."""
    _global_emotion_ref["value"] = emotion.lower().strip()


# ── Greeting hook ────────────────────────────────────────────────────────────
def on_greet(name: str):
    """Called once each time a person is greeted (after the time-box check).
    Put speech here, e.g. your controller_tts_wiring: speak(f"Hello {name}")."""
    print(f"[greet] Hello, {name}!")


def _fmt(sec):
    m, s_ = divmod(int(math.ceil(max(0.0, sec))), 60)
    return f"{m}:{s_:02d}"


# ════════════════════════════════════════════════════════════════════════════
#                                  MAIN
# ════════════════════════════════════════════════════════════════════════════
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="fake sweeping face, no camera/InsightFace")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--debug", action="store_true", help="open the camera debug window")
    ap.add_argument("--greet-cooldown", type=float, default=None,
                    help="override GREET_COOLDOWN_SEC in seconds (e.g. 20 to test)")
    ap.add_argument("--run-seconds", type=float, default=0, help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args(argv)
    if args.greet_cooldown is not None:
        globals()["GREET_COOLDOWN_SEC"] = args.greet_cooldown
    os.chdir(ROOT)                                       # relative faces/ paths just work

    pygame.init()
    pygame.display.set_caption("RoboEyes — Face Tracking")
    fullscreen = args.fullscreen or START_FULLSCREEN
    display = screen = eye_surf = fs_buf = None
    canvas_w = canvas_h = eyes_h = 0
    eyes = RoboEyes(pygame.Surface((SCREEN_W, SCREEN_H)))

    def apply_layout():
        """(Re)build the window + drawing surfaces for windowed or fullscreen mode.
        Fullscreen: the canvas gets the SAME SHAPE as the screen and the eyes fill it
        (no black bars); it is scaled up to the screen once per frame."""
        nonlocal display, screen, eye_surf, fs_buf, canvas_w, canvas_h, eyes_h
        if fullscreen:
            display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            dw, dh = display.get_size()
            canvas_w = SCREEN_W
            canvas_h = max(SCREEN_H, int(round(SCREEN_W * dh / dw)))
            eyes_h = canvas_h
            fs_buf = pygame.Surface((dw, dh))
            pygame.mouse.set_visible(False)
        else:
            canvas_w, canvas_h, eyes_h = SCREEN_W, SCREEN_H + INFO_H, SCREEN_H
            display = pygame.display.set_mode((canvas_w, canvas_h))
            fs_buf = None
            pygame.mouse.set_visible(True)
        screen = pygame.Surface((canvas_w, canvas_h))
        eye_surf = pygame.Surface((SCREEN_W, eyes_h))
        eyes.set_surface(eye_surf)

    apply_layout()
    gaze = GazeSmoother(GAZE_SMOOTH_TIME)

    # ── camera + vision (fall back to demo on any failure) ───────────
    cam, detector, recogniser, on_gpu = None, None, None, False
    demo = args.demo or not _HAS_CV2
    if not demo:
        cam = CameraStream()
        if not cam.open():
            print("[main] No camera — running DEMO mode (fake sweeping face)")
            cam, demo = None, True
    if not demo:
        try:
            detector, recogniser, on_gpu = build_vision()
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[main] InsightFace load failed ({e}) — running DEMO mode")
            if cam: cam.release()
            cam, demo = None, True
    if demo:
        detector, recogniser = _StubDetector(), _StubRecogniser()

    book = GreetingBook(GREET_COOLDOWN_SEC,
                        os.path.join(ROOT, GREET_PERSIST_FILE) if GREET_PERSIST else None)
    tracker = FaceTracker(cam, detector, recogniser, book,
                          show_debug=SHOW_DEBUG_AT_START or args.debug)
    tracker.start()

    eyes.set_mood(CURIOUS)
    eyes.set_autoblinker(ON, 5, 2)
    eyes.set_idle_mode(ON, 4, 2)
    eyes_set_emotion("neutral")
    
    startup_started = time.monotonic()
    startup_complete = False

    font = pygame.font.SysFont("monospace", 13)
    font_b = pygame.font.SysFont("monospace", 13, bold=True)
    font_h = pygame.font.SysFont("monospace", 24, bold=True)      # greeting caption in fullscreen
    clock = pygame.time.Clock()
    mode = "DEMO" if demo else f"{cam.backend}/{'GPU' if on_gpu else 'CPU'}"
    had_face, last_applied = False, ""
    hello_name, hello_until, greet_emotion_until = "", 0.0, 0.0
    hud_on = not (fullscreen and FULLSCREEN_HIDE_HUD)
    t_start = last_t = time.time()

    print(f"\nRunning [{mode}] — 1-8 emotion | D debug window | F fullscreen | H info | ESC quit\n")

    running = True
    try:
        while running:
            now = time.time()
            dt = now - last_t
            last_t = now

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE: running = False
                    elif ev.key in KEY_EMOTIONS: eyes_set_emotion(KEY_EMOTIONS[ev.key])
                    elif ev.key == pygame.K_d: tracker.show_debug = not tracker.show_debug
                    elif ev.key == pygame.K_h: hud_on = not hud_on
                    elif ev.key == pygame.K_f:
                        fullscreen = not fullscreen
                        apply_layout()
                        hud_on = not (fullscreen and FULLSCREEN_HIDE_HUD)
            if args.run_seconds and now - t_start > args.run_seconds:
                running = False

            st = tracker.get_state()
            present = st["present"]

            if present and not had_face:                       # wake up
                eyes.suppress_idle(True)
                eyes.set_idle_mode(OFF)
                eyes.set_autoblinker(ON, 3, 1)
                eyes.blink()
                gaze.snap(eyes._off_x, eyes._off_y)            # start where the eyes really are
                eyes_set_emotion("neutral")
                last_applied = ""
                print("[face] Face detected — tracking")
            elif not present and had_face:                     # sleep
                eyes.suppress_idle(False)
                eyes.set_offset(0.0, 0.0)                      # glides back to centre
                eyes.set_mood(TIRED)
                eyes.set_idle_mode(ON, 4, 2)
                eyes.set_autoblinker(ON, 5, 2)
                eyes_set_emotion("calm")
                greet_emotion_until = 0.0
                print("[face] Face lost — standby")
            had_face = present

            # ── greetings fired by the tracker (already time-boxed) ──
            for ev in tracker.pop_events():
                hello_name, hello_until = ev.name, now + NAME_HOLD
                if GREET_EMOTION:
                    eyes_set_emotion(GREET_EMOTION)
                    greet_emotion_until = now + GREET_HOLD_SEC
                on_greet(ev.name)
            if greet_emotion_until and now > greet_emotion_until:
                greet_emotion_until = 0.0
                if _global_emotion_ref["value"] == GREET_EMOTION:
                    eyes_set_emotion("neutral")

            if present:
                gx, gy = gaze.update(st["offset"][0], st["offset"][1], dt)
                eyes.set_offset(gx, gy, immediate=True)        # already smooth: no 2nd lag

            emotion = _global_emotion_ref["value"]
            if present and emotion != last_applied:
                eyes.set_mood(EMOTION_TO_MOOD.get(emotion, DEFAULT))
                anim = EMOTION_TO_ANIM.get(emotion)
                if anim == "laugh": eyes.anim_laugh()
                elif anim == "confused": eyes.anim_confused()
                last_applied = emotion

            if not startup_complete:
                elapsed = time.monotonic() - startup_started

                neutral_pose = dict(EYE_POSES[NEUTRAL])
                startup_pose = dict(neutral_pose)

                # Each phase lasts 0.75 seconds: right, centre, left, centre.
                phase = min(int(elapsed / 0.75), 3)
                phase_t = (elapsed - phase * 0.75) / 0.75

                # Smoothstep easing avoids abrupt starts/stops.
                blend = phase_t * phase_t * (3.0 - 2.0 * phase_t)

                # Offset range: use 70% of the normal horizontal gaze range.
                gaze_right = eyes._positions[E][0] * 0.70
                gaze_left = eyes._positions[W][0] * 0.70
                
                if phase == 0:  # centre -> right
                    eyes.set_offset(gaze_right * blend, 0.0)
                    startup_pose["w"] = neutral_pose["w"] * (1.0 - 0.06 * blend)
                    startup_pose["h"] = neutral_pose["h"] * (1.0 - 0.06 * blend)
                    startup_pose["r_w"] = 1.20
                    startup_pose["r_h"] = 1.20
                    startup_pose["r_round"] = 0.57 * blend
                    
                elif phase == 1:  # right -> centre
                    eyes.set_offset(gaze_right * (1.0 - blend), 0.0)
                    startup_pose["w"] = neutral_pose["w"] * (0.94 + 0.06 * blend)
                    startup_pose["h"] = neutral_pose["h"] * (0.94 + 0.06 * blend)
                    startup_pose["r_w"] = 1.08 - 0.08 * blend
                    startup_pose["r_h"] = 1.08 - 0.08 * blend
                    startup_pose["r_round"] = 0.57 * (1.0 - blend)
                    
                elif phase == 2:  # centre -> left
                    eyes.set_offset(gaze_left * blend, 0.0)
                    startup_pose["l_w"] = 1.0 + 0.20 * blend
                    startup_pose["l_h"] = 1.0 + 0.20 * blend
                    startup_pose["r_w"] = 1.0 - 0.06 * blend
                    startup_pose["r_h"] = 1.0 - 0.06 * blend
                    startup_pose["l_round"] = 0.57 * blend
                    
                else:  # left -> centre
                    eyes.set_offset(gaze_left * (1.0 - blend), 0.0)
                    startup_pose["l_w"] = 1.08 - 0.08 * blend
                    startup_pose["l_h"] = 1.08 - 0.08 * blend
                    startup_pose["r_w"] = 0.94 + 0.06 * blend
                    startup_pose["r_h"] = 0.94 + 0.06 * blend
                    startup_pose["l_round"] = 0.57 * (1.0 - blend)
                    
                eyes._ptarget = startup_pose
                
                if elapsed >= 3.0:
                    startup_complete = True
                    eyes._ptarget = EYE_POSES[NEUTRAL]
                    eyes.set_offset(0.0, 0.0)
                    tracker.start_gate.set()
            eyes.update(dt)

            # ── render ───────────────────────────────────────────────
            screen.fill((8, 8, 8))
            screen.blit(eye_surf, (0, 0))

            hud_top = canvas_h - INFO_H if fullscreen else eyes_h
            sy = hud_top + 8
            if hud_on:
                if fullscreen:                                   # translucent strip over the eyes
                    strip = pygame.Surface((canvas_w, INFO_H), pygame.SRCALPHA)
                    strip.fill((0, 0, 0, 170))
                    screen.blit(strip, (0, hud_top))
                pygame.draw.line(screen, (28, 28, 28), (0, hud_top), (canvas_w, hud_top))
                screen.blit(font.render(f"faces: {st['count']}", True,
                                        (0, 210, 80) if present else (60, 60, 60)), (12, sy))
                screen.blit(font.render(
                    f"offset x:{eyes._toff_x:+.0f}  fps:{clock.get_fps():4.1f}  "
                    f"det:{getattr(detector, 'last_ms', 0):3.0f}ms  {mode}", True, (60, 60, 80)),
                    (12, sy + 18))
                # who is in frame, who is being looked at (>), time-box left, face width
                parts = []
                for p in st["people"]:
                    tag = (_fmt(p["remaining"]) if p["name"] and p["remaining"] > 0
                           else ("ready" if p["name"] else "..."))
                    parts.append(f"{'>' if p['attention'] else ''}{p['name'] or '?'} {tag} {p['px']}px")
                here = {p["name"] for p in st["people"] if p["name"]}
                parts += [f"({n} {_fmt(r)})" for n, r in st["cooldowns"] if n not in here]
                if parts:
                    screen.blit(font.render(("in frame: " + " | ".join(parts))[:82], True,
                                            (90, 120, 90)), (12, sy + 36))
                em = font.render(f"emotion: {emotion}", True, (100, 100, 100))
                screen.blit(em, (canvas_w - em.get_width() - 12, sy))
                screen.blit(font.render(
                    "1-8: emotion   D: debug   F: fullscreen   H: info   ESC: quit",
                    True, (55, 55, 55)), (12, canvas_h - 18))

            if hello_name and now < hello_until:                 # greeting caption
                if hud_on:
                    t = font_b.render(f"Hello, {hello_name}!", True, CYAN)
                    screen.blit(t, (canvas_w // 2 - t.get_width() // 2, sy))
                else:                                            # fullscreen, info hidden
                    t = font_h.render(f"Hello, {hello_name}!", True, CYAN)
                    screen.blit(t, (canvas_w // 2 - t.get_width() // 2, canvas_h - 44))

            if fullscreen:
                if FULLSCREEN_SMOOTH:
                    pygame.transform.smoothscale(screen, fs_buf.get_size(), fs_buf)
                else:
                    pygame.transform.scale(screen, fs_buf.get_size(), fs_buf)
                display.blit(fs_buf, (0, 0))
            else:
                display.blit(screen, (0, 0))
            pygame.display.flip()
            clock.tick(RENDER_FPS)                              # the ONLY frame limiter
    except KeyboardInterrupt:
        pass
    finally:
        tracker.stop()
        tracker.join(timeout=2.0)
        if cam: cam.release()
        if _HAS_CV2:
            try: cv2.destroyAllWindows()
            except Exception: pass
        try: detector.release()
        except Exception: pass
        pygame.quit()


if __name__ == "__main__":
    main()