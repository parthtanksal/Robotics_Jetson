from __future__ import annotations

import math
import random
import time
import threading
from typing import Optional

import pygame
import numpy as np

# ── Try importing robot modules (falls back to stubs automatically) ──────────
try:
    import config as _config
except ImportError:
    _config = None

try:
    from vision.face_detect import FaceDetector, FaceBox
    _HAS_DETECTOR = True
except ImportError:
    _HAS_DETECTOR = False
    FaceBox = object
    print("[roboeyes] vision.face_detect not found — using stub detector")

try:
    from vision.face_recognition import FaceRecogniser, RecognitionResult
    _HAS_RECOGNISER = True
except ImportError:
    _HAS_RECOGNISER = False
    print("[roboeyes] vision.face_recognition not found — using stub recogniser")

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    print("[roboeyes] OpenCV not found — running demo mode (no camera)")

# ════════════════════════════════════════════════════════════════════════════
#                         TUNING  (edit these freely)
# ════════════════════════════════════════════════════════════════════════════
FAST_TRACKING      = True    # per frame run ONLY the face detector (big latency win)
SHOW_DEBUG_AT_START = False  # cv2 debug window costs time every loop; press D to open

# Gaze spring — the main "smoothness" control
GAZE_SMOOTH_TIME   = 0.10    # sec to reach target.  lower = snappier, higher = silkier
GAZE_MAX_SPEED     = 0       # px/sec cap on eye speed (0 = unlimited)

CENTER_SMOOTH_TAU  = 0.03    # smoothing of the raw detected face centre (sec)
RECOGNITION_INTERVAL = 0.6   # sec between recognition attempts
LOST_FACE_GRACE    = 6       # missed frames before "face lost"
FACE_CONF_THRESH   = 0.35    # detector confidence (lower = catches more faces)

# ── Constants ────────────────────────────────────────────────────────────────
SCREEN_W  = 640
SCREEN_H  = 240
FPS       = 60

BLACK = (0,   0,   0)
CYAN  = (0, 229, 255)

# ── IMX219 camera config (Waveshare 8MP on Jetson Nano) ──────────────────────
CAM_W   = 640
CAM_H   = 480
CAM_FPS = 30

# flip-method: 0=none 1=ccw90 2=180 3=cw90 4=h-flip 6=v-flip
CAM_FLIP = 2

# IMPORTANT — appsink settings:
#   max-buffers=1 drop=true sync=false
# Without max-buffers=1 the appsink keeps an unbounded queue. If detection takes
# longer than 33 ms/frame (always, on a Jetson) the queue fills with old frames
# and you see the face with a growing delay of a second or more. This is the
# single biggest cause of "laggy camera".
_APPSINK = "appsink drop=true max-buffers=1 sync=false"

def _imx219_pipeline(w=CAM_W, h=CAM_H, fps=CAM_FPS, flip=CAM_FLIP):
    """GStreamer pipeline for IMX219 CSI camera on Jetson via nvarguscamerasrc.

    Requests the 1280x720 sensor mode (the 8MP mode caps at 21fps and makes
    Argus fail at 30fps), then nvvidconv downscales/flips to w x h.
    """
    return (
        f"nvarguscamerasrc sensor-id=0 ! "
        f"video/x-raw(memory:NVMM), width=1280, height=720, "
        f"format=NV12, framerate={fps}/1 ! "
        f"nvvidconv flip-method={flip} ! "
        f"video/x-raw, width={w}, height={h}, format=BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=BGR ! "
        f"{_APPSINK}"
    )

def _v4l2_pipeline(device="/dev/video0", w=CAM_W, h=CAM_H, fps=CAM_FPS):
    """Fallback GStreamer pipeline via v4l2src."""
    return (
        f"v4l2src device={device} ! "
        f"video/x-raw, width={w}, height={h}, framerate={fps}/1 ! "
        f"videoconvert ! {_APPSINK}"
    )

# How far (pixels) eyes can travel from centre
EYE_TRAVEL_X = 55
EYE_TRAVEL_Y = 28

# Dead-zone: fraction of half-frame where eyes don't move (avoids jitter)
DEAD_ZONE = 0.06

# Emotion → RoboEyes mood
EMOTION_TO_MOOD = {
    "happy":     "HAPPY",
    "playful":   "HAPPY",
    "warm":      "HAPPY",
    "confident": "DEFAULT",
    "curious":   "DEFAULT",
    "calm":      "TIRED",
    "neutral":   "DEFAULT",
    "angry":     "ANGRY",
    "tired":     "TIRED",
}

EMOTION_TO_ANIM = {
    "happy":   "laugh",
    "playful": "laugh",
    "curious": "confused",
}

# ── Stubs ────────────────────────────────────────────────────────────────────
class _StubFaceBox:
    def __init__(self, x, y, w, h):
        self.x = x; self.y = y; self.w = w; self.h = h
        self.confidence = 0.99
        normed = np.random.randn(512).astype(np.float32)
        self.normed_embedding = normed / np.linalg.norm(normed)
        self.is_large_enough = True

class _StubDetector:
    """
    No camera needed. Simulates a face sweeping left ↔ right so you
    can verify eye tracking visually before plugging in real hardware.
    Face is absent for 2s, then sweeps for 8s, then absent 2s, repeat.
    """
    def __init__(self):
        self.face_count = 0
        self.last_ms = 0.0
        self._start = time.time()
        self.CAM_W = 640
        self.CAM_H = 480

    def detect(self, frame):
        t     = time.time() - self._start
        cycle = t % 12.0                          # 12-second loop

        if cycle < 2.0 or cycle >= 10.0:          # 2s absent at start/end
            self.face_count = 0
            return []

        progress = (cycle - 2.0) / 8.0            # 0 → 1
        norm_x   =  math.sin(progress * 2 * math.pi)
        norm_y   =  math.sin(progress * math.pi) * 0.25

        w, h   = 120, 120
        cx_px  = int((norm_x * 0.65 + 1.0) / 2.0 * self.CAM_W)
        cy_px  = int((norm_y * 0.40 + 1.0) / 2.0 * self.CAM_H)
        x      = cx_px - w // 2
        y      = cy_px - h // 2

        self.face_count = 1
        return [_StubFaceBox(x, y, w, h)]

    def release(self): pass

class _StubRecognitionResult:
    name = "Parth"; confidence = 0.91; is_known = True

class _StubRecogniser:
    def identify(self, face_box): return _StubRecognitionResult()
    def reload(self): pass


# ── Fast tracking detector ───────────────────────────────────────────────────
# FaceDetector.detect() calls insightface's app.get(), which runs EVERY model
# (detection + 3D landmarks + 2D landmarks + gender/age + recognition) on every
# frame. Tracking only needs the box. So we call just the detection model and
# compute the 512-d embedding lazily — on the recognition thread, and only when
# the tracker actually asks to identify a face.
class _LazyFaceBox(FaceBox):
    """FaceBox whose normed_embedding is computed on first access."""

    def __init__(self, x, y, w, h, conf, kps, frame, rec_model, raw_bbox):
        super().__init__(x=x, y=y, w=w, h=h, confidence=conf,
                         _normed_embedding=None, _kps=kps)
        self._frame, self._rec, self._raw = frame, rec_model, raw_bbox

    @property
    def normed_embedding(self):
        if self._normed_embedding is None and self._rec is not None \
                and self._kps is not None:
            try:
                from insightface.app.common import Face
                face = Face(bbox=self._raw[:4], kps=self._kps,
                            det_score=float(self._raw[4]))
                self._rec.get(self._frame, face)
                self._normed_embedding = face.normed_embedding
            except Exception as e:
                print(f"[main] embedding failed: {e}")
        return self._normed_embedding


class FastFaceDetector:
    """Detector-only wrapper around FaceDetector (same detect/get_app/release API)."""

    def __init__(self, inner, conf_thresh=0.35):
        self._inner = inner
        self._app = inner.get_app()
        self._conf = conf_thresh
        self._rec = self._app.models.get("recognition")
        self._last_faces = []
        self.last_ms = 0.0                       # smoothed detect time (for HUD)

    @property
    def face_count(self):
        return len(self._last_faces)

    def get_app(self):
        return self._app

    def detect(self, frame):
        if frame is None:
            self._last_faces = []
            return []
        t0 = time.perf_counter()
        try:
            bboxes, kpss = self._app.det_model.detect(frame, max_num=0, metric="default")
        except Exception as e:
            print(f"[main] fast detect error: {e}")
            return []

        boxes = []
        if bboxes is not None:
            for i in range(bboxes.shape[0]):
                score = float(bboxes[i, 4])
                if score < self._conf:
                    continue
                x1, y1, x2, y2 = [int(v) for v in bboxes[i, :4]]
                x1, y1 = max(0, x1), max(0, y1)
                kps = kpss[i].copy() if kpss is not None else None
                boxes.append(_LazyFaceBox(x1, y1, max(1, x2 - x1), max(1, y2 - y1),
                                          score, kps, frame, self._rec,
                                          bboxes[i].copy()))
        self._last_faces = boxes
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_ms = ms if self.last_ms == 0 else self.last_ms * 0.9 + ms * 0.1
        return boxes

    def release(self):
        self._inner.release()


# ── RoboEyes ─────────────────────────────────────────────────────────────────
DEFAULT="DEFAULT"; HAPPY="HAPPY"; TIRED="TIRED"; ANGRY="ANGRY"
N="N"; NE="NE"; E="E"; SE="SE"; S="S"; SW="SW"; W="W"; NW="NW"
ON=True; OFF=False

class RoboEyes:
    def __init__(self, surface: pygame.Surface):
        self._surf = surface
        self._w = surface.get_width()
        self._h = surface.get_height()
        self._clock = pygame.time.Clock()
        self._fps   = FPS

        self.eye_l_width   = 110
        self.eye_l_height  = 140
        self.eye_l_radius  = 30
        self.eye_r_width   = 110
        self.eye_r_height  = 140
        self.eye_r_radius  = 30
        self.space_between = 40

        # Current animated values (lerped each frame toward targets)
        self._l_top = 0.0;  self._l_bot = 0.0
        self._r_top = 0.0;  self._r_bot = 0.0
        self._tl_top= 0.0;  self._tl_bot= 0.0
        self._tr_top= 0.0;  self._tr_bot= 0.0

        self._angry_cur = 0.0; self._angry_tgt = 0.0

        # ── Eye position offset (THIS is what tracking writes to) ────
        self._off_x  = 0.0;  self._off_y  = 0.0   # current (lerped)
        self._toff_x = 0.0;  self._toff_y = 0.0   # target  (set externally)

        self._mood = DEFAULT

        self._blink_state = "open"
        self._blink_lid   = 0.0
        self._blink_left  = True
        self._blink_right = True

        self._laugh_active = False; self._laugh_y = 0.0
        self._laugh_dir    = 1;    self._laugh_count = 0

        self._conf_active  = False; self._conf_x = 0.0
        self._conf_dir     = 1;    self._conf_count = 0

        self._autoblink          = False
        self._autoblink_timer    = time.time()
        self._autoblink_next     = 3.0
        self._autoblink_interval = 3.0
        self._autoblink_variation= 2.0

        self._idle           = False
        self._idle_suppressed= False   # locked True while face tracking
        self._idle_timer     = time.time()
        self._idle_next      = 3.5
        self._idle_interval  = 3.5
        self._idle_variation = 2.0

        # Lerp speeds. _rate() rescales them to the real frame time.
        self.LERP_LID = 0.12
        self.LERP_POS = 0.20
        self._ref_dt_ms = 1000.0 / FPS

        self._moods = {
            DEFAULT: dict(top=0.00, bot=0.00, angry=False),
            HAPPY:   dict(top=0.00, bot=0.28, angry=False),
            TIRED:   dict(top=0.42, bot=0.00, angry=False),
            ANGRY:   dict(top=0.00, bot=0.00, angry=True ),
        }
        self._build_positions()

    def begin(self, w, h, fps=60):
        self._w=w; self._h=h; self._fps=fps
        self._build_positions()

    def _build_positions(self):
        max_x = self._w//2 - self.eye_l_width - self.space_between//2 - 20
        max_y = self._h//2 - self.eye_l_height//2 - 16
        hx = max_x // 2
        self._positions = {
            DEFAULT:(0,0), N:(0,-max_y), S:(0,max_y),
            W:(-hx,0), E:(hx,0),
            NW:(-hx,-max_y), NE:(hx,-max_y),
            SW:(-hx,max_y),  SE:(hx,max_y),
        }

    # ── Public API ───────────────────────────────────────────────────
    def set_mood(self, mood):
        self._mood = mood
        self._apply_mood()

    def set_position(self, direction):
        """Snap to one of 9 cardinal positions. Used by idle mode."""
        pos = self._positions.get(direction, (0, 0))
        self._toff_x, self._toff_y = float(pos[0]), float(pos[1])

    def set_offset(self, ox: float, oy: float):
        """
        Directly set the eye target offset in pixels.
        ox > 0 → eyes look RIGHT   ox < 0 → eyes look LEFT
        oy > 0 → eyes look DOWN    oy < 0 → eyes look UP
        """
        self._toff_x = ox
        self._toff_y = oy

    def suppress_idle(self, active: bool):
        """Freeze idle wandering while face tracking is in control."""
        self._idle_suppressed = active

    def blink(self, left=True, right=True):
        if self._blink_state != "open": return
        self._blink_state = "closing"; self._blink_lid = 0.0
        self._blink_left = left; self._blink_right = right

    def anim_laugh(self):
        if self._laugh_active or self._conf_active: return
        self._laugh_active=True; self._laugh_y=0.0
        self._laugh_dir=1; self._laugh_count=0

    def anim_confused(self):
        if self._conf_active or self._laugh_active: return
        self._conf_active=True; self._conf_x=0.0
        self._conf_dir=1; self._conf_count=0

    def set_autoblinker(self, active, interval=3.0, variation=2.0):
        self._autoblink = active
        self._autoblink_interval = interval; self._autoblink_variation = variation
        self._autoblink_timer = time.time()
        self._autoblink_next  = interval + random.random() * variation

    def set_idle_mode(self, active, interval=3.5, variation=2.0):
        self._idle = active
        self._idle_interval = interval; self._idle_variation = variation
        self._idle_timer = time.time()
        self._idle_next  = interval + random.random() * variation
        if not active:
            self._toff_x = 0.0; self._toff_y = 0.0

    def open(self):  self._tl_top=self._tr_top=0.0; self._apply_mood()
    def close(self): self._tl_top=self._tr_top=1.0

    def update(self):
        # No framerate argument: the main loop's clock.tick(FPS) paces the app.
        dt_ms = self._clock.tick()
        self._tick(dt_ms)

    def draw_eyes(self):
        self._tick()

    def _rate(self, factor, dt_ms):
        """Rescale a lerp factor (tuned for one frame at _ref_dt_ms) to real dt."""
        if dt_ms <= 0:
            return factor
        ratio = dt_ms / self._ref_dt_ms
        return 1.0 - (1.0 - factor) ** ratio

    def _step(self, base, dt_ms):
        """Rescale a per-frame additive increment the same way."""
        return base * (dt_ms / self._ref_dt_ms)

    # ── Internal tick ────────────────────────────────────────────────
    def _tick(self, dt_ms=None):
        if dt_ms is None:
            dt_ms = self._ref_dt_ms
        dt_ms = max(1.0, min(dt_ms, 250.0))
        now = time.time()

        # Auto-blink
        if self._autoblink and self._blink_state == "open":
            if now - self._autoblink_timer >= self._autoblink_next:
                self.blink()
                self._autoblink_timer = now
                self._autoblink_next  = (self._autoblink_interval
                                         + random.random() * self._autoblink_variation)

        # Idle wandering — only when not suppressed by face tracking
        if self._idle and not self._idle_suppressed and \
           not self._laugh_active and not self._conf_active:
            if now - self._idle_timer >= self._idle_next:
                dirs = [DEFAULT,N,NE,E,SE,S,SW,W,NW]
                self.set_position(random.choice(dirs))
                self._idle_timer = now
                self._idle_next  = (self._idle_interval
                                    + random.random() * self._idle_variation)

        self._update_blink(dt_ms)

        # Laugh jitter
        jx = 0.0; jy = 0.0
        if self._laugh_active:
            self._laugh_y += self._step(self._laugh_dir * 5, dt_ms)
            if abs(self._laugh_y) >= 14:
                self._laugh_dir *= -1; self._laugh_count += 1
            if self._laugh_count >= 8:
                self._laugh_active=False; self._laugh_y=0.0
            jy = self._laugh_y

        # Confused jitter
        if self._conf_active:
            self._conf_x += self._step(self._conf_dir * 6, dt_ms)
            if abs(self._conf_x) >= 18:
                self._conf_dir *= -1; self._conf_count += 1
            if self._conf_count >= 8:
                self._conf_active=False; self._conf_x=0.0
            jx = self._conf_x

        lid_f = self._rate(self.LERP_LID, dt_ms)
        pos_f = self._rate(self.LERP_POS, dt_ms)
        self._l_top     = self._lerp(self._l_top,     self._tl_top,  lid_f)
        self._l_bot     = self._lerp(self._l_bot,     self._tl_bot,  lid_f)
        self._r_top     = self._lerp(self._r_top,     self._tr_top,  lid_f)
        self._r_bot     = self._lerp(self._r_bot,     self._tr_bot,  lid_f)
        self._angry_cur = self._lerp(self._angry_cur, self._angry_tgt, lid_f)
        self._off_x     = self._lerp(self._off_x,     self._toff_x,  pos_f)
        self._off_y     = self._lerp(self._off_y,     self._toff_y,  pos_f)

        self._draw(jx, jy)

    def _update_blink(self, dt_ms):
        step_close = self._step(0.15, dt_ms)
        step_open  = self._step(0.12, dt_ms)
        if self._blink_state == "closing":
            self._blink_lid = min(self._blink_lid + step_close, 1.0)
            if self._blink_left:  self._tl_top = self._blink_lid
            if self._blink_right: self._tr_top = self._blink_lid
            if self._blink_lid >= 1.0: self._blink_state = "opening"
        elif self._blink_state == "opening":
            self._blink_lid = max(self._blink_lid - step_open, 0.0)
            if self._blink_left:  self._tl_top = self._blink_lid
            if self._blink_right: self._tr_top = self._blink_lid
            if self._blink_lid <= 0.0:
                self._blink_state = "open"; self._apply_mood()

    def _apply_mood(self):
        m = self._moods.get(self._mood, self._moods[DEFAULT])
        if self._blink_state == "open":
            self._tl_top = m['top']; self._tr_top = m['top']
        self._tl_bot = m['bot']; self._tr_bot = m['bot']
        self._angry_tgt = 1.0 if m['angry'] else 0.0

    def _draw(self, jx, jy):
        s = self._surf; s.fill(BLACK)
        cx = self._w // 2; cy = self._h // 2
        gap = self.eye_l_width + self.space_between
        ox = int(self._off_x) + int(jx)
        oy = int(self._off_y) + int(jy)
        lx = cx - gap // 2 + ox
        rx = cx + gap // 2 + ox
        ey = cy + oy
        m = self._moods.get(self._mood, self._moods[DEFAULT])
        self._draw_eye(s, lx, ey, self.eye_l_width, self.eye_l_height,
                       self.eye_l_radius, self._l_top, self._l_bot, m['angry'], 'L')
        self._draw_eye(s, rx, ey, self.eye_r_width, self.eye_r_height,
                       self.eye_r_radius, self._r_top, self._r_bot, m['angry'], 'R')

    def _draw_eye(self, surf, cx, cy, w, h, r, top_lid, bot_lid, angry, side):
        x = cx - w // 2; y = cy - h // 2
        eye = pygame.Surface((w, h), pygame.SRCALPHA)
        self._fill_rrect(eye, CYAN, 0, 0, w, h, r)
        if top_lid > 0.005:
            pygame.draw.rect(eye, BLACK, (0, 0, w, int(h * top_lid)))
        if bot_lid > 0.005:
            cut = int(h * bot_lid)
            pts = [(int(i/30*w), h - cut + int(cut*1.6*math.sin(i/30*math.pi)))
                   for i in range(31)]
            pts += [(w+1, h+1), (-1, h+1)]
            pygame.draw.polygon(eye, BLACK, pts)
        if angry and self._angry_cur > 0.01:
            a = self._angry_cur
            th = int(h*0.52*a); tw = int(w*0.65*a)
            pts = [(w,0),(w-tw,0),(w,th)] if side=='L' else [(0,0),(tw,0),(0,th)]
            pygame.draw.polygon(eye, BLACK, pts)
        surf.blit(eye, (x, y))

    @staticmethod
    def _fill_rrect(surf, color, x, y, w, h, r):
        r = min(r, w//2, h//2)
        pygame.draw.rect(surf, color, (x+r, y, w-2*r, h))
        pygame.draw.rect(surf, color, (x, y+r, w, h-2*r))
        for cx2, cy2 in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
            pygame.draw.circle(surf, color, (cx2, cy2), r)

    @staticmethod
    def _lerp(a, b, t): return a + (b - a) * t


# ── Gaze spring ──────────────────────────────────────────────────────────────
class GazeSmoother:
    """
    Critically-damped spring (SmoothDamp) on the eye offset, run every render
    frame. Position AND velocity carry over between frames, so a late, noisy or
    missing detection only changes where the eyes are heading — they never
    stop, stick, or jump.
    """

    def __init__(self, smooth_time=0.1, max_speed=0.0):
        self.smooth_time = smooth_time
        self.max_speed = max_speed
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0

    def snap(self, x, y):
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0

    def _axis(self, cur, target, vel, dt):
        st = max(1e-3, self.smooth_time)
        omega = 2.0 / st
        k = omega * dt
        decay = 1.0 / (1.0 + k + 0.48 * k * k + 0.235 * k * k * k)
        change = cur - target
        if self.max_speed > 0:
            lim = self.max_speed * st
            change = max(-lim, min(lim, change))
        reach = cur - change
        tmp = (vel + omega * change) * dt
        vel = (vel - omega * tmp) * decay
        out = reach + (change + tmp) * decay
        if (target - cur > 0) == (out > target):      # never overshoot
            out, vel = target, 0.0
        return out, vel

    def update(self, tx, ty, dt):
        dt = max(1e-3, min(dt, 0.05))
        self.x, self.vx = self._axis(self.x, tx, self.vx, dt)
        self.y, self.vy = self._axis(self.y, ty, self.vy, dt)
        return self.x, self.y


# ── Face → eye offset calculator ─────────────────────────────────────────────
def _normalize_center(cx, cy, cam_w, cam_h):
    """Face centre in pixels → normalised -1..+1 (0 = frame centre)."""
    nx = (cx - cam_w / 2.0) / (cam_w / 2.0)
    ny = (cy - cam_h / 2.0) / (cam_h / 2.0)
    return nx, ny


def face_to_offset(face, cam_w: int, cam_h: int):
    """Stateless FaceBox → (ox, oy) eye offset pixels. Simple utility."""
    fc_x = face.x + face.w / 2.0
    fc_y = face.y + face.h / 2.0
    nx, ny = _normalize_center(fc_x, fc_y, cam_w, cam_h)

    def dz(v):
        if abs(v) < DEAD_ZONE:
            return 0.0
        sign = 1.0 if v > 0 else -1.0
        return sign * (abs(v) - DEAD_ZONE) / (1.0 - DEAD_ZONE)

    nx = max(-1.0, min(1.0, dz(nx)))
    ny = max(-1.0, min(1.0, dz(ny)))
    return nx * EYE_TRAVEL_X, ny * EYE_TRAVEL_Y


# ── Background face-tracking thread ─────────────────────────────────────────
# Capture + detection + recognition run here at whatever pace the camera and
# models sustain; the render loop just reads the latest snapshot and glides
# toward it at a steady 60fps. This thread also owns the cv2 debug window.
class FaceTrackerThread(threading.Thread):
    def __init__(self, cap, detector, recogniser, cam_w, cam_h,
                 recognition_interval=RECOGNITION_INTERVAL,
                 lost_face_grace=LOST_FACE_GRACE,
                 center_smooth_tau=CENTER_SMOOTH_TAU,
                 show_debug=SHOW_DEBUG_AT_START):
        super().__init__(daemon=True)
        self.cap = cap
        self.detector = detector
        self.recogniser = recogniser
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.recognition_interval = recognition_interval
        self.lost_face_grace = lost_face_grace
        self.center_smooth_tau = center_smooth_tau

        self.show_debug = show_debug   # main thread flips this

        self._lock = threading.Lock()
        self._running = True

        self._offset = (0.0, 0.0)
        self._smoothed_center = None
        self._last_detect_time = None
        self._dz_active_x = False
        self._dz_active_y = False

        self._face_present = False
        self._raw_face_count = 0
        self._miss_streak = 0

        self._person_name = None
        self._name_ts = 0.0
        self._last_recog_time = 0.0
        self._recog_busy = False

        self._debug_frame = None
        self._debug_faces = []
        self._last_show_debug = False

    def stop(self):
        self._running = False

    # ── Dead-zone with hysteresis (per axis) ───────────────────────────
    def _deadzone_axis(self, v, active_prev):
        enter = DEAD_ZONE
        exit_ = DEAD_ZONE * 0.5
        thresh = exit_ if active_prev else enter
        if abs(v) < thresh:
            return 0.0, False
        sign = 1.0 if v > 0 else -1.0
        return sign * (abs(v) - thresh) / (1.0 - thresh), True

    def _center_to_offset(self, cx, cy):
        nx, ny = _normalize_center(cx, cy, self.cam_w, self.cam_h)
        nx, self._dz_active_x = self._deadzone_axis(nx, self._dz_active_x)
        ny, self._dz_active_y = self._deadzone_axis(ny, self._dz_active_y)
        nx = max(-1.0, min(1.0, nx))
        ny = max(-1.0, min(1.0, ny))
        return nx * EYE_TRAVEL_X, ny * EYE_TRAVEL_Y

    # ── Non-blocking recognition ────────────────────────────────────────
    def _recognise_async(self, face_box):
        def worker():
            try:
                result = self.recogniser.identify(face_box)
                if result.is_known:
                    with self._lock:
                        self._person_name = result.name
                        self._name_ts = time.time()
            except Exception:
                pass
            finally:
                self._recog_busy = False
        threading.Thread(target=worker, daemon=True).start()

    def run(self):
        while self._running:
            frame = None
            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    frame = None

            faces = self.detector.detect(frame)
            has_face_now = len(faces) > 0

            if has_face_now:
                self._miss_streak = 0
            else:
                self._miss_streak += 1

            debounced_present = has_face_now or self._miss_streak < self.lost_face_grace

            offset = None
            if has_face_now:
                largest = max(faces, key=lambda f: f.w * f.h)
                cx = largest.x + largest.w / 2.0
                cy = largest.y + largest.h / 2.0

                now_t = time.time()
                if self._smoothed_center is None:
                    self._smoothed_center = (cx, cy)
                else:
                    dt = now_t - (self._last_detect_time or now_t)
                    dt = max(0.0, min(dt, 0.5))
                    alpha = 1.0 - math.exp(-dt / self.center_smooth_tau) if dt > 0 else 1.0
                    px, py = self._smoothed_center
                    px += (cx - px) * alpha
                    py += (cy - py) * alpha
                    self._smoothed_center = (px, py)
                self._last_detect_time = now_t

                sx, sy = self._smoothed_center
                offset = self._center_to_offset(sx, sy)

                is_large = getattr(largest, 'is_large_enough', True)
                if (is_large and not self._recog_busy
                        and (now_t - self._last_recog_time) >= self.recognition_interval):
                    self._last_recog_time = now_t
                    self._recog_busy = True
                    self._recognise_async(largest)

            elif not debounced_present:
                # Face is really gone (not just one missed frame): forget the
                # filter state so it doesn't anchor to a stale position.
                # (Previously ANY single missed frame cleared this, which made
                # the eyes glitch back toward centre whenever the detector
                # flickered.)
                self._smoothed_center = None
                self._last_detect_time = None
                self._dz_active_x = False
                self._dz_active_y = False

            with self._lock:
                if offset is not None:
                    self._offset = offset
                elif not debounced_present:
                    self._offset = (0.0, 0.0)   # no stale offset on next appearance
                self._face_present = debounced_present
                self._raw_face_count = len(faces)
                self._debug_frame = frame
                self._debug_faces = faces

            # ── Debug window lives here, not on the render thread ───────
            if _HAS_CV2:
                if self.show_debug and frame is not None:
                    self._draw_debug(frame, faces)
                elif not self.show_debug and self._last_show_debug:
                    cv2.destroyAllWindows()
                self._last_show_debug = self.show_debug

            if self.cap is None:
                time.sleep(1 / 30)   # stub mode: don't spin a CPU core

    def _draw_debug(self, frame, faces):
        dbg = frame.copy()
        for f in faces:
            cv2.rectangle(dbg, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 80), 2)
            cx_f = f.x + f.w // 2
            cy_f = f.y + f.h // 2
            cv2.circle(dbg, (cx_f, cy_f), 5, (0, 229, 255), -1)
            cv2.putText(dbg, f"{getattr(f,'confidence',0):.2f}",
                        (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 80), 1)

        cv2.line(dbg, (self.cam_w//2 - 15, self.cam_h//2),
                      (self.cam_w//2 + 15, self.cam_h//2), (60,60,60), 1)
        cv2.line(dbg, (self.cam_w//2, self.cam_h//2 - 15),
                      (self.cam_w//2, self.cam_h//2 + 15), (60,60,60), 1)

        ox_now, oy_now = self._offset
        cv2.putText(dbg,
                    f"eye offset  x:{ox_now:+.0f}  y:{oy_now:+.0f}  "
                    f"faces:{len(faces)}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 229, 255), 1)
        cv2.imshow("RoboEyes — Camera Debug  (D to hide)", dbg)
        cv2.waitKey(1)

    def get_state(self):
        """Thread-safe snapshot of the latest tracking results."""
        with self._lock:
            return dict(
                offset=self._offset,
                face_present=self._face_present,
                raw_face_count=self._raw_face_count,
                person_name=self._person_name,
                name_ts=self._name_ts,
                debug_frame=self._debug_frame,
                debug_faces=self._debug_faces,
            )


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    INFO_H = 56
    CANVAS_W, CANVAS_H = SCREEN_W, SCREEN_H + INFO_H

    fullscreen = False
    display = pygame.display.set_mode((CANVAS_W, CANVAS_H))
    pygame.display.set_caption("RoboEyes — Face Tracking")
    screen = pygame.Surface((CANVAS_W, CANVAS_H))

    eye_surf = pygame.Surface((SCREEN_W, SCREEN_H))
    eyes = RoboEyes(eye_surf)
    eyes.begin(SCREEN_W, SCREEN_H, FPS)
    # The gaze spring below does the smoothing; RoboEyes' own position lerp
    # on top of it would just add lag. 1.0 = pass-through.
    eyes.LERP_POS = 1.0

    gaze = GazeSmoother(GAZE_SMOOTH_TIME, GAZE_MAX_SPEED)

    # -- Camera: IMX219 CSI on Jetson via GStreamer nvarguscamerasrc ----------
    cap   = None
    cam_w = CAM_W
    cam_h = CAM_H

    if _HAS_CV2:
        pipeline = _imx219_pipeline()
        print("[main] Trying IMX219 GStreamer pipeline ...")
        print(f"       {pipeline}")
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        if not cap.isOpened():
            print("[main] nvarguscamerasrc failed -> trying v4l2src /dev/video0")
            cap.release()
            cap = cv2.VideoCapture(
                _v4l2_pipeline("/dev/video0"), cv2.CAP_GSTREAMER)

        if not cap.isOpened():
            print("[main] GStreamer v4l2 failed -> trying cv2.VideoCapture(0)")
            cap.release()
            cap = cv2.VideoCapture(0)

        if cap.isOpened():
            print("[main] Camera opened -- warming up (discarding 15 frames) ...")
            for _ in range(15):
                cap.read()
            ret, test = cap.read()
            if ret and test is not None:
                cam_h, cam_w = test.shape[:2]
                g = float(test[:,:,1].mean())
                b = float(test[:,:,0].mean())
                r = float(test[:,:,2].mean())
                bright = float(test.mean())
                print(f"[main] Camera ready  {cam_w}x{cam_h}  "
                      f"brightness={bright:.0f}  R={r:.0f} G={g:.0f} B={b:.0f}")
                if bright < 5:
                    print("[main] WARNING: very dark frame -- check lens / IR-CUT filter")
                if g > r * 2 and g > b * 2:
                    print("[main] WARNING: still green -- try CAM_FLIP=0 or CAM_FLIP=4")
            else:
                print("[main] WARNING: cap.read() returned no frame after warmup "
                      "-- falling back to demo mode.")
                cap.release()
                cap = None

        if cap is None:
            print("[main] No camera found -- running demo mode (stub sweeping face)")

    # ── Detector / recogniser ────────────────────────────────────────
    if _HAS_DETECTOR and cap:
        try:
            detector = FaceDetector(_config)
            detector._conf_thresh = FACE_CONF_THRESH

            # Detector input size matched to the camera frame (multiples of 32).
            # (640,640) on a 640x480 frame wastes ~25% of the work on padding.
            det_w = (cam_w + 31) // 32 * 32
            det_h = (cam_h + 31) // 32 * 32
            if detector._app is not None:
                try:
                    detector._app.prepare(ctx_id=0, det_size=(det_w, det_h))
                    print(f"[main] Detector prepared at ({det_w},{det_h})")
                except Exception:
                    pass

            # Warn if running on CPU — that alone causes heavy lag.
            try:
                import onnxruntime as ort
                provs = ort.get_available_providers()
                if "CUDAExecutionProvider" not in provs:
                    print(f"[main] WARNING: CUDAExecutionProvider NOT available {provs} "
                          f"-- InsightFace is on CPU (very laggy). Install onnxruntime-gpu.")
            except Exception:
                pass

            # Recogniser is built on the full detector (it needs app.get for
            # the enrolment photos); tracking then uses the fast wrapper.
            recogniser = FaceRecogniser(_config, detector) if _HAS_RECOGNISER \
                         else _StubRecogniser()

            if FAST_TRACKING:
                detector = FastFaceDetector(detector, FACE_CONF_THRESH)
                print("[main] Fast tracking ON (detector-only per frame)")
            print(f"[main] InsightFace ready  conf_thresh={FACE_CONF_THRESH}")

        except Exception as e:
            import traceback
            print(f"[main] InsightFace load failed: {e}  → stubs")
            traceback.print_exc()
            detector   = _StubDetector()
            recogniser = _StubRecogniser()
            if cap:
                cap.release(); cap = None
            cam_w, cam_h = CAM_W, CAM_H
    else:
        detector   = _StubDetector()
        recogniser = _StubRecogniser()
        cam_w, cam_h = CAM_W, CAM_H

    tracker = FaceTrackerThread(cap, detector, recogniser, cam_w, cam_h)
    tracker.start()

    # ── State ────────────────────────────────────────────────────────
    had_face      = False
    current_emotion = "neutral"
    last_emotion    = ""
    NAME_HOLD     = 4.0
    last_frame_t  = time.time()

    # Standby defaults — sleepy until a face shows up
    eyes.set_mood(TIRED)
    eyes.set_autoblinker(ON, 5, 2)
    eyes.set_idle_mode(ON, 4, 2)

    font   = pygame.font.SysFont("monospace", 13)
    font_b = pygame.font.SysFont("monospace", 13, bold=True)
    clock  = pygame.time.Clock()

    print("\nRunning — move your face left/right and eyes will follow.")
    print("Keys: 1=neutral 2=happy 3=curious 4=calm 5=confident 6=playful 7=warm 8=angry")
    print("      D=toggle debug camera window   F=toggle fullscreen   ESC=quit")
    print("\n[NOTE] Call  current_emotion = result.emotion  from BehaviourManager\n")

    running = True
    while running:
        now = time.time()
        dt = now - last_frame_t
        last_frame_t = now

        # ── Events ──────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if   event.key == pygame.K_ESCAPE: running = False
                elif event.key == pygame.K_1: current_emotion = "neutral"
                elif event.key == pygame.K_2: current_emotion = "happy"
                elif event.key == pygame.K_3: current_emotion = "curious"
                elif event.key == pygame.K_4: current_emotion = "calm"
                elif event.key == pygame.K_5: current_emotion = "confident"
                elif event.key == pygame.K_6: current_emotion = "playful"
                elif event.key == pygame.K_7: current_emotion = "warm"
                elif event.key == pygame.K_8: current_emotion = "angry"
                elif event.key == pygame.K_d:
                    tracker.show_debug = not tracker.show_debug
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    if fullscreen:
                        display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    else:
                        display = pygame.display.set_mode((CANVAS_W, CANVAS_H))

        # ── Latest tracking snapshot (non-blocking) ─────────────────
        state        = tracker.get_state()
        faces        = state['debug_faces']
        face_present = state['face_present']
        person_name  = state['person_name']
        name_timer   = state['name_ts']

        # ── Face appeared / lost ─────────────────────────────────────
        if face_present and not had_face:
            eyes.suppress_idle(True)
            eyes.set_idle_mode(OFF)
            eyes.set_autoblinker(ON, 3, 1)
            eyes.blink()
            gaze.snap(eyes._off_x, eyes._off_y)   # start from where the eyes really are
            current_emotion = "neutral"           # wake up neutral, not stuck "calm"
            last_emotion = ""
            print("[face] Face detected — tracking")

        elif not face_present and had_face:
            eyes.suppress_idle(False)
            eyes.set_offset(0.0, 0.0)
            eyes.set_mood(TIRED)
            eyes.set_idle_mode(ON, 4, 2)
            eyes.set_autoblinker(ON, 5, 2)
            current_emotion = "calm"
            print("[face] Face lost — standby")

        had_face = face_present

        # ── Apply tracked offset to eyes (through the gaze spring) ──
        if face_present:
            tx, ty = state['offset']
            eyes.set_offset(*gaze.update(tx, ty, dt))

        # ── Emotion → mood (only on change) ──────────────────────────
        if face_present and current_emotion != last_emotion:
            mood = EMOTION_TO_MOOD.get(current_emotion, DEFAULT)
            eyes.set_mood(mood)
            anim = EMOTION_TO_ANIM.get(current_emotion)
            if anim == "laugh":    eyes.anim_laugh()
            elif anim == "confused": eyes.anim_confused()
            last_emotion = current_emotion

        eyes.update()

        # ── Render ───────────────────────────────────────────────────
        screen.fill((8, 8, 8))
        screen.blit(eye_surf, (0, 0))

        pygame.draw.line(screen, (28,28,28), (0, SCREEN_H), (SCREEN_W, SCREEN_H))
        sy = SCREEN_H + 8

        fc_col = (0, 210, 80) if face_present else (60, 60, 60)
        screen.blit(font.render(f"faces: {len(faces)}", True, fc_col), (12, sy))

        screen.blit(font.render(
            f"offset x:{eyes._toff_x:+.0f}  fps:{clock.get_fps():4.1f}  "
            f"det:{getattr(detector, 'last_ms', 0):3.0f}ms",
            True, (50,50,70)), (12, sy+18))

        if person_name and (time.time() - name_timer < NAME_HOLD):
            t = font_b.render(f"Hello, {person_name}!", True, CYAN)
            screen.blit(t, (SCREEN_W//2 - t.get_width()//2, sy))

        em_txt = font.render(f"emotion: {current_emotion}", True, (100,100,100))
        screen.blit(em_txt, (SCREEN_W - em_txt.get_width() - 12, sy))

        screen.blit(font.render("1-8: emotion   D: debug   F: fullscreen   ESC: quit",
                                True, (35,35,35)),
                    (12, SCREEN_H + INFO_H - 18))

        # ── Present canvas to the real display (scaled if fullscreen) ──
        if fullscreen:
            disp_w, disp_h = display.get_size()
            scale  = min(disp_w / CANVAS_W, disp_h / CANVAS_H)
            new_w, new_h = int(CANVAS_W * scale), int(CANVAS_H * scale)
            scaled = pygame.transform.smoothscale(screen, (new_w, new_h))
            display.fill((0, 0, 0))
            display.blit(scaled, ((disp_w - new_w) // 2, (disp_h - new_h) // 2))
        else:
            display.blit(screen, (0, 0))

        pygame.display.flip()
        clock.tick(FPS)

    # ── Cleanup ──────────────────────────────────────────────────────
    tracker.stop()
    tracker.join(timeout=1.0)
    if cap: cap.release()
    if _HAS_CV2: cv2.destroyAllWindows()
    try: detector.release()
    except: pass
    pygame.quit()


# ── Integration helper ────────────────────────────────────────────────────────
#   from roboeyes_face import eyes_set_emotion
#   result = router.route(text)
#   eyes_set_emotion(result.emotion)
_global_emotion_ref = {"value": "neutral"}

def eyes_set_emotion(emotion: str):
    """Thread-safe hook for BehaviourManager."""
    _global_emotion_ref["value"] = emotion.lower().strip()


if __name__ == "__main__":
    main()