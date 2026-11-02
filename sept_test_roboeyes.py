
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

# ── Constants ────────────────────────────────────────────────────────────────
SCREEN_W  = 640
SCREEN_H  = 240
FPS       = 60

BLACK = (0,   0,   0)
CYAN  = (0, 229, 255)

# ── IMX219 camera config (Waveshare 8MP on Jetson Nano) ──────────────────────
CAM_W   = 640
CAM_H   = 480
CAM_FPS = 60

# flip-method: 0=none 1=ccw90 2=180 3=cw90 4=h-flip 6=v-flip
# IMX219 is typically mounted upside-down → flip=2 (180 deg)
# If image appears mirrored after flip=2, try flip=0 or flip=4
CAM_FLIP = 2
DETECTION_FPS = 30

def _imx219_pipeline(w=CAM_W, h=CAM_H, fps=CAM_FPS, flip=CAM_FLIP):
    """GStreamer pipeline for IMX219 CSI camera on Jetson via nvarguscamerasrc.

    NOTE: This IMX219 module's sensor mode table caps the full 8MP mode
    (3280x2464) at 21fps -- requesting 60fps at that resolution causes
    Argus to throw "Frame Rate specified is greater than supported" and
    kill the capture session. We instead request the 1280x720 sensor
    mode (supports up to ~60fps), which comfortably covers CAM_FPS=30,
    then let nvvidconv downscale/flip to the final w x h we actually want.
    """
    return (
        f"nvarguscamerasrc sensor-id=0 ! "
        f"video/x-raw(memory:NVMM), width=1280, height=720, "
        f"format=NV12, framerate={fps}/1 ! "
        f"nvvidconv flip-method={flip} ! "
        f"video/x-raw, width={w}, height={h}, format=BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=BGR ! "
        f"appsink drop=1"
    )

def _v4l2_pipeline(device="/dev/video0", w=CAM_W, h=CAM_H, fps=CAM_FPS):
    """Fallback GStreamer pipeline via v4l2src."""
    return (
        f"v4l2src device={device} ! "
        f"video/x-raw, width={w}, height={h}, framerate={fps}/1 ! "
        f"videoconvert ! appsink drop=1"
    )

# How far (pixels) eyes can travel from centre
EYE_TRAVEL_X = 125
EYE_TRAVEL_Y = 0

# Dead-zone: fraction of half-frame where eyes don't move (avoids jitter)
DEAD_ZONE = 0.035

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
        self._start = time.time()
        self.CAM_W = 640
        self.CAM_H = 480

    def detect(self, frame):
        t     = time.time() - self._start
        cycle = t % 12.0                          # 12-second loop

        if cycle < 2.0 or cycle >= 10.0:          # 2s absent at start/end
            self.face_count = 0
            return []

        # 8-second sweep: sine from left to right and back
        progress = (cycle - 2.0) / 8.0            # 0 → 1
        norm_x   =  math.sin(progress * 2 * math.pi)   # -1 → +1
        norm_y   =  math.sin(progress * math.pi) * 0.25  # slight arc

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

        # Lerp speeds — LID smooth, POS fast for responsive tracking.
        # These are calibrated against _ref_dt_ms (one frame at FPS); _rate()
        # rescales them to whatever the actual frame time turns out to be,
        # so motion speed stays consistent even if the render loop hiccups.
        self.LERP_LID = 0.12
        self.LERP_POS = 0.42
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
        Called every frame by face tracker — bypasses the cardinal grid.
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
        # NOTE: no framerate argument here. The main loop's own clock.tick(FPS)
        # is what paces the app; calling self._clock.tick(self._fps) here too
        # used to make BOTH clocks sleep to hit 60fps independently each frame,
        # which roughly halved the real frame rate. tick() with no argument
        # just measures elapsed ms since the last call — no extra sleep.
        dt_ms = self._clock.tick()
        self._tick(dt_ms)

    def draw_eyes(self):
        self._tick()

    def _rate(self, factor, dt_ms):
        """Rescale a lerp factor (tuned for one frame at _ref_dt_ms) to the
        actual elapsed frame time, so easing speed doesn't change with fps."""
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
        # Clamp so a big stall (window dragged, OS hiccup) doesn't make the
        # eyes teleport/overshoot when things resume.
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

        # Blink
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

        # Lerp everything — rates are rescaled to the real dt (see _rate),
        # so the eyes glide at a constant perceived speed regardless of
        # whether the render loop is running at a steady or a jittery fps.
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


# ── Face → eye offset calculator ─────────────────────────────────────────────
def _normalize_center(cx, cy, cam_w, cam_h):
    """Face centre in pixels → normalised -1..+1 (0 = frame centre)."""
    nx = (cx - cam_w / 2.0) / (cam_w / 2.0)
    ny = (cy - cam_h / 2.0) / (cam_h / 2.0)
    return nx, ny


def face_to_offset(face, cam_w: int, cam_h: int):
    """
    Convert a FaceBox to (ox, oy) eye offset pixels (no hysteresis — a plain,
    stateless conversion). The live tracker uses `FaceTrackerThread`'s own
    stateful version (with center smoothing + dead-zone hysteresis) instead;
    this is kept as a simple, dependency-free utility.
    """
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
# Camera capture + detection + recognition are the slow, jittery parts of
# this whole pipeline (tens to hundreds of ms per frame, especially for
# InsightFace det+recog on a Jetson Nano). The old main loop did all of that
# INLINE, once per rendered frame — so eye smoothness was hostage to however
# fast (or slow, or stalled) the camera and models happened to be that frame.
#
# This thread does capture/detect/recognise in a loop at whatever pace the
# camera/models can sustain, and just writes the latest result into a small
# lock-protected snapshot. The render loop (main thread) never waits on it —
# it reads whatever's latest, lerps smoothly toward it every frame at a
# steady 60fps, so the eyes stay silky even when the camera feed is choppy.
#
# It also owns the cv2 debug window entirely (drawing + imshow + waitKey),
# so that GUI work never competes with pygame's render loop for CPU/GIL time
# on the main thread — that contention was the main cause of sluggish key
# response and stuttery rendering.
class FaceTrackerThread(threading.Thread):
    def __init__(self, cap, detector, recogniser, cam_w, cam_h,
                 recognition_interval=0.6, lost_face_grace = 0.35,
                 center_smooth_tau=0.0):
        super().__init__(daemon=True)
        self.cap = cap
        self.detector = detector
        self.recogniser = recogniser
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.recognition_interval = recognition_interval
        self.lost_face_grace = lost_face_grace  # consecutive misses before "face lost"

        # Time-constant (seconds) for smoothing the raw detected face centre.
        # This is dt-aware (uses actual elapsed time between detections), so
        # denoising strength doesn't change if the detector runs faster or
        # slower — unlike a fixed per-update alpha, which under-smooths at
        # low detection rates and over-smooths (and adds lag) at high ones.
        self.center_smooth_tau = center_smooth_tau

        # Keep the tracker responsive: detection is allowed to run independently
        # of the 60 FPS eye renderer. We always use the newest camera frame/result.
        self.detect_interval = 1.0 / 30.0
        self._last_detect_run = 0.0

        self.show_debug = False  # Debug OpenCV window is expensive; enable with D when needed

        self._lock = threading.Lock()
        self._running = True

        self._offset = (0.0, 0.0)
        self._smoothed_center = None      # (cx, cy) in pixels, or None
        self._last_detect_time = None
        # Per-axis dead-zone hysteresis state: once "active" (past the enter
        # threshold), stays active until it drops back below a *smaller*
        # exit threshold. Without this, a real face sitting right at the
        # dead-zone boundary makes tiny detector noise flip the target
        # offset on/off every frame — the exact "jitters with a real face
        # in front" symptom.
        self._dz_active_x = False
        self._dz_active_y = False

        self._face_present = False   # debounced value the main loop should act on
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

            # Face detection is the expensive operation. Do not queue work or
            # repeatedly process stale frames. The camera pipeline uses drop=1,
            # and this interval caps detector load while the eye UI keeps running
            # at 60 FPS on the main thread.
            now_t = time.time()
            if frame is not None and (now_t - self._last_detect_run) < self.detect_interval:
                time.sleep(0.001)
                continue
            self._last_detect_run = now_t

            faces = self.detector.detect(frame) if frame is not None else self.detector.detect(None)
            has_face_now = len(faces) > 0

            if has_face_now:
                self._miss_streak = 0
            else:
                self._miss_streak += 1

            # Debounce: a single dropped/blurry frame from a choppy camera
            # shouldn't snap the eyes back to centre or flip sleep/wake.
            debounced_present = has_face_now or self._miss_streak < self.lost_face_grace

            offset = None
            largest = None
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
                    alpha = (1.0 if self.center_smooth_tau <= 0 else 1.0 - math.exp(-dt / self.center_smooth_tau)) if dt > 0 else 1.0
                    px, py = self._smoothed_center
                    px += (cx - px) * alpha
                    py += (cy - py) * alpha
                    self._smoothed_center = (px, py)
                self._last_detect_time = now_t

                sx, sy = self._smoothed_center
                offset = self._center_to_offset(sx, sy)

                # Recognition runs on its own short-lived thread so a slow
                # recognise() call (can be hundreds of ms) never stalls this
                # detection loop — that stall was showing up as tracking
                # freezing/lagging every time recognition ran.
                is_large = getattr(largest, 'is_large_enough', True)
                if (is_large and not self._recog_busy
                        and (now_t - self._last_recog_time) >= self.recognition_interval):
                    self._last_recog_time = now_t
                    self._recog_busy = True
                    self._recognise_async(largest)
            else:
                # No face: let the smoothing filter "forget" so it doesn't
                # anchor to a stale position once a face reappears elsewhere.
                self._smoothed_center = None
                self._last_detect_time = None
                self._dz_active_x = False
                self._dz_active_y = False

            with self._lock:
                if offset is not None:
                    self._offset = offset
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
                # Stub/demo mode has no real camera to pace us on — avoid a
                # tight spin loop eating a whole CPU core for nothing.
                time.sleep(1 / 30)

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

    # ── Fullscreen support ───────────────────────────────────────────
    # Nothing below this draws any differently. "screen" stays the same
    # fixed-size surface every existing draw call already targets.
    # "display" is the real window/monitor surface. At the end of each
    # frame we scale "screen" onto "display" (letterboxed if fullscreen)
    # and flip that. Press F to toggle.
    fullscreen = False
    display = pygame.display.set_mode((CANVAS_W, CANVAS_H))
    pygame.display.set_caption("RoboEyes — Face Tracking")
    screen = pygame.Surface((CANVAS_W, CANVAS_H))

    eye_surf = pygame.Surface((SCREEN_W, SCREEN_H))
    eyes = RoboEyes(eye_surf)
    eyes.begin(SCREEN_W, SCREEN_H, FPS)

    # -- Camera: IMX219 CSI on Jetson Nano via GStreamer nvarguscamerasrc ------
    cap   = None
    cam_w = CAM_W
    cam_h = CAM_H

    if _HAS_CV2:
        # Try 1: nvarguscamerasrc (native Jetson CSI pipeline for IMX219)
        pipeline = _imx219_pipeline()
        print(f"[main] Trying IMX219 GStreamer pipeline ...")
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

        # ── FIX: cap.isOpened() can return True even when the underlying
        # Argus CaptureSession failed (common nvarguscamerasrc failure mode).
        # In that case cap.read() never returns a real frame. We now treat
        # a failed warmup read as "no camera" and release/null cap so the
        # rest of the script correctly falls back to the stub detector
        # instead of silently feeding detector.detect(None) forever.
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
                      "-- pipeline opened but produced no real frames "
                      "(likely an Argus 'Failed to create CaptureSession' failure "
                      "upstream). Falling back to demo mode.")
                cap.release()
                cap = None

        if cap is None:
            print("[main] No camera found -- running demo mode (stub sweeping face)")

    # ── Detector / recogniser ────────────────────────────────────────
    if _HAS_DETECTOR and cap:
        try:
            detector = FaceDetector(_config)

            # ── Patch: lower threshold so more faces are accepted ────
            # Your config has 0.5 which rejects borderline detections.
            # 0.35 catches side angles, partial faces, lower-light conditions.
            detector._conf_thresh = 0.35

            # ── Patch: ensure det_size matches config (640,640) ──────
            # Re-prepare with correct size if it wasn't set during init.
            if detector._app is not None:
                try:
                    detector._app.prepare(ctx_id=0, det_size=(320, 320))
                    print("[main] Detector re-prepared at (320,320) for low-latency tracking")
                except Exception:
                    pass

            recogniser = FaceRecogniser(_config, detector) if _HAS_RECOGNISER \
                         else _StubRecogniser()
            print(f"[main] InsightFace ready  conf_thresh={detector._conf_thresh} det_size=(320,320)")

        except Exception as e:
            import traceback
            print(f"[main] InsightFace load failed: {e}  → stubs")
            traceback.print_exc()
            detector   = _StubDetector()
            recogniser = _StubRecogniser()
    else:
        detector   = _StubDetector()
        recogniser = _StubRecogniser()
        cam_w, cam_h = CAM_W, CAM_H

    # ── Start background capture/detect/recognise thread ───────────────
    # See FaceTrackerThread's docstring above for why this is a thread.
    tracker = FaceTrackerThread(cap, detector, recogniser, cam_w, cam_h)
    tracker.start()

    # ── State ────────────────────────────────────────────────────────
    had_face      = False
    current_emotion = "neutral"
    last_emotion    = ""
    NAME_HOLD     = 4.0

    # Standby defaults — sleepy until a face shows up
    eyes.set_mood(TIRED)
    eyes.set_autoblinker(ON, 5, 2)
    eyes.set_idle_mode(ON, 4, 2)

    font   = pygame.font.SysFont("monospace", 13)
    font_b = pygame.font.SysFont("monospace", 13, bold=True)
    clock  = pygame.time.Clock()

    print("\nRunning — low-latency horizontal face tracking enabled.")
    print("Keys: 1=neutral 2=happy 3=curious 4=calm 5=confident 6=playful 7=warm 8=angry")
    print("      D=toggle debug camera window   F=toggle fullscreen   ESC=quit")
    print("\n[NOTE] Call  current_emotion = result.emotion  from BehaviourManager\n")

    running = True
    while running:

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
                    # Debug window now lives entirely on the tracker thread —
                    # this just flips the flag it reads each loop, and the
                    # thread handles opening/closing the cv2 window itself.
                    tracker.show_debug = not tracker.show_debug
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    if fullscreen:
                        display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    else:
                        display = pygame.display.set_mode((CANVAS_W, CANVAS_H))

        # ── Pull the latest tracking snapshot (non-blocking) ───────────
        # Capture/detect/recognise all happen on tracker's own thread at
        # whatever pace they can manage; we just read the latest result.
        state        = tracker.get_state()
        faces        = state['debug_faces']
        face_present = state['face_present']
        person_name  = state['person_name']
        name_timer   = state['name_ts']

        # ── Face appeared / lost ─────────────────────────────────────
        if face_present and not had_face:
            # Wake up
            eyes.suppress_idle(True)
            eyes.set_idle_mode(OFF)
            eyes.set_autoblinker(ON, 3, 1)
            eyes.blink()
            print("[face] Face detected — tracking")

        elif not face_present and had_face:
            # Sleep
            eyes.suppress_idle(False)
            eyes.set_offset(0.0, 0.0)          # drift back to centre
            eyes.set_mood(TIRED)
            eyes.set_idle_mode(ON, 4, 2)
            eyes.set_autoblinker(ON, 5, 2)
            current_emotion = "calm"
            print("[face] Face lost — standby")

        had_face = face_present

        # Debug camera window (bounding box + offset) is drawn and shown
        # entirely on the tracker thread now — see FaceTrackerThread._draw_debug.
        # Nothing to do here on the render thread.

        # ── Apply tracked offset to eyes ─────────────────────────────
        # *** THIS IS THE KEY CALL *** — offset was already computed (and
        # pre-smoothed) on the tracker thread; here we just hand it to the
        # eyes, which will glide toward it via their own frame-rate
        # independent lerp in eyes.update() below.
        if face_present:
            ox, oy = state['offset']
            eyes.set_offset(ox, oy)

        # ── Emotion → mood (only on change) ──────────────────────────
        if face_present and current_emotion != last_emotion:
            mood = EMOTION_TO_MOOD.get(current_emotion, DEFAULT)
            eyes.set_mood(mood)
            anim = EMOTION_TO_ANIM.get(current_emotion)
            if anim == "laugh":    eyes.anim_laugh()
            elif anim == "confused": eyes.anim_confused()
            last_emotion = current_emotion

        # ── Advance eye animation ─────────────────────────────────────
        eyes.update()

        # ── Render ───────────────────────────────────────────────────
        screen.fill((8, 8, 8))
        screen.blit(eye_surf, (0, 0))

        pygame.draw.line(screen, (28,28,28), (0, SCREEN_H), (SCREEN_W, SCREEN_H))
        sy = SCREEN_H + 8

        # Face count indicator
        fc_col = (0, 210, 80) if face_present else (60, 60, 60)
        screen.blit(font.render(f"faces: {len(faces)}", True, fc_col), (12, sy))

        # Eye offset debug
        screen.blit(font.render(
            f"offset  x:{eyes._toff_x:+.0f}  y:{eyes._toff_y:+.0f}",
            True, (50,50,70)), (12, sy+18))

        # Recognised name
        if person_name and (time.time() - name_timer < NAME_HOLD):
            t = font_b.render(f"Hello, {person_name}!", True, CYAN)
            screen.blit(t, (SCREEN_W//2 - t.get_width()//2, sy))

        # Emotion
        em_txt = font.render(f"emotion: {current_emotion}", True, (100,100,100))
        screen.blit(em_txt, (SCREEN_W - em_txt.get_width() - 12, sy))

        # Hint
        screen.blit(font.render("1-8: emotion   F: fullscreen   ESC: quit", True, (35,35,35)),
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
# Call this from BehaviourManager after IntentRouter returns:
#
#   from roboeyes_face import eyes_set_emotion
#   result = router.route(text)
#   eyes_set_emotion(result.emotion)
#
_global_emotion_ref = {"value": "neutral"}

def eyes_set_emotion(emotion: str):
    """
    Thread-safe hook for BehaviourManager.
    Set this before or during the main loop; main loop reads it each frame.
    """
    _global_emotion_ref["value"] = emotion.lower().strip()


if __name__ == "__main__":
    main()






#-----------------------------------NEW CODE------------------------------------









# from __future__ import annotations

# import math
# import random
# import time
# import threading
# from typing import Optional

# import pygame
# import numpy as np

# # ── Try importing robot modules (falls back to stubs automatically) ──────────
# try:
#     import config as _config
# except ImportError:
#     _config = None

# try:
#     from vision.face_detect import FaceDetector, FaceBox
#     _HAS_DETECTOR = True
# except ImportError:
#     _HAS_DETECTOR = False
#     print("[roboeyes] vision.face_detect not found — using stub detector")

# try:
#     from vision.face_recognition import FaceRecogniser, RecognitionResult
#     _HAS_RECOGNISER = True
# except ImportError:
#     _HAS_RECOGNISER = False
#     print("[roboeyes] vision.face_recognition not found — using stub recogniser")

# try:
#     import cv2
#     _HAS_CV2 = True
# except ImportError:
#     _HAS_CV2 = False
#     print("[roboeyes] OpenCV not found — running demo mode (no camera)")

# # ── Constants ────────────────────────────────────────────────────────────────
# SCREEN_W  = 640
# SCREEN_H  = 240
# FPS       = 60

# BLACK = (0,   0,   0)
# CYAN  = (0, 229, 255)

# # ── IMX219 camera config (Waveshare 8MP on Jetson Nano) ──────────────────────
# CAM_W   = 640
# CAM_H   = 480
# CAM_FPS = 60

# # flip-method: 0=none 1=ccw90 2=180 3=cw90 4=h-flip 6=v-flip
# # IMX219 is typically mounted upside-down → flip=2 (180 deg)
# # If image appears mirrored after flip=2, try flip=0 or flip=4
# CAM_FLIP = 2

# def _imx219_pipeline(w=CAM_W, h=CAM_H, fps=CAM_FPS, flip=CAM_FLIP):
#     """GStreamer pipeline for IMX219 CSI camera on Jetson via nvarguscamerasrc.

#     NOTE: This IMX219 module's sensor mode table caps the full 8MP mode
#     (3280x2464) at 21fps -- requesting 30fps at that resolution causes
#     Argus to throw "Frame Rate specified is greater than supported" and
#     kill the capture session. We instead request the 1280x720 sensor
#     mode (supports up to ~60fps), which comfortably covers CAM_FPS=30,
#     then let nvvidconv downscale/flip to the final w x h we actually want.
#     """
#     return (
#         f"nvarguscamerasrc sensor-id=0 ! "
#         f"video/x-raw(memory:NVMM), width=1280, height=720, "
#         f"format=NV12, framerate={fps}/1 ! "
#         f"nvvidconv flip-method={flip} ! "
#         f"video/x-raw, width={w}, height={h}, format=BGRx ! "
#         f"videoconvert ! "
#         f"video/x-raw, format=BGR ! "
#         f"appsink drop=1"
#     )

# def _v4l2_pipeline(device="/dev/video0", w=CAM_W, h=CAM_H, fps=CAM_FPS):
#     """Fallback GStreamer pipeline via v4l2src."""
#     return (
#         f"v4l2src device={device} ! "
#         f"video/x-raw, width={w}, height={h}, framerate={fps}/1 ! "
#         f"videoconvert ! appsink drop=1"
#     )

# # How far (pixels) eyes can travel from centre
# EYE_TRAVEL_X = 55
# EYE_TRAVEL_Y = 28

# # Dead-zone: fraction of half-frame where eyes don't move (avoids jitter)
# DEAD_ZONE = 0.10

# # Emotion → RoboEyes mood
# EMOTION_TO_MOOD = {
#     "happy":     "HAPPY",
#     "playful":   "HAPPY",
#     "warm":      "HAPPY",
#     "confident": "DEFAULT",
#     "curious":   "DEFAULT",
#     "calm":      "TIRED",
#     "neutral":   "DEFAULT",
#     "angry":     "ANGRY",
#     "tired":     "TIRED",
# }

# EMOTION_TO_ANIM = {
#     "happy":   "laugh",
#     "playful": "laugh",
#     "curious": "confused",
# }

# # ── Stubs ────────────────────────────────────────────────────────────────────
# class _StubFaceBox:
#     def __init__(self, x, y, w, h):
#         self.x = x; self.y = y; self.w = w; self.h = h
#         self.confidence = 0.99
#         normed = np.random.randn(512).astype(np.float32)
#         self.normed_embedding = normed / np.linalg.norm(normed)
#         self.is_large_enough = True

# class _StubDetector:
#     """
#     No camera needed. Simulates a face sweeping left ↔ right so you
#     can verify eye tracking visually before plugging in real hardware.
#     Face is absent for 2s, then sweeps for 8s, then absent 2s, repeat.
#     """
#     def __init__(self):
#         self.face_count = 0
#         self._start = time.time()
#         self.CAM_W = 640
#         self.CAM_H = 480

#     def detect(self, frame):
#         t     = time.time() - self._start
#         cycle = t % 12.0                          # 12-second loop

#         if cycle < 2.0 or cycle >= 10.0:          # 2s absent at start/end
#             self.face_count = 0
#             return []

#         # 8-second sweep: sine from left to right and back
#         progress = (cycle - 2.0) / 8.0            # 0 → 1
#         norm_x   =  math.sin(progress * 2 * math.pi)   # -1 → +1
#         norm_y   =  math.sin(progress * math.pi) * 0.25  # slight arc

#         w, h   = 120, 120
#         cx_px  = int((norm_x * 0.65 + 1.0) / 2.0 * self.CAM_W)
#         cy_px  = int((norm_y * 0.40 + 1.0) / 2.0 * self.CAM_H)
#         x      = cx_px - w // 2
#         y      = cy_px - h // 2

#         self.face_count = 1
#         return [_StubFaceBox(x, y, w, h)]

#     def release(self): pass

# class _StubRecognitionResult:
#     name = "Parth"; confidence = 0.91; is_known = True

# class _StubRecogniser:
#     def identify(self, face_box): return _StubRecognitionResult()
#     def reload(self): pass


# # ── RoboEyes ─────────────────────────────────────────────────────────────────
# DEFAULT="DEFAULT"; HAPPY="HAPPY"; TIRED="TIRED"; ANGRY="ANGRY"
# N="N"; NE="NE"; E="E"; SE="SE"; S="S"; SW="SW"; W="W"; NW="NW"
# ON=True; OFF=False

# class RoboEyes:
#     def __init__(self, surface: pygame.Surface):
#         self._surf = surface
#         self._w = surface.get_width()
#         self._h = surface.get_height()
#         self._clock = pygame.time.Clock()
#         self._fps   = FPS

#         self.eye_l_width   = 110
#         self.eye_l_height  = 140
#         self.eye_l_radius  = 30
#         self.eye_r_width   = 110
#         self.eye_r_height  = 140
#         self.eye_r_radius  = 30
#         self.space_between = 40

#         # Current animated values (lerped each frame toward targets)
#         self._l_top = 0.0;  self._l_bot = 0.0
#         self._r_top = 0.0;  self._r_bot = 0.0
#         self._tl_top= 0.0;  self._tl_bot= 0.0
#         self._tr_top= 0.0;  self._tr_bot= 0.0

#         self._angry_cur = 0.0; self._angry_tgt = 0.0

#         # ── Eye position offset (THIS is what tracking writes to) ────
#         self._off_x  = 0.0;  self._off_y  = 0.0   # current (lerped)
#         self._toff_x = 0.0;  self._toff_y = 0.0   # target  (set externally)

#         self._mood = DEFAULT

#         self._blink_state = "open"
#         self._blink_lid   = 0.0
#         self._blink_left  = True
#         self._blink_right = True

#         self._laugh_active = False; self._laugh_y = 0.0
#         self._laugh_dir    = 1;    self._laugh_count = 0

#         self._conf_active  = False; self._conf_x = 0.0
#         self._conf_dir     = 1;    self._conf_count = 0

#         self._autoblink          = False
#         self._autoblink_timer    = time.time()
#         self._autoblink_next     = 3.0
#         self._autoblink_interval = 3.0
#         self._autoblink_variation= 2.0

#         self._idle           = False
#         self._idle_suppressed= False   # locked True while face tracking
#         self._idle_timer     = time.time()
#         self._idle_next      = 3.5
#         self._idle_interval  = 3.5
#         self._idle_variation = 2.0

#         # Lerp speeds — LID smooth, POS fast for responsive tracking.
#         # These are calibrated against _ref_dt_ms (one frame at FPS); _rate()
#         # rescales them to whatever the actual frame time turns out to be,
#         # so motion speed stays consistent even if the render loop hiccups.
#         self.LERP_LID = 0.12
#         self.LERP_POS = 0.55
#         self._ref_dt_ms = 1000.0 / FPS

#         self._moods = {
#             DEFAULT: dict(top=0.00, bot=0.00, angry=False),
#             HAPPY:   dict(top=0.00, bot=0.28, angry=False),
#             TIRED:   dict(top=0.42, bot=0.00, angry=False),
#             ANGRY:   dict(top=0.00, bot=0.00, angry=True ),
#         }
#         self._build_positions()

#     def begin(self, w, h, fps=60):
#         self._w=w; self._h=h; self._fps=fps
#         self._build_positions()

#     def _build_positions(self):
#         max_x = self._w//2 - self.eye_l_width - self.space_between//2 - 20
#         max_y = self._h//2 - self.eye_l_height//2 - 16
#         hx = max_x // 2
#         self._positions = {
#             DEFAULT:(0,0), N:(0,-max_y), S:(0,max_y),
#             W:(-hx,0), E:(hx,0),
#             NW:(-hx,-max_y), NE:(hx,-max_y),
#             SW:(-hx,max_y),  SE:(hx,max_y),
#         }

#     # ── Public API ───────────────────────────────────────────────────
#     def set_mood(self, mood):
#         self._mood = mood
#         self._apply_mood()

#     def set_position(self, direction):
#         """Snap to one of 9 cardinal positions. Used by idle mode."""
#         pos = self._positions.get(direction, (0, 0))
#         self._toff_x, self._toff_y = float(pos[0]), float(pos[1])

#     def set_offset(self, ox: float, oy: float):
#         """
#         Directly set the eye target offset in pixels.
#         Called every frame by face tracker — bypasses the cardinal grid.
#         ox > 0 → eyes look RIGHT   ox < 0 → eyes look LEFT
#         oy > 0 → eyes look DOWN    oy < 0 → eyes look UP
#         """
#         self._toff_x = ox
#         self._toff_y = oy

#     def suppress_idle(self, active: bool):
#         """Freeze idle wandering while face tracking is in control."""
#         self._idle_suppressed = active

#     def blink(self, left=True, right=True):
#         if self._blink_state != "open": return
#         self._blink_state = "closing"; self._blink_lid = 0.0
#         self._blink_left = left; self._blink_right = right

#     def anim_laugh(self):
#         if self._laugh_active or self._conf_active: return
#         self._laugh_active=True; self._laugh_y=0.0
#         self._laugh_dir=1; self._laugh_count=0

#     def anim_confused(self):
#         if self._conf_active or self._laugh_active: return
#         self._conf_active=True; self._conf_x=0.0
#         self._conf_dir=1; self._conf_count=0

#     def set_autoblinker(self, active, interval=3.0, variation=2.0):
#         self._autoblink = active
#         self._autoblink_interval = interval; self._autoblink_variation = variation
#         self._autoblink_timer = time.time()
#         self._autoblink_next  = interval + random.random() * variation

#     def set_idle_mode(self, active, interval=3.5, variation=2.0):
#         self._idle = active
#         self._idle_interval = interval; self._idle_variation = variation
#         self._idle_timer = time.time()
#         self._idle_next  = interval + random.random() * variation
#         if not active:
#             self._toff_x = 0.0; self._toff_y = 0.0

#     def open(self):  self._tl_top=self._tr_top=0.0; self._apply_mood()
#     def close(self): self._tl_top=self._tr_top=1.0

#     def update(self):
#         # NOTE: no framerate argument here. The main loop's own clock.tick(FPS)
#         # is what paces the app; calling self._clock.tick(self._fps) here too
#         # used to make BOTH clocks sleep to hit 60fps independently each frame,
#         # which roughly halved the real frame rate. tick() with no argument
#         # just measures elapsed ms since the last call — no extra sleep.
#         dt_ms = self._clock.tick()
#         self._tick(dt_ms)

#     def draw_eyes(self):
#         self._tick()

#     def _rate(self, factor, dt_ms):
#         """Rescale a lerp factor (tuned for one frame at _ref_dt_ms) to the
#         actual elapsed frame time, so easing speed doesn't change with fps."""
#         if dt_ms <= 0:
#             return factor
#         ratio = dt_ms / self._ref_dt_ms
#         return 1.0 - (1.0 - factor) ** ratio

#     def _step(self, base, dt_ms):
#         """Rescale a per-frame additive increment the same way."""
#         return base * (dt_ms / self._ref_dt_ms)

#     # ── Internal tick ────────────────────────────────────────────────
#     def _tick(self, dt_ms=None):
#         if dt_ms is None:
#             dt_ms = self._ref_dt_ms
#         # Clamp so a big stall (window dragged, OS hiccup) doesn't make the
#         # eyes teleport/overshoot when things resume.
#         dt_ms = max(1.0, min(dt_ms, 250.0))
#         now = time.time()

#         # Auto-blink
#         if self._autoblink and self._blink_state == "open":
#             if now - self._autoblink_timer >= self._autoblink_next:
#                 self.blink()
#                 self._autoblink_timer = now
#                 self._autoblink_next  = (self._autoblink_interval
#                                          + random.random() * self._autoblink_variation)

#         # Idle wandering — only when not suppressed by face tracking
#         if self._idle and not self._idle_suppressed and \
#            not self._laugh_active and not self._conf_active:
#             if now - self._idle_timer >= self._idle_next:
#                 dirs = [DEFAULT,N,NE,E,SE,S,SW,W,NW]
#                 self.set_position(random.choice(dirs))
#                 self._idle_timer = now
#                 self._idle_next  = (self._idle_interval
#                                     + random.random() * self._idle_variation)

#         # Blink
#         self._update_blink(dt_ms)

#         # Laugh jitter
#         jx = 0.0; jy = 0.0
#         if self._laugh_active:
#             self._laugh_y += self._step(self._laugh_dir * 5, dt_ms)
#             if abs(self._laugh_y) >= 14:
#                 self._laugh_dir *= -1; self._laugh_count += 1
#             if self._laugh_count >= 8:
#                 self._laugh_active=False; self._laugh_y=0.0
#             jy = self._laugh_y

#         # Confused jitter
#         if self._conf_active:
#             self._conf_x += self._step(self._conf_dir * 6, dt_ms)
#             if abs(self._conf_x) >= 18:
#                 self._conf_dir *= -1; self._conf_count += 1
#             if self._conf_count >= 8:
#                 self._conf_active=False; self._conf_x=0.0
#             jx = self._conf_x

#         # Lerp everything — rates are rescaled to the real dt (see _rate),
#         # so the eyes glide at a constant perceived speed regardless of
#         # whether the render loop is running at a steady or a jittery fps.
#         lid_f = self._rate(self.LERP_LID, dt_ms)
#         pos_f = self._rate(self.LERP_POS, dt_ms)
#         self._l_top     = self._lerp(self._l_top,     self._tl_top,  lid_f)
#         self._l_bot     = self._lerp(self._l_bot,     self._tl_bot,  lid_f)
#         self._r_top     = self._lerp(self._r_top,     self._tr_top,  lid_f)
#         self._r_bot     = self._lerp(self._r_bot,     self._tr_bot,  lid_f)
#         self._angry_cur = self._lerp(self._angry_cur, self._angry_tgt, lid_f)
#         self._off_x     = self._lerp(self._off_x,     self._toff_x,  pos_f)
#         self._off_y     = self._lerp(self._off_y,     self._toff_y,  pos_f)

#         self._draw(jx, jy)

#     def _update_blink(self, dt_ms):
#         step_close = self._step(0.15, dt_ms)
#         step_open  = self._step(0.12, dt_ms)
#         if self._blink_state == "closing":
#             self._blink_lid = min(self._blink_lid + step_close, 1.0)
#             if self._blink_left:  self._tl_top = self._blink_lid
#             if self._blink_right: self._tr_top = self._blink_lid
#             if self._blink_lid >= 1.0: self._blink_state = "opening"
#         elif self._blink_state == "opening":
#             self._blink_lid = max(self._blink_lid - step_open, 0.0)
#             if self._blink_left:  self._tl_top = self._blink_lid
#             if self._blink_right: self._tr_top = self._blink_lid
#             if self._blink_lid <= 0.0:
#                 self._blink_state = "open"; self._apply_mood()

#     def _apply_mood(self):
#         m = self._moods.get(self._mood, self._moods[DEFAULT])
#         if self._blink_state == "open":
#             self._tl_top = m['top']; self._tr_top = m['top']
#         self._tl_bot = m['bot']; self._tr_bot = m['bot']
#         self._angry_tgt = 1.0 if m['angry'] else 0.0

#     def _draw(self, jx, jy):
#         s = self._surf; s.fill(BLACK)
#         cx = self._w // 2; cy = self._h // 2
#         gap = self.eye_l_width + self.space_between
#         ox = int(self._off_x) + int(jx)
#         oy = int(self._off_y) + int(jy)
#         lx = cx - gap // 2 + ox
#         rx = cx + gap // 2 + ox
#         ey = cy + oy
#         m = self._moods.get(self._mood, self._moods[DEFAULT])
#         self._draw_eye(s, lx, ey, self.eye_l_width, self.eye_l_height,
#                        self.eye_l_radius, self._l_top, self._l_bot, m['angry'], 'L')
#         self._draw_eye(s, rx, ey, self.eye_r_width, self.eye_r_height,
#                        self.eye_r_radius, self._r_top, self._r_bot, m['angry'], 'R')

#     def _draw_eye(self, surf, cx, cy, w, h, r, top_lid, bot_lid, angry, side):
#         x = cx - w // 2; y = cy - h // 2
#         eye = pygame.Surface((w, h), pygame.SRCALPHA)
#         self._fill_rrect(eye, CYAN, 0, 0, w, h, r)
#         if top_lid > 0.005:
#             pygame.draw.rect(eye, BLACK, (0, 0, w, int(h * top_lid)))
#         if bot_lid > 0.005:
#             cut = int(h * bot_lid)
#             pts = [(int(i/30*w), h - cut + int(cut*1.6*math.sin(i/30*math.pi)))
#                    for i in range(31)]
#             pts += [(w+1, h+1), (-1, h+1)]
#             pygame.draw.polygon(eye, BLACK, pts)
#         if angry and self._angry_cur > 0.01:
#             a = self._angry_cur
#             th = int(h*0.52*a); tw = int(w*0.65*a)
#             pts = [(w,0),(w-tw,0),(w,th)] if side=='L' else [(0,0),(tw,0),(0,th)]
#             pygame.draw.polygon(eye, BLACK, pts)
#         surf.blit(eye, (x, y))

#     @staticmethod
#     def _fill_rrect(surf, color, x, y, w, h, r):
#         r = min(r, w//2, h//2)
#         pygame.draw.rect(surf, color, (x+r, y, w-2*r, h))
#         pygame.draw.rect(surf, color, (x, y+r, w, h-2*r))
#         for cx2, cy2 in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
#             pygame.draw.circle(surf, color, (cx2, cy2), r)

#     @staticmethod
#     def _lerp(a, b, t): return a + (b - a) * t


# # ── Face → eye offset calculator ─────────────────────────────────────────────
# def _normalize_center(cx, cy, cam_w, cam_h):
#     """Face centre in pixels → normalised -1..+1 (0 = frame centre)."""
#     nx = (cx - cam_w / 2.0) / (cam_w / 2.0)
#     ny = (cy - cam_h / 2.0) / (cam_h / 2.0)
#     return nx, ny


# def face_to_offset(face, cam_w: int, cam_h: int):
#     """
#     Convert a FaceBox to (ox, oy) eye offset pixels (no hysteresis — a plain,
#     stateless conversion). The live tracker uses `FaceTrackerThread`'s own
#     stateful version (with center smoothing + dead-zone hysteresis) instead;
#     this is kept as a simple, dependency-free utility.
#     """
#     fc_x = face.x + face.w / 2.0
#     fc_y = face.y + face.h / 2.0
#     nx, ny = _normalize_center(fc_x, fc_y, cam_w, cam_h)

#     def dz(v):
#         if abs(v) < DEAD_ZONE:
#             return 0.0
#         sign = 1.0 if v > 0 else -1.0
#         return sign * (abs(v) - DEAD_ZONE) / (1.0 - DEAD_ZONE)

#     nx = max(-1.0, min(1.0, dz(nx)))
#     ny = max(-1.0, min(1.0, dz(ny)))
#     return nx * EYE_TRAVEL_X, ny * EYE_TRAVEL_Y


# # ── Background face-tracking thread ─────────────────────────────────────────
# # Camera capture + detection + recognition are the slow, jittery parts of
# # this whole pipeline (tens to hundreds of ms per frame, especially for
# # InsightFace det+recog on a Jetson Nano). The old main loop did all of that
# # INLINE, once per rendered frame — so eye smoothness was hostage to however
# # fast (or slow, or stalled) the camera and models happened to be that frame.
# #
# # This thread does capture/detect/recognise in a loop at whatever pace the
# # camera/models can sustain, and just writes the latest result into a small
# # lock-protected snapshot. The render loop (main thread) never waits on it —
# # it reads whatever's latest, lerps smoothly toward it every frame at a
# # steady 60fps, so the eyes stay silky even when the camera feed is choppy.
# #
# # It also owns the cv2 debug window entirely (drawing + imshow + waitKey),
# # so that GUI work never competes with pygame's render loop for CPU/GIL time
# # on the main thread — that contention was the main cause of sluggish key
# # response and stuttery rendering.
# class FaceTrackerThread(threading.Thread):
#     def __init__(self, cap, detector, recogniser, cam_w, cam_h,
#                  recognition_interval=0.6, lost_face_grace=6,
#                  center_smooth_tau=0.0):
#         super().__init__(daemon=True)
#         self.cap = cap
#         self.detector = detector
#         self.recogniser = recogniser
#         self.cam_w = cam_w
#         self.cam_h = cam_h
#         self.recognition_interval = recognition_interval
#         self.lost_face_grace = lost_face_grace  # consecutive misses before "face lost"

#         # Time-constant (seconds) for smoothing the raw detected face centre.
#         # This is dt-aware (uses actual elapsed time between detections), so
#         # denoising strength doesn't change if the detector runs faster or
#         # slower — unlike a fixed per-update alpha, which under-smooths at
#         # low detection rates and over-smooths (and adds lag) at high ones.
#         self.center_smooth_tau = center_smooth_tau

#         # Keep the tracker responsive: detection is allowed to run independently
#         # of the 60 FPS eye renderer. We always use the newest camera frame/result.
#         self.detect_interval = 1.0 / 30.0
#         self._last_detect_run = 0.0

#         self.show_debug = False  # Debug OpenCV window is expensive; enable with D when needed

#         self._lock = threading.Lock()
#         self._running = True

#         self._offset = (0.0, 0.0)
#         self._smoothed_center = None      # (cx, cy) in pixels, or None
#         self._last_detect_time = None
#         # Per-axis dead-zone hysteresis state: once "active" (past the enter
#         # threshold), stays active until it drops back below a *smaller*
#         # exit threshold. Without this, a real face sitting right at the
#         # dead-zone boundary makes tiny detector noise flip the target
#         # offset on/off every frame — the exact "jitters with a real face
#         # in front" symptom.
#         self._dz_active_x = False
#         self._dz_active_y = False

#         self._face_present = False   # debounced value the main loop should act on
#         self._raw_face_count = 0
#         self._miss_streak = 0

#         self._person_name = None
#         self._name_ts = 0.0
#         self._last_recog_time = 0.0
#         self._recog_busy = False

#         self._debug_frame = None
#         self._debug_faces = []
#         self._last_show_debug = True

#     def stop(self):
#         self._running = False

#     # ── Dead-zone with hysteresis (per axis) ───────────────────────────
#     def _deadzone_axis(self, v, active_prev):
#         enter = DEAD_ZONE
#         exit_ = DEAD_ZONE * 0.5
#         thresh = exit_ if active_prev else enter
#         if abs(v) < thresh:
#             return 0.0, False
#         sign = 1.0 if v > 0 else -1.0
#         return sign * (abs(v) - thresh) / (1.0 - thresh), True

#     def _center_to_offset(self, cx, cy):
#         nx, ny = _normalize_center(cx, cy, self.cam_w, self.cam_h)
#         nx, self._dz_active_x = self._deadzone_axis(nx, self._dz_active_x)
#         ny, self._dz_active_y = self._deadzone_axis(ny, self._dz_active_y)
#         nx = max(-1.0, min(1.0, nx))
#         ny = max(-1.0, min(1.0, ny))
#         return nx * EYE_TRAVEL_X, ny * EYE_TRAVEL_Y

#     # ── Non-blocking recognition ────────────────────────────────────────
#     def _recognise_async(self, face_box):
#         def worker():
#             try:
#                 result = self.recogniser.identify(face_box)
#                 if result.is_known:
#                     with self._lock:
#                         self._person_name = result.name
#                         self._name_ts = time.time()
#             except Exception:
#                 pass
#             finally:
#                 self._recog_busy = False
#         threading.Thread(target=worker, daemon=True).start()

#     def run(self):
#         while self._running:
#             frame = None
#             if self.cap is not None and self.cap.isOpened():
#                 ret, frame = self.cap.read()
#                 if not ret:
#                     frame = None

#             # Face detection is the expensive operation. Do not queue work or
#             # repeatedly process stale frames. The camera pipeline uses drop=1,
#             # and this interval caps detector load while the eye UI keeps running
#             # at 60 FPS on the main thread.
#             now_t = time.time()
#             if frame is not None and (now_t - self._last_detect_run) < self.detect_interval:
#                 time.sleep(0.001)
#                 continue
#             self._last_detect_run = now_t

#             faces = self.detector.detect(frame) if frame is not None else self.detector.detect(None)
#             has_face_now = len(faces) > 0

#             if has_face_now:
#                 self._miss_streak = 0
#             else:
#                 self._miss_streak += 1

#             # Debounce: a single dropped/blurry frame from a choppy camera
#             # shouldn't snap the eyes back to centre or flip sleep/wake.
#             debounced_present = has_face_now or self._miss_streak < self.lost_face_grace

#             offset = None
#             largest = None
#             if has_face_now:
#                 largest = max(faces, key=lambda f: f.w * f.h)
#                 cx = largest.x + largest.w / 2.0
#                 cy = largest.y + largest.h / 2.0

#                 now_t = time.time()
#                 if self._smoothed_center is None:
#                     self._smoothed_center = (cx, cy)
#                 else:
#                     dt = now_t - (self._last_detect_time or now_t)
#                     dt = max(0.0, min(dt, 0.5))
#                     alpha = (1.0 if self.center_smooth_tau <= 0 else 1.0 - math.exp(-dt / self.center_smooth_tau)) if dt > 0 else 1.0
#                     px, py = self._smoothed_center
#                     px += (cx - px) * alpha
#                     py += (cy - py) * alpha
#                     self._smoothed_center = (px, py)
#                 self._last_detect_time = now_t

#                 sx, sy = self._smoothed_center
#                 offset = self._center_to_offset(sx, sy)

#                 # Recognition runs on its own short-lived thread so a slow
#                 # recognise() call (can be hundreds of ms) never stalls this
#                 # detection loop — that stall was showing up as tracking
#                 # freezing/lagging every time recognition ran.
#                 is_large = getattr(largest, 'is_large_enough', True)
#                 if (is_large and not self._recog_busy
#                         and (now_t - self._last_recog_time) >= self.recognition_interval):
#                     self._last_recog_time = now_t
#                     self._recog_busy = True
#                     self._recognise_async(largest)
#             else:
#                 # No face: let the smoothing filter "forget" so it doesn't
#                 # anchor to a stale position once a face reappears elsewhere.
#                 self._smoothed_center = None
#                 self._last_detect_time = None
#                 self._dz_active_x = False
#                 self._dz_active_y = False

#             with self._lock:
#                 if offset is not None:
#                     self._offset = offset
#                 self._face_present = debounced_present
#                 self._raw_face_count = len(faces)
#                 self._debug_frame = frame
#                 self._debug_faces = faces

#             # ── Debug window lives here, not on the render thread ───────
#             if _HAS_CV2:
#                 if self.show_debug and frame is not None:
#                     self._draw_debug(frame, faces)
#                 elif not self.show_debug and self._last_show_debug:
#                     cv2.destroyAllWindows()
#                 self._last_show_debug = self.show_debug

#             if self.cap is None:
#                 # Stub/demo mode has no real camera to pace us on — avoid a
#                 # tight spin loop eating a whole CPU core for nothing.
#                 time.sleep(1 / 30)

#     def _draw_debug(self, frame, faces):
#         dbg = frame.copy()
#         for f in faces:
#             cv2.rectangle(dbg, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 80), 2)
#             cx_f = f.x + f.w // 2
#             cy_f = f.y + f.h // 2
#             cv2.circle(dbg, (cx_f, cy_f), 5, (0, 229, 255), -1)
#             cv2.putText(dbg, f"{getattr(f,'confidence',0):.2f}",
#                         (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX,
#                         0.55, (0, 255, 80), 1)

#         cv2.line(dbg, (self.cam_w//2 - 15, self.cam_h//2),
#                       (self.cam_w//2 + 15, self.cam_h//2), (60,60,60), 1)
#         cv2.line(dbg, (self.cam_w//2, self.cam_h//2 - 15),
#                       (self.cam_w//2, self.cam_h//2 + 15), (60,60,60), 1)

#         ox_now, oy_now = self._offset
#         cv2.putText(dbg,
#                     f"eye offset  x:{ox_now:+.0f}  y:{oy_now:+.0f}  "
#                     f"faces:{len(faces)}",
#                     (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
#                     0.55, (0, 229, 255), 1)
#         cv2.imshow("RoboEyes — Camera Debug  (D to hide)", dbg)
#         cv2.waitKey(1)

#     def get_state(self):
#         """Thread-safe snapshot of the latest tracking results."""
#         with self._lock:
#             return dict(
#                 offset=self._offset,
#                 face_present=self._face_present,
#                 raw_face_count=self._raw_face_count,
#                 person_name=self._person_name,
#                 name_ts=self._name_ts,
#                 debug_frame=self._debug_frame,
#                 debug_faces=self._debug_faces,
#             )


# # ── Main ─────────────────────────────────────────────────────────────────────
# def main():
#     pygame.init()
#     INFO_H = 56
#     CANVAS_W, CANVAS_H = SCREEN_W, SCREEN_H + INFO_H

#     # ── Fullscreen support ───────────────────────────────────────────
#     # Nothing below this draws any differently. "screen" stays the same
#     # fixed-size surface every existing draw call already targets.
#     # "display" is the real window/monitor surface. At the end of each
#     # frame we scale "screen" onto "display" (letterboxed if fullscreen)
#     # and flip that. Press F to toggle.
#     fullscreen = False
#     display = pygame.display.set_mode((CANVAS_W, CANVAS_H))
#     pygame.display.set_caption("RoboEyes — Face Tracking")
#     screen = pygame.Surface((CANVAS_W, CANVAS_H))

#     eye_surf = pygame.Surface((SCREEN_W, SCREEN_H))
#     eyes = RoboEyes(eye_surf)
#     eyes.begin(SCREEN_W, SCREEN_H, FPS)

#     # -- Camera: IMX219 CSI on Jetson Nano via GStreamer nvarguscamerasrc ------
#     cap   = None
#     cam_w = CAM_W
#     cam_h = CAM_H

#     if _HAS_CV2:
#         # Try 1: nvarguscamerasrc (native Jetson CSI pipeline for IMX219)
#         pipeline = _imx219_pipeline()
#         print(f"[main] Trying IMX219 GStreamer pipeline ...")
#         print(f"       {pipeline}")
#         cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

#         if not cap.isOpened():
#             print("[main] nvarguscamerasrc failed -> trying v4l2src /dev/video0")
#             cap.release()
#             cap = cv2.VideoCapture(
#                 _v4l2_pipeline("/dev/video0"), cv2.CAP_GSTREAMER)

#         if not cap.isOpened():
#             print("[main] GStreamer v4l2 failed -> trying cv2.VideoCapture(0)")
#             cap.release()
#             cap = cv2.VideoCapture(0)

#         # ── FIX: cap.isOpened() can return True even when the underlying
#         # Argus CaptureSession failed (common nvarguscamerasrc failure mode).
#         # In that case cap.read() never returns a real frame. We now treat
#         # a failed warmup read as "no camera" and release/null cap so the
#         # rest of the script correctly falls back to the stub detector
#         # instead of silently feeding detector.detect(None) forever.
#         if cap.isOpened():
#             print("[main] Camera opened -- warming up (discarding 15 frames) ...")
#             for _ in range(15):
#                 cap.read()
#             ret, test = cap.read()
#             if ret and test is not None:
#                 cam_h, cam_w = test.shape[:2]
#                 g = float(test[:,:,1].mean())
#                 b = float(test[:,:,0].mean())
#                 r = float(test[:,:,2].mean())
#                 bright = float(test.mean())
#                 print(f"[main] Camera ready  {cam_w}x{cam_h}  "
#                       f"brightness={bright:.0f}  R={r:.0f} G={g:.0f} B={b:.0f}")
#                 if bright < 5:
#                     print("[main] WARNING: very dark frame -- check lens / IR-CUT filter")
#                 if g > r * 2 and g > b * 2:
#                     print("[main] WARNING: still green -- try CAM_FLIP=0 or CAM_FLIP=4")
#             else:
#                 print("[main] WARNING: cap.read() returned no frame after warmup "
#                       "-- pipeline opened but produced no real frames "
#                       "(likely an Argus 'Failed to create CaptureSession' failure "
#                       "upstream). Falling back to demo mode.")
#                 cap.release()
#                 cap = None

#         if cap is None:
#             print("[main] No camera found -- running demo mode (stub sweeping face)")

#     # ── Detector / recogniser ────────────────────────────────────────
#     if _HAS_DETECTOR and cap:
#         try:
#             detector = FaceDetector(_config)

#             # ── Patch: lower threshold so more faces are accepted ────
#             # Your config has 0.5 which rejects borderline detections.
#             # 0.35 catches side angles, partial faces, lower-light conditions.
#             detector._conf_thresh = 0.35

#             # ── Patch: ensure det_size matches config (640,640) ──────
#             # Re-prepare with correct size if it wasn't set during init.
#             if detector._app is not None:
#                 try:
#                     detector._app.prepare(ctx_id=0, det_size=(320, 320))
#                     print("[main] Detector re-prepared at (320,320) for low-latency tracking")
#                 except Exception:
#                     pass

#             recogniser = FaceRecogniser(_config, detector) if _HAS_RECOGNISER \
#                          else _StubRecogniser()
#             print(f"[main] InsightFace ready  conf_thresh={detector._conf_thresh} det_size=(320,320)")

#         except Exception as e:
#             import traceback
#             print(f"[main] InsightFace load failed: {e}  → stubs")
#             traceback.print_exc()
#             detector   = _StubDetector()
#             recogniser = _StubRecogniser()
#     else:
#         detector   = _StubDetector()
#         recogniser = _StubRecogniser()
#         cam_w, cam_h = CAM_W, CAM_H

#     # ── Start background capture/detect/recognise thread ───────────────
#     # See FaceTrackerThread's docstring above for why this is a thread.
#     tracker = FaceTrackerThread(cap, detector, recogniser, cam_w, cam_h)
#     tracker.start()

#     # ── State ────────────────────────────────────────────────────────
#     had_face      = False
#     current_emotion = "neutral"
#     last_emotion    = ""
#     NAME_HOLD     = 4.0

#     # Standby defaults — sleepy until a face shows up
#     eyes.set_mood(TIRED)
#     eyes.set_autoblinker(ON, 5, 2)
#     eyes.set_idle_mode(ON, 4, 2)

#     font   = pygame.font.SysFont("monospace", 13)
#     font_b = pygame.font.SysFont("monospace", 13, bold=True)
#     clock  = pygame.time.Clock()

#     print("\nRunning — low-latency horizontal face tracking enabled.")
#     print("Keys: 1=neutral 2=happy 3=curious 4=calm 5=confident 6=playful 7=warm 8=angry")
#     print("      D=toggle debug camera window   F=toggle fullscreen   ESC=quit")
#     print("\n[NOTE] Call  current_emotion = result.emotion  from BehaviourManager\n")

#     running = True
#     while running:

#         # ── Events ──────────────────────────────────────────────────
#         for event in pygame.event.get():
#             if event.type == pygame.QUIT:
#                 running = False
#             if event.type == pygame.KEYDOWN:
#                 if   event.key == pygame.K_ESCAPE: running = False
#                 elif event.key == pygame.K_1: current_emotion = "neutral"
#                 elif event.key == pygame.K_2: current_emotion = "happy"
#                 elif event.key == pygame.K_3: current_emotion = "curious"
#                 elif event.key == pygame.K_4: current_emotion = "calm"
#                 elif event.key == pygame.K_5: current_emotion = "confident"
#                 elif event.key == pygame.K_6: current_emotion = "playful"
#                 elif event.key == pygame.K_7: current_emotion = "warm"
#                 elif event.key == pygame.K_8: current_emotion = "angry"
#                 elif event.key == pygame.K_d:
#                     # Debug window now lives entirely on the tracker thread —
#                     # this just flips the flag it reads each loop, and the
#                     # thread handles opening/closing the cv2 window itself.
#                     tracker.show_debug = not tracker.show_debug
#                 elif event.key == pygame.K_f:
#                     fullscreen = not fullscreen
#                     if fullscreen:
#                         display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
#                     else:
#                         display = pygame.display.set_mode((CANVAS_W, CANVAS_H))

#         # ── Pull the latest tracking snapshot (non-blocking) ───────────
#         # Capture/detect/recognise all happen on tracker's own thread at
#         # whatever pace they can manage; we just read the latest result.
#         state        = tracker.get_state()
#         faces        = state['debug_faces']
#         face_present = state['face_present']
#         person_name  = state['person_name']
#         name_timer   = state['name_ts']

#         # ── Face appeared / lost ─────────────────────────────────────
#         if face_present and not had_face:
#             # Wake up
#             eyes.suppress_idle(True)
#             eyes.set_idle_mode(OFF)
#             eyes.set_autoblinker(ON, 3, 1)
#             eyes.blink()
#             print("[face] Face detected — tracking")

#         elif not face_present and had_face:
#             # Sleep
#             eyes.suppress_idle(False)
#             eyes.set_offset(0.0, 0.0)          # drift back to centre
#             eyes.set_mood(TIRED)
#             eyes.set_idle_mode(ON, 4, 2)
#             eyes.set_autoblinker(ON, 5, 2)
#             current_emotion = "calm"
#             print("[face] Face lost — standby")

#         had_face = face_present

#         # Debug camera window (bounding box + offset) is drawn and shown
#         # entirely on the tracker thread now — see FaceTrackerThread._draw_debug.
#         # Nothing to do here on the render thread.

#         # ── Apply tracked offset to eyes ─────────────────────────────
#         # *** THIS IS THE KEY CALL *** — offset was already computed (and
#         # pre-smoothed) on the tracker thread; here we just hand it to the
#         # eyes, which will glide toward it via their own frame-rate
#         # independent lerp in eyes.update() below.
#         if face_present:
#             ox, oy = state['offset']
#             eyes.set_offset(ox, oy)

#         # ── Emotion → mood (only on change) ──────────────────────────
#         if face_present and current_emotion != last_emotion:
#             mood = EMOTION_TO_MOOD.get(current_emotion, DEFAULT)
#             eyes.set_mood(mood)
#             anim = EMOTION_TO_ANIM.get(current_emotion)
#             if anim == "laugh":    eyes.anim_laugh()
#             elif anim == "confused": eyes.anim_confused()
#             last_emotion = current_emotion

#         # ── Advance eye animation ─────────────────────────────────────
#         eyes.update()

#         # ── Render ───────────────────────────────────────────────────
#         screen.fill((8, 8, 8))
#         screen.blit(eye_surf, (0, 0))

#         pygame.draw.line(screen, (28,28,28), (0, SCREEN_H), (SCREEN_W, SCREEN_H))
#         sy = SCREEN_H + 8

#         # Face count indicator
#         fc_col = (0, 210, 80) if face_present else (60, 60, 60)
#         screen.blit(font.render(f"faces: {len(faces)}", True, fc_col), (12, sy))

#         # Eye offset debug
#         screen.blit(font.render(
#             f"offset  x:{eyes._toff_x:+.0f}  y:{eyes._toff_y:+.0f}",
#             True, (50,50,70)), (12, sy+18))

#         # Recognised name
#         if person_name and (time.time() - name_timer < NAME_HOLD):
#             t = font_b.render(f"Hello, {person_name}!", True, CYAN)
#             screen.blit(t, (SCREEN_W//2 - t.get_width()//2, sy))

#         # Emotion
#         em_txt = font.render(f"emotion: {current_emotion}", True, (100,100,100))
#         screen.blit(em_txt, (SCREEN_W - em_txt.get_width() - 12, sy))

#         # Hint
#         screen.blit(font.render("1-8: emotion   F: fullscreen   ESC: quit", True, (35,35,35)),
#                     (12, SCREEN_H + INFO_H - 18))

#         # ── Present canvas to the real display (scaled if fullscreen) ──
#         if fullscreen:
#             disp_w, disp_h = display.get_size()
#             scale  = min(disp_w / CANVAS_W, disp_h / CANVAS_H)
#             new_w, new_h = int(CANVAS_W * scale), int(CANVAS_H * scale)
#             scaled = pygame.transform.smoothscale(screen, (new_w, new_h))
#             display.fill((0, 0, 0))
#             display.blit(scaled, ((disp_w - new_w) // 2, (disp_h - new_h) // 2))
#         else:
#             display.blit(screen, (0, 0))

#         pygame.display.flip()
#         clock.tick(FPS)

#     # ── Cleanup ──────────────────────────────────────────────────────
#     tracker.stop()
#     tracker.join(timeout=1.0)
#     if cap: cap.release()
#     if _HAS_CV2: cv2.destroyAllWindows()
#     try: detector.release()
#     except: pass
#     pygame.quit()


# # ── Integration helper ────────────────────────────────────────────────────────
# # Call this from BehaviourManager after IntentRouter returns:
# #
# #   from roboeyes_face import eyes_set_emotion
# #   result = router.route(text)
# #   eyes_set_emotion(result.emotion)
# #
# _global_emotion_ref = {"value": "neutral"}

# def eyes_set_emotion(emotion: str):
#     """
#     Thread-safe hook for BehaviourManager.
#     Set this before or during the main loop; main loop reads it each frame.
#     """
#     _global_emotion_ref["value"] = emotion.lower().strip()


# if __name__ == "__main__":
#     main()