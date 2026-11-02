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
# FPS       = 30

# BLACK = (0,   0,   0)
# CYAN  = (0, 229, 255)

# # ── IMX219 camera config (Waveshare 8MP on Jetson Nano) ──────────────────────
# CAM_W   = 640
# CAM_H   = 480
# CAM_FPS = 15

# # flip-method: 0=none 1=ccw90 2=180 3=cw90 4=h-flip 6=v-flip
# # IMX219 is typically mounted upside-down → flip=2 (180 deg)
# # If image appears mirrored after flip=2, try flip=0 or flip=4
# CAM_FLIP = 4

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
# EYE_TRAVEL_X = 140 #55
# EYE_TRAVEL_Y = 60 #28

# # Dead-zone: fraction of half-frame where eyes don't move (avoids jitter)
# DEAD_ZONE = 0.003 #0.10

# # Emotion → RoboEyes mood
# EMOTION_TO_MOOD = {
#     "happy":     "HAPPY",
#     "playful":   "HAPPY",
#     "warm":      "HAPPY",
#     "confident": "DEFAULT",
#     "curious":   "DEFAULT",
#     "calm":      "DEFAULT",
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

#         # Lerp speeds — LID smooth, POS fast for responsive tracking
#         self.LERP_LID = 0.12
#         self.LERP_POS = 0.20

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
#         self._clock.tick(self._fps)
#         self._tick()

#     def draw_eyes(self):
#         self._tick()

#     # ── Internal tick ────────────────────────────────────────────────
#     def _tick(self):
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
#         self._update_blink()

#         # Laugh jitter
#         jx = 0.0; jy = 0.0
#         if self._laugh_active:
#             self._laugh_y += self._laugh_dir * 5
#             if abs(self._laugh_y) >= 14:
#                 self._laugh_dir *= -1; self._laugh_count += 1
#             if self._laugh_count >= 8:
#                 self._laugh_active=False; self._laugh_y=0.0
#             jy = self._laugh_y

#         # Confused jitter
#         if self._conf_active:
#             self._conf_x += self._conf_dir * 6
#             if abs(self._conf_x) >= 18:
#                 self._conf_dir *= -1; self._conf_count += 1
#             if self._conf_count >= 8:
#                 self._conf_active=False; self._conf_x=0.0
#             jx = self._conf_x

#         # Lerp everything
#         self._l_top     = self._lerp(self._l_top,     self._tl_top,  self.LERP_LID)
#         self._l_bot     = self._lerp(self._l_bot,     self._tl_bot,  self.LERP_LID)
#         self._r_top     = self._lerp(self._r_top,     self._tr_top,  self.LERP_LID)
#         self._r_bot     = self._lerp(self._r_bot,     self._tr_bot,  self.LERP_LID)
#         self._angry_cur = self._lerp(self._angry_cur, self._angry_tgt, self.LERP_LID)
#         self._off_x     = self._lerp(self._off_x,     self._toff_x,  self.LERP_POS)
#         self._off_y     = self._lerp(self._off_y,     self._toff_y,  self.LERP_POS)

#         self._draw(jx, jy)

#     def _update_blink(self):
#         if self._blink_state == "closing":
#             self._blink_lid = min(self._blink_lid + 0.15, 1.0)
#             if self._blink_left:  self._tl_top = self._blink_lid
#             if self._blink_right: self._tr_top = self._blink_lid
#             if self._blink_lid >= 1.0: self._blink_state = "opening"
#         elif self._blink_state == "opening":
#             self._blink_lid = max(self._blink_lid - 0.12, 0.0)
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
# def face_to_offset(face, cam_w: int, cam_h: int):
#     """
#     Convert a FaceBox to (ox, oy) eye offset pixels.

#     face centre relative to frame centre → normalised → scaled to travel range.
#     Dead-zone ±DEAD_ZONE fraction of half-frame avoids jitter when centred.
#     """
#     fc_x = face.x + face.w / 2.0
#     fc_y = face.y + face.h / 2.0

#     # Normalise: 0 = frame centre, ±1 = frame edge
#     nx = (fc_x - cam_w / 2.0) / (cam_w  / 2.0)
#     ny = (fc_y - cam_h / 2.0) / (cam_h / 2.0)

#     # Dead-zone then rescale remaining range to 0..1
#     def dz(v):
#         if abs(v) < DEAD_ZONE:
#             return 0.0
#         sign = 1.0 if v > 0 else -1.0
#         return sign * (abs(v) - DEAD_ZONE) / (1.0 - DEAD_ZONE)

#     nx = max(-1.0, min(1.0, dz(nx)))
#     ny = max(-1.0, min(1.0, dz(ny)))

#     return nx * EYE_TRAVEL_X, ny * EYE_TRAVEL_Y


# # ── Main ─────────────────────────────────────────────────────────────────────
# def main():
#     pygame.init()
#     INFO_H = 56
#     screen = pygame.display.set_mode((SCREEN_W, SCREEN_H + INFO_H))
#     pygame.display.set_caption("RoboEyes — Face Tracking")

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
#                     detector._app.prepare(ctx_id=0, det_size=(640, 640))
#                     print("[main] Detector re-prepared at (640,640)")
#                 except Exception:
#                     pass

#             recogniser = FaceRecogniser(_config, detector) if _HAS_RECOGNISER \
#                          else _StubRecogniser()
#             print(f"[main] InsightFace ready  conf_thresh={detector._conf_thresh}")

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

#     # ── State ────────────────────────────────────────────────────────
#     had_face      = False
#     current_emotion = "neutral"
#     last_emotion    = ""
#     person_name   = ""
#     name_timer    = 0.0
#     NAME_HOLD     = 4.0

#     # Standby defaults — sleepy until a face shows up
#     eyes.set_mood(TIRED)
#     eyes.set_autoblinker(ON, 5, 2)
#     eyes.set_idle_mode(ON, 4, 2)

#     font   = pygame.font.SysFont("monospace", 13)
#     font_b = pygame.font.SysFont("monospace", 13, bold=True)
#     clock  = pygame.time.Clock()

#     # ── Debug window flag — set False to hide camera preview ─────────
#     SHOW_DEBUG = True

#     print("\nRunning — move your face left/right and eyes will follow.")
#     print("Keys: 1=neutral 2=happy 3=curious 4=calm 5=confident 6=playful 7=warm 8=angry")
#     print("      D=toggle debug camera window   ESC=quit")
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
#                     SHOW_DEBUG = not SHOW_DEBUG
#                     if not SHOW_DEBUG and _HAS_CV2:
#                         cv2.destroyAllWindows()

#         # ── Capture frame ────────────────────────────────────────────
#         frame = None
#         if cap and cap.isOpened():
#             # IMX219 orientation handled by flip-method in GStreamer pipeline
#             ret, frame = cap.read()
#             if not ret or frame is None:
#                 frame = None

#         # ── Detect inline — no thread, always current frame ───────────
#         faces = detector.detect(frame) if frame is not None else detector.detect(None)
#         face_present = len(faces) > 0

#         # ── Face appeared / lost ─────────────────────────────────────
#         if face_present and not had_face:
#             # Wake up
#             eyes.suppress_idle(True)
#             eyes.set_idle_mode(OFF)
#             eyes.set_mood(HAPPY)
#             eyes.set_autoblinker(ON, 3, 1)
#             eyes.blink()
#             print("[face] Face detected — tracking")

#         elif not face_present and had_face:
#             # Sleep
#             eyes.suppress_idle(False)
#             eyes.set_offset(0.0, 0.0)          # drift back to centre
#             eyes.set_mood(HAPPY)
#             eyes.set_idle_mode(ON, 4, 2)
#             eyes.set_autoblinker(ON, 5, 2)
#             current_emotion = "calm"
#             print("[face] Face lost — standby")

#         had_face = face_present

#         # ── Debug camera window — shows bounding box + offset live ───
#         if SHOW_DEBUG and _HAS_CV2 and frame is not None:
#             dbg = frame.copy()
#             for f in faces:
#                 # Green box around detected face
#                 cv2.rectangle(dbg,
#                               (f.x, f.y), (f.x + f.w, f.y + f.h),
#                               (0, 255, 80), 2)
#                 # Face centre dot
#                 cx_f = f.x + f.w // 2
#                 cy_f = f.y + f.h // 2
#                 cv2.circle(dbg, (cx_f, cy_f), 5, (0, 229, 255), -1)
#                 cv2.putText(dbg, f"{getattr(f,'confidence',0):.2f}",
#                             (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX,
#                             0.55, (0, 255, 80), 1)

#             # Frame centre crosshair
#             cv2.line(dbg, (cam_w//2 - 15, cam_h//2),
#                           (cam_w//2 + 15, cam_h//2), (60,60,60), 1)
#             cv2.line(dbg, (cam_w//2, cam_h//2 - 15),
#                           (cam_w//2, cam_h//2 + 15), (60,60,60), 1)

#             # Eye offset readout
#             ox_now = eyes._toff_x; oy_now = eyes._toff_y
#             cv2.putText(dbg,
#                         f"eye offset  x:{ox_now:+.0f}  y:{oy_now:+.0f}  "
#                         f"faces:{len(faces)}",
#                         (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
#                         0.55, (0, 229, 255), 1)
#             cv2.imshow("RoboEyes — Camera Debug  (D to hide)", dbg)
#             cv2.waitKey(1)

#         # ── Track face → eye offset ───────────────────────────────────
#         if face_present:
#             # Pick largest face by area
#             largest = max(faces, key=lambda f: f.w * f.h)

#             # *** THIS IS THE KEY CALL ***
#             # Convert face pixel position to eye offset and write it directly.
#             ox, oy = face_to_offset(largest, cam_w, cam_h)
#             eyes.set_offset(ox, oy)

#             # Recognise (only when face is big enough to be reliable)
#             is_large = getattr(largest, 'is_large_enough', True)
#             if is_large:
#                 try:
#                     result = recogniser.identify(largest)
#                     if result.is_known:
#                         person_name = result.name
#                         name_timer  = time.time()
#                 except Exception:
#                     pass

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
#         screen.blit(font.render("1-8: emotion   ESC: quit", True, (35,35,35)),
#                     (12, SCREEN_H + INFO_H - 18))

#         pygame.display.flip()
#         clock.tick(FPS)

#     # ── Cleanup ──────────────────────────────────────────────────────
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
FPS       = 30

BLACK = (0,   0,   0)
CYAN  = (0, 229, 255)

# ── IMX219 camera config (Waveshare 8MP on Jetson Nano) ──────────────────────
CAM_W   = 640
CAM_H   = 480
CAM_FPS = 30

# flip-method: 0=none 1=ccw90 2=180 3=cw90 4=h-flip 6=v-flip
# IMX219 is typically mounted upside-down → flip=2 (180 deg)
# If image appears mirrored after flip=2, try flip=0 or flip=4
CAM_FLIP = 4

def _imx219_pipeline(w=CAM_W, h=CAM_H, fps=CAM_FPS, flip=CAM_FLIP):
    """GStreamer pipeline for IMX219 CSI camera on Jetson via nvarguscamerasrc.

    NOTE: This IMX219 module's sensor mode table caps the full 8MP mode
    (3280x2464) at 21fps -- requesting 30fps at that resolution causes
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
EYE_TRAVEL_X = 140 #55
EYE_TRAVEL_Y = 60 #28

# Dead-zone: fraction of half-frame where eyes don't move (avoids jitter)
DEAD_ZONE = 0.003 #0.10

# Emotion → RoboEyes mood
EMOTION_TO_MOOD = {
    "happy":     "HAPPY",
    "playful":   "HAPPY",
    "warm":      "HAPPY",
    "confident": "DEFAULT",
    "curious":   "DEFAULT",
    "calm":      "DEFAULT",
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

        # Lerp speeds — LID smooth, POS snappy for responsive tracking
        self.LERP_LID = 0.15
        self.LERP_POS = 0.50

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
        self._clock.tick(self._fps)
        self._tick()

    def draw_eyes(self):
        self._tick()

    # ── Internal tick ────────────────────────────────────────────────
    def _tick(self):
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
        self._update_blink()

        # Laugh jitter
        jx = 0.0; jy = 0.0
        if self._laugh_active:
            self._laugh_y += self._laugh_dir * 5
            if abs(self._laugh_y) >= 14:
                self._laugh_dir *= -1; self._laugh_count += 1
            if self._laugh_count >= 8:
                self._laugh_active=False; self._laugh_y=0.0
            jy = self._laugh_y

        # Confused jitter
        if self._conf_active:
            self._conf_x += self._conf_dir * 6
            if abs(self._conf_x) >= 18:
                self._conf_dir *= -1; self._conf_count += 1
            if self._conf_count >= 8:
                self._conf_active=False; self._conf_x=0.0
            jx = self._conf_x

        # Lerp everything
        self._l_top     = self._lerp(self._l_top,     self._tl_top,  self.LERP_LID)
        self._l_bot     = self._lerp(self._l_bot,     self._tl_bot,  self.LERP_LID)
        self._r_top     = self._lerp(self._r_top,     self._tr_top,  self.LERP_LID)
        self._r_bot     = self._lerp(self._r_bot,     self._tr_bot,  self.LERP_LID)
        self._angry_cur = self._lerp(self._angry_cur, self._angry_tgt, self.LERP_LID)
        self._off_x     = self._lerp(self._off_x,     self._toff_x,  self.LERP_POS)
        self._off_y     = self._lerp(self._off_y,     self._toff_y,  self.LERP_POS)

        self._draw(jx, jy)

    def _update_blink(self):
        if self._blink_state == "closing":
            self._blink_lid = min(self._blink_lid + 0.15, 1.0)
            if self._blink_left:  self._tl_top = self._blink_lid
            if self._blink_right: self._tr_top = self._blink_lid
            if self._blink_lid >= 1.0: self._blink_state = "opening"
        elif self._blink_state == "opening":
            self._blink_lid = max(self._blink_lid - 0.12, 0.0)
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

    def _get_eye_surf(self, w, h, side):
        """Reuse a per-eye SRCALPHA surface; allocate only when size changes."""
        attr = f'_eye_surf_{side}'
        cached = getattr(self, attr, None)
        if cached is None or cached.get_size() != (w, h):
            setattr(self, attr, pygame.Surface((w, h), pygame.SRCALPHA))
        return getattr(self, attr)

    def _draw_eye(self, surf, cx, cy, w, h, r, top_lid, bot_lid, angry, side):
        x = cx - w // 2; y = cy - h // 2
        eye = self._get_eye_surf(w, h, side)
        eye.fill((0, 0, 0, 0))   # clear previous frame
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
def face_to_offset(face, cam_w: int, cam_h: int):
    """
    Convert a FaceBox to (ox, oy) eye offset pixels.

    face centre relative to frame centre → normalised → scaled to travel range.
    Dead-zone ±DEAD_ZONE fraction of half-frame avoids jitter when centred.
    """
    fc_x = face.x + face.w / 2.0
    fc_y = face.y + face.h / 2.0

    # Normalise: 0 = frame centre, ±1 = frame edge
    nx = (fc_x - cam_w / 2.0) / (cam_w  / 2.0)
    ny = (fc_y - cam_h / 2.0) / (cam_h / 2.0)

    # Dead-zone then rescale remaining range to 0..1
    def dz(v):
        if abs(v) < DEAD_ZONE:
            return 0.0
        sign = 1.0 if v > 0 else -1.0
        return sign * (abs(v) - DEAD_ZONE) / (1.0 - DEAD_ZONE)

    nx = max(-1.0, min(1.0, dz(nx)))
    ny = max(-1.0, min(1.0, dz(ny)))

    return nx * EYE_TRAVEL_X, ny * EYE_TRAVEL_Y


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    INFO_H = 56
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H + INFO_H))
    pygame.display.set_caption("RoboEyes — Face Tracking")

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
                    detector._app.prepare(ctx_id=0, det_size=(640, 640))
                    print("[main] Detector re-prepared at (640,640)")
                except Exception:
                    pass

            recogniser = FaceRecogniser(_config, detector) if _HAS_RECOGNISER \
                         else _StubRecogniser()
            print(f"[main] InsightFace ready  conf_thresh={detector._conf_thresh}")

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

    # ── State ────────────────────────────────────────────────────────
    had_face      = False
    current_emotion = "neutral"
    last_emotion    = ""
    person_name   = ""
    name_timer    = 0.0
    NAME_HOLD     = 4.0

    # Standby defaults — sleepy until a face shows up
    eyes.set_mood(TIRED)
    eyes.set_autoblinker(ON, 5, 2)
    eyes.set_idle_mode(ON, 4, 2)

    font   = pygame.font.SysFont("monospace", 13)
    font_b = pygame.font.SysFont("monospace", 13, bold=True)
    clock  = pygame.time.Clock()

    # ── Debug window flag — set False to hide camera preview ─────────
    SHOW_DEBUG = True

    print("\nRunning — move your face left/right and eyes will follow.")
    print("Keys: 1=neutral 2=happy 3=curious 4=calm 5=confident 6=playful 7=warm 8=angry")
    print("      D=toggle debug camera window   ESC=quit")
    print("\n[NOTE] Call  current_emotion = result.emotion  from BehaviourManager\n")

    # ── Shared state for background detection thread ─────────────────
    # cap is ONLY touched by _detection_thread — never by the main loop.
    # This is the root cause of the previous crash: two threads calling
    # cap.read() simultaneously corrupts OpenCV's internal state.
    import threading as _threading
    _det_lock      = _threading.Lock()
    _det_faces     = []        # latest List[FaceBox]
    _det_frame     = [None]    # latest BGR frame (for debug window)
    _det_running   = [True]

    def _detection_thread():
        while _det_running[0]:
            frame = None
            if cap and cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    frame = None
            # InsightFace inference — slow, runs here off the main thread
            result = detector.detect(frame) if frame is not None \
                     else detector.detect(None)
            with _det_lock:
                _det_faces.clear()
                _det_faces.extend(result)
                _det_frame[0] = frame   # share for debug display

    _det_thread = _threading.Thread(target=_detection_thread, daemon=True)
    _det_thread.start()
    print("[main] Detection thread started")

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
                    SHOW_DEBUG = not SHOW_DEBUG
                    if not SHOW_DEBUG and _HAS_CV2:
                        cv2.destroyAllWindows()

        # ── Read latest detection result from background thread ────────
        # cap.read() and detector.detect() both run in _detection_thread.
        # Main loop NEVER touches cap — avoids the OpenCV thread-safety crash.
        with _det_lock:
            faces      = _det_faces[:]
            dbg_frame  = _det_frame[0]   # grab for debug window if needed
        face_present = len(faces) > 0

        # ── Face appeared / lost ─────────────────────────────────────
        if face_present and not had_face:
            # Wake up
            eyes.suppress_idle(True)
            eyes.set_idle_mode(OFF)
            eyes.set_mood(HAPPY)
            eyes.set_autoblinker(ON, 3, 1)
            eyes.blink()
            print("[face] Face detected — tracking")

        elif not face_present and had_face:
            # Sleep
            eyes.suppress_idle(False)
            eyes.set_offset(0.0, 0.0)          # drift back to centre
            eyes.set_mood(HAPPY)
            eyes.set_idle_mode(ON, 4, 2)
            eyes.set_autoblinker(ON, 5, 2)
            current_emotion = "calm"
            print("[face] Face lost — standby")

        had_face = face_present

        # ── Debug camera window — uses frame shared by detection thread ─
        # We never call cap.read() here — only the detection thread does.
        if SHOW_DEBUG and _HAS_CV2 and dbg_frame is not None:
            dbg = dbg_frame.copy()
            for f in faces:
                # Green box around detected face
                cv2.rectangle(dbg,
                              (f.x, f.y), (f.x + f.w, f.y + f.h),
                              (0, 255, 80), 2)
                # Face centre dot
                cx_f = f.x + f.w // 2
                cy_f = f.y + f.h // 2
                cv2.circle(dbg, (cx_f, cy_f), 5, (0, 229, 255), -1)
                cv2.putText(dbg, f"{getattr(f,'confidence',0):.2f}",
                            (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 80), 1)

            # Frame centre crosshair
            _dh, _dw = dbg.shape[:2]
            cv2.line(dbg, (_dw//2 - 15, _dh//2),
                          (_dw//2 + 15, _dh//2), (60,60,60), 1)
            cv2.line(dbg, (_dw//2, _dh//2 - 15),
                          (_dw//2, _dh//2 + 15), (60,60,60), 1)

            # Eye offset readout
            ox_now = eyes._toff_x; oy_now = eyes._toff_y
            cv2.putText(dbg,
                        f"eye offset  x:{ox_now:+.0f}  y:{oy_now:+.0f}  "
                        f"faces:{len(faces)}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 229, 255), 1)
            cv2.imshow("RoboEyes — Camera Debug  (D to hide)", dbg)
            cv2.waitKey(1)

        # ── Track face → eye offset ───────────────────────────────────
        if face_present:
            # Pick largest face by area
            largest = max(faces, key=lambda f: f.w * f.h)

            # *** THIS IS THE KEY CALL ***
            # Convert face pixel position to eye offset and write it directly.
            ox, oy = face_to_offset(largest, cam_w, cam_h)
            eyes.set_offset(ox, oy)

            # Recognise (only when face is big enough to be reliable)
            is_large = getattr(largest, 'is_large_enough', True)
            if is_large:
                try:
                    result = recogniser.identify(largest)
                    if result.is_known:
                        person_name = result.name
                        name_timer  = time.time()
                except Exception:
                    pass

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
        screen.blit(font.render("1-8: emotion   ESC: quit", True, (35,35,35)),
                    (12, SCREEN_H + INFO_H - 18))

        pygame.display.flip()
        clock.tick(FPS)

    # ── Cleanup ──────────────────────────────────────────────────────
    _det_running[0] = False
    _det_thread.join(timeout=2.0)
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