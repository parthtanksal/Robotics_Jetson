# #!/usr/bin/env python3
# """
# robot_gui.py
# ============
# Tkinter GUI wrapper for mainn_chat.py.

# Run from the project root:
#     python3 robot_gui.py

# It launches mainn_chat.py as a subprocess, pipes stdout/stderr into the
# scrolling log panel, and sends your typed messages via stdin — exactly as
# the terminal chat does, but in a window where log noise can't clobber input.
# """

# import os
# import queue
# import subprocess
# import sys
# import threading
# import tkinter as tk
# from tkinter import font as tkfont
# from tkinter import scrolledtext

# # ── Config ────────────────────────────────────────────────────────────
# SCRIPT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mainn_chat.py")
# PYTHON      = sys.executable

# # Colours
# BG_DARK     = "#0d0f14"
# BG_MID      = "#161920"
# BG_INPUT    = "#1e2230"
# ACCENT      = "#00e5ff"       # cyan — robot / system messages
# ACCENT2     = "#7c6af7"       # purple — user messages
# TEXT_MAIN   = "#dce3f0"
# TEXT_DIM    = "#5a6580"
# TEXT_ROBOT  = "#00e5ff"
# TEXT_USER   = "#b0aaff"
# TEXT_STATUS = "#f0c040"
# TEXT_WARN   = "#ff6b6b"
# BORDER      = "#2a2f45"

# # Tag → colour mapping (matched against line prefixes)
# TAG_RULES = [
#     ("robot",   TEXT_ROBOT,  "[ROBOT]"),
#     ("status",  TEXT_STATUS, "[STATUS]"),
#     ("safety",  TEXT_DIM,    "[SAFETY]"),
#     ("warn",    TEXT_WARN,   "WARNING"),
#     ("warn",    TEXT_WARN,   "ERROR"),
#     ("info",    TEXT_DIM,    "INFO"),
#     ("motion",  "#4ade80",   "[MotionExecutor]"),
#     ("state",   "#f97316",   "[StateMachine]"),
#     ("greet",   "#e879f9",   "[GreetingManager]"),
#     ("engage",  "#38bdf8",   "[EngageManager]"),
#     ("user",    TEXT_USER,   "[Chat]"),
# ]


# class RobotGUI:
#     def __init__(self, root: tk.Tk):
#         self.root  = root
#         self.proc  = None
#         self._q    = queue.Queue()          # output lines from subprocess
#         self._running = False

#         root.title("V2 Robot — Chat Interface")
#         root.configure(bg=BG_DARK)
#         root.minsize(860, 580)
#         root.geometry("980x680")
#         self._build_ui()
#         self._start_process()

#         root.protocol("WM_DELETE_WINDOW", self._on_close)

#     # ── UI construction ───────────────────────────────────────────────

#     def _build_ui(self):
#         mono = tkfont.Font(family="JetBrains Mono", size=10)
#         # Fallback chain if JetBrains isn't installed
#         for fam in ("JetBrains Mono", "Fira Code", "Consolas", "Menlo", "Courier New"):
#             try:
#                 test = tkfont.Font(family=fam, size=10)
#                 if test.actual("family").lower().replace(" ", "") != "courier":
#                     mono = test
#                     break
#             except Exception:
#                 pass

#         sans = tkfont.Font(family="Inter", size=10)
#         for fam in ("Inter", "Segoe UI", "Helvetica Neue", "Arial"):
#             try:
#                 sans = tkfont.Font(family=fam, size=10)
#                 break
#             except Exception:
#                 pass

#         # ── Header bar ────────────────────────────────────────────────
#         hdr = tk.Frame(self.root, bg=BG_MID, pady=8, padx=16)
#         hdr.pack(fill=tk.X, side=tk.TOP)

#         self._dot = tk.Label(hdr, text="●", fg=TEXT_DIM, bg=BG_MID,
#                              font=tkfont.Font(size=14))
#         self._dot.pack(side=tk.LEFT, padx=(0, 8))

#         tk.Label(hdr, text="V2 Robot", fg=TEXT_MAIN, bg=BG_MID,
#                  font=tkfont.Font(family=sans.actual("family"), size=13, weight="bold")
#                  ).pack(side=tk.LEFT)

#         self._status_lbl = tk.Label(hdr, text="starting…", fg=TEXT_DIM, bg=BG_MID,
#                                     font=tkfont.Font(family=mono.actual("family"), size=9))
#         self._status_lbl.pack(side=tk.LEFT, padx=16)

#         self._clear_btn = tk.Button(
#             hdr, text="Clear log", bg=BG_MID, fg=TEXT_DIM,
#             activebackground=BG_INPUT, activeforeground=TEXT_MAIN,
#             relief=tk.FLAT, cursor="hand2",
#             font=tkfont.Font(family=sans.actual("family"), size=9),
#             command=self._clear_log, bd=0, padx=8,
#         )
#         self._clear_btn.pack(side=tk.RIGHT)

#         # ── Log panel ─────────────────────────────────────────────────
#         log_frame = tk.Frame(self.root, bg=BG_DARK)
#         log_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 0))

#         self._log = scrolledtext.ScrolledText(
#             log_frame,
#             bg=BG_DARK, fg=TEXT_MAIN,
#             insertbackground=ACCENT,
#             font=mono,
#             relief=tk.FLAT,
#             bd=0,
#             wrap=tk.WORD,
#             state=tk.DISABLED,
#             selectbackground=BG_INPUT,
#         )
#         self._log.pack(fill=tk.BOTH, expand=True)
#         self._log.vbar.configure(bg=BG_MID, troughcolor=BG_DARK,
#                                   activebackground=BORDER)

#         # Configure colour tags
#         for name, colour, _ in TAG_RULES:
#             self._log.tag_configure(name, foreground=colour)
#         self._log.tag_configure("robot_bold", foreground=TEXT_ROBOT,
#                                  font=tkfont.Font(family=mono.actual("family"),
#                                                   size=10, weight="bold"))
#         self._log.tag_configure("user_bold", foreground=TEXT_USER,
#                                  font=tkfont.Font(family=mono.actual("family"),
#                                                   size=10, weight="bold"))
#         self._log.tag_configure("dim", foreground=TEXT_DIM)

#         # ── Divider ───────────────────────────────────────────────────
#         sep = tk.Frame(self.root, bg=BORDER, height=1)
#         sep.pack(fill=tk.X, padx=8, pady=4)

#         # ── Input row ─────────────────────────────────────────────────
#         inp_frame = tk.Frame(self.root, bg=BG_DARK, pady=6, padx=8)
#         inp_frame.pack(fill=tk.X, side=tk.BOTTOM)

#         prefix = tk.Label(inp_frame, text="You ›", fg=ACCENT2, bg=BG_DARK,
#                           font=tkfont.Font(family=mono.actual("family"),
#                                            size=11, weight="bold"))
#         prefix.pack(side=tk.LEFT, padx=(0, 8))

#         self._entry = tk.Entry(
#             inp_frame,
#             bg=BG_INPUT, fg=TEXT_MAIN,
#             insertbackground=ACCENT,
#             relief=tk.FLAT,
#             bd=0,
#             font=tkfont.Font(family=mono.actual("family"), size=11),
#             highlightthickness=1,
#             highlightcolor=ACCENT,
#             highlightbackground=BORDER,
#         )
#         self._entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
#         self._entry.bind("<Return>", self._on_send)
#         self._entry.bind("<Up>",     self._history_up)
#         self._entry.bind("<Down>",   self._history_down)
#         self._entry.focus_set()

#         self._send_btn = tk.Button(
#             inp_frame, text="Send",
#             bg=ACCENT, fg=BG_DARK,
#             activebackground="#00b8cc", activeforeground=BG_DARK,
#             relief=tk.FLAT, cursor="hand2", bd=0,
#             padx=16, pady=6,
#             font=tkfont.Font(family=sans.actual("family"), size=10, weight="bold"),
#             command=self._on_send,
#         )
#         self._send_btn.pack(side=tk.LEFT, padx=(8, 0))

#         # Input history
#         self._history = []
#         self._hist_idx = -1

#         # Poll queue every 50 ms
#         self.root.after(50, self._poll_queue)

#     # ── Process management ────────────────────────────────────────────

#     def _start_process(self):
#         try:
#             self.proc = subprocess.Popen(
#                 [PYTHON, SCRIPT],
#                 stdin=subprocess.PIPE,
#                 stdout=subprocess.PIPE,
#                 stderr=subprocess.STDOUT,   # merge stderr into stdout
#                 bufsize=1,
#                 text=True,
#                 cwd=os.path.dirname(SCRIPT),
#             )
#         except FileNotFoundError:
#             self._append_line(f"[GUI ERROR] Could not find {SCRIPT}\n", "warn")
#             return

#         self._running = True
#         self._dot.configure(fg="#4ade80")   # green dot = alive

#         t = threading.Thread(target=self._reader, daemon=True)
#         t.start()

#     def _reader(self):
#         """Background thread: reads subprocess stdout line by line."""
#         for line in self.proc.stdout:
#             self._q.put(line)
#         self._q.put(None)   # sentinel — process ended

#     # ── Queue poll (runs on main thread via after()) ──────────────────

#     def _poll_queue(self):
#         try:
#             while True:
#                 line = self._q.get_nowait()
#                 if line is None:
#                     self._on_proc_end()
#                     return
#                 self._append_line(line)
#                 # Update header status label from [STATUS] lines
#                 if line.startswith("[STATUS]"):
#                     self._status_lbl.configure(text=line.strip(), fg=TEXT_STATUS)
#         except queue.Empty:
#             pass
#         self.root.after(50, self._poll_queue)

#     # ── Log rendering ─────────────────────────────────────────────────

#     def _append_line(self, line: str, force_tag: str = ""):
#         self._log.configure(state=tk.NORMAL)
#         tag = force_tag or self._pick_tag(line)

#         # Robot speech gets a special bold prefix treatment
#         if "[ROBOT]" in line:
#             parts = line.split("[ROBOT]", 1)
#             self._log.insert(tk.END, parts[0], "dim")
#             self._log.insert(tk.END, "[ROBOT]", "robot_bold")
#             self._log.insert(tk.END, parts[1] if len(parts) > 1 else "\n", "robot_bold")
#         elif line.startswith("You >"):
#             self._log.insert(tk.END, "You › ", "user_bold")
#             self._log.insert(tk.END, line[5:], "user_bold")
#         else:
#             self._log.insert(tk.END, line, tag or "")

#         self._log.configure(state=tk.DISABLED)
#         self._log.see(tk.END)

#     def _pick_tag(self, line: str) -> str:
#         for name, _, prefix in TAG_RULES:
#             if prefix in line:
#                 return name
#         return ""

#     # ── Input handling ────────────────────────────────────────────────

#     def _on_send(self, event=None):
#         text = self._entry.get().strip()
#         if not text:
#             return
#         self._entry.delete(0, tk.END)

#         # History
#         if not self._history or self._history[-1] != text:
#             self._history.append(text)
#         self._hist_idx = -1

#         # Echo to log
#         self._append_line(f"You > {text}\n")

#         # Send to subprocess stdin
#         if self.proc and self.proc.poll() is None:
#             try:
#                 self.proc.stdin.write(text + "\n")
#                 self.proc.stdin.flush()
#             except BrokenPipeError:
#                 self._append_line("[GUI] Process pipe closed.\n", "warn")
#         else:
#             self._append_line("[GUI] Robot process is not running.\n", "warn")

#     def _history_up(self, event=None):
#         if not self._history:
#             return
#         if self._hist_idx == -1:
#             self._hist_idx = len(self._history) - 1
#         elif self._hist_idx > 0:
#             self._hist_idx -= 1
#         self._entry.delete(0, tk.END)
#         self._entry.insert(0, self._history[self._hist_idx])

#     def _history_down(self, event=None):
#         if self._hist_idx == -1:
#             return
#         if self._hist_idx < len(self._history) - 1:
#             self._hist_idx += 1
#             self._entry.delete(0, tk.END)
#             self._entry.insert(0, self._history[self._hist_idx])
#         else:
#             self._hist_idx = -1
#             self._entry.delete(0, tk.END)

#     # ── Misc ──────────────────────────────────────────────────────────

#     def _clear_log(self):
#         self._log.configure(state=tk.NORMAL)
#         self._log.delete("1.0", tk.END)
#         self._log.configure(state=tk.DISABLED)

#     def _on_proc_end(self):
#         self._running = False
#         self._dot.configure(fg=TEXT_WARN)
#         self._status_lbl.configure(text="process ended", fg=TEXT_WARN)
#         self._append_line("\n[GUI] Robot process has exited.\n", "warn")

#     def _on_close(self):
#         if self.proc and self.proc.poll() is None:
#             try:
#                 self.proc.stdin.write("quit\n")
#                 self.proc.stdin.flush()
#             except Exception:
#                 pass
#             try:
#                 self.proc.wait(timeout=4)
#             except subprocess.TimeoutExpired:
#                 self.proc.kill()
#         self.root.destroy()


# # ── Entry point ───────────────────────────────────────────────────────

# def main():
#     root = tk.Tk()

#     # App icon (coloured square as fallback)
#     try:
#         icon = tk.PhotoImage(width=32, height=32)
#         icon.put("#00e5ff", to=(0, 0, 32, 32))
#         root.iconphoto(True, icon)
#     except Exception:
#         pass

#     app = RobotGUI(root)
#     root.mainloop()


# if __name__ == "__main__":
#     main()


"""
main.py  —  Robotics_Jetson  |  Unified launcher
=================================================
Runs the whole vision + eyes stack together:

    vision/camera.py          CSI camera (singleton, background reader)
    vision/face_detect.py     InsightFace detector (shares model with recogniser)
    vision/face_recognition.py  Cosine-similarity recogniser (faces/ + .face_cache.pkl)
    vision/object_detect.py   YOLO stub (optional, off by default)
    vision/embeddings_loader.py  Legacy embedding.json loader (optional, off by default)
    roboeyes_face_new.py      Eye renderer + FaceTrackerThread (used as-is, NOT modified)

Thread layout
-------------
    main thread      pygame render @ RENDER_FPS  (eyes + HUD)
    tracker thread   camera → detect → smooth/extrapolate → async recognise
    object thread    (optional) camera → YOLO @ OBJECT_INTERVAL_SEC
    camera thread    inside Camera singleton

HOW TO TWEAK
------------
Everything you will want to change is in the SETTINGS section below.
A value of None means "don't override — use config.py / the module default".

Run:
    python main.py                 # normal
    python main.py --demo          # no camera / no InsightFace (sweeping fake face)
    python main.py --fullscreen    # start fullscreen
    python main.py --debug         # open the cv2 camera debug window at start
    python main.py --no-objects    # force object detection off

Keys (while running):
    1-8  emotion   D camera debug window   F fullscreen   H toggle HUD
    R    rebuild face database (after adding photos to faces/)   ESC quit
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import types

# Make `vision`, `utils`, `config` importable no matter where you launch from.
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pygame

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from utils.logger import get_logger
    log = get_logger("main")
except Exception:                                   # utils.logger missing → plain logging
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("main")


# ════════════════════════════════════════════════════════════════════════════
#                                  SETTINGS
# ════════════════════════════════════════════════════════════════════════════

# ── Run mode ────────────────────────────────────────────────────────────────
FORCE_DEMO_MODE        = False   # True = never touch the camera / InsightFace
ALLOW_DEMO_FALLBACK    = True    # True = if camera or InsightFace fail, fall back to demo
START_FULLSCREEN       = True
START_WITH_CAMERA_DEBUG = False  # open the cv2 debug window at launch

# ── Camera (CSI IMX219 via vision/camera.py) ────────────────────────────────
CAMERA_SENSOR_ID       = 0
CAMERA_CAPTURE_WIDTH   = 1280    # must be a real sensor mode (1280x720 is safe)
CAMERA_CAPTURE_HEIGHT  = 720
CAMERA_FPS             = 30
CAMERA_FLIP            = 2       # 0 none | 2 rotate-180 | 4 h-flip | 6 v-flip
CAMERA_WARMUP_SEC      = 8.0     # how long to wait for the first real frame

# Frames are downscaled to this width before detection (aspect kept).
# Smaller = faster; 640 is a good balance. 0 = no downscale.
PROCESS_WIDTH          = 640
# Cap on how often the tracker thread pulls a frame (0 = as fast as it can).
# Lower this if the Jetson runs hot or other nodes need the GPU.
DETECT_FPS_LIMIT       = 30

# ── Face detection / recognition (InsightFace) ──────────────────────────────
FACE_MODEL             = "buffalo_l"    # buffalo_l (accurate) | buffalo_s (faster)
FACE_DET_SIZE          = (640, 384)     # detector input (multiples of 32). Match PROCESS_WIDTH's
                                        # aspect (640x360 -> 640x384) to avoid wasted padding.
                                        # (320,192) = even faster, shorter range
FACE_DETECT_CONF       = 0.35           # lower = catches more/side faces, more false hits
FACE_MATCH_THRESHOLD   = 0.45           # cosine sim: 0.35 lenient | 0.45 normal | 0.55 strict
FACE_MIN_SIZE_PX       = 80             # faces smaller than this aren't recognised (too far)
FACES_DIR              = None           # None = config.py value, else <project>/faces
FACE_CACHE_FILE        = None           # None = config.py value, else <project>/.face_cache.pkl
# LOW-LATENCY TRACKING: per frame only run the face *detector* (fast). The heavy
# embedding model runs lazily, on the recognition thread, only when needed.
FAST_TRACKING          = True
FACE_AUTO_RELOAD_SEC   = 0              # >0: re-check faces/ for new photos every N sec

# ── Tracking feel (FaceTrackerThread) ───────────────────────────────────────
RECOGNITION_INTERVAL   = 0.6     # sec between recognition attempts on the biggest face
LOST_FACE_GRACE        = 6       # missed frames before "face lost" (higher = stickier)
CENTER_SMOOTH_TAU      = 0.1    # position smoothing (sec). lower = snappier, noisier
VELOCITY_TAU           = 0.10    # velocity smoothing (sec)
MAX_EXTRAPOLATION      = 0.0     # 0 = off (the gaze spring below replaces it)

# ── Eye behaviour ───────────────────────────────────────────────────────────
EYE_TRAVEL_X           = 150     # max horizontal travel in px
EYE_TRAVEL_Y           = 0       # vertical tracking is off by design; raise to enable
DEAD_ZONE              = 0.045   # fraction of half-frame where eyes stay still
TRACKING_GAIN          = 1.15    # >1 = eyes react more to small head movement
INVERT_X               = False   # flip if eyes follow the wrong way
INVERT_Y               = False
EYE_LERP_POS           = 1.0     # extra easing inside RoboEyes. 1.0 = none (the gaze
                                 # spring below does the smoothing). Lower = more lag.
EYE_LERP_LID           = 0.12    # eyelid/mood transition speed

# Gaze spring (critically damped, runs every render frame):
GAZE_SMOOTH_TIME       = 0.15    # sec to reach the target. LOWER = snappier, HIGHER = silkier
GAZE_MAX_SPEED         = 0       # px/sec cap on eye speed (0 = unlimited)
GAZE_HOLD_ON_MISS      = True    # keep looking at the last spot during missed detections

# ── Eye look ────────────────────────────────────────────────────────────────
EYE_COLOR              = (0, 229, 255)
EYE_WIDTH              = 110
EYE_HEIGHT             = 140
EYE_RADIUS             = 30
EYE_SPACING            = 40

# ── Behaviour / emotions ────────────────────────────────────────────────────
WAKE_EMOTION           = "neutral"   # emotion when a face first appears
STANDBY_EMOTION        = "warm"      # emotion label shown when nobody is there
STANDBY_MOOD           = "TIRED"     # eye mood during standby: DEFAULT|HAPPY|TIRED|ANGRY
WAKE_BLINK_INTERVAL    = (3, 1)      # (interval, variation) auto-blink while tracking
STANDBY_BLINK_INTERVAL = (5, 2)      # auto-blink while idle
STANDBY_WANDER         = (4, 2)      # idle eye wandering (interval, variation)

GREET_ON_RECOGNITION   = True        # react when a known person is recognised
GREET_EMOTION          = "happy"
GREET_HOLD_SEC         = 4.0         # how long the greeting emotion lasts
GREET_COOLDOWN_SEC     = 30.0        # don't re-greet the same person within this time

# Extra / custom emotion → eye mood mappings (merged into roboeyes defaults)
EMOTION_TO_MOOD_EXTRA  = {}          # e.g. {"sleepy": "TIRED", "excited": "HAPPY"}

# Keyboard → emotion
KEY_EMOTIONS = {"1": "neutral", "2": "happy", "3": "curious", "4": "calm",
                "5": "confident", "6": "playful", "7": "warm", "8": "angry"}

# ── Window / HUD ────────────────────────────────────────────────────────────
EYES_W, EYES_H         = 640, 240    # eye canvas size
INFO_H                 = 76          # HUD strip height under the eyes
RENDER_FPS             = 60
SHOW_HUD               = True
NAME_HOLD_SEC          = 4.0         # how long "Hello, <name>!" stays on screen
WINDOW_TITLE           = "Robot — Eyes & Vision"

# ── Object detection (vision/object_detect.py — YOLO stub) ──────────────────
ENABLE_OBJECT_DETECTION = False      # needs _load_model() implemented in object_detect.py
OBJECT_MODEL_PATH      = "data/models/yolov8n.engine"
OBJECT_CONF            = 0.4
OBJECT_IOU             = 0.45
OBJECT_IMG_SIZE        = 640
OBJECT_INTERVAL_SEC    = 0.5         # run YOLO this often (it shares the GPU with faces)

# ── Legacy embedding.json loader (vision/embeddings_loader.py) ──────────────
# NOTE: embedding.json files hold DeepFace/VGG-Face vectors; the live recogniser
# uses InsightFace vectors. They are NOT comparable, so this is only a
# read-only inventory of the old database. Leave off unless you need it.
ENABLE_EMBEDDINGS_LOADER = False


# ════════════════════════════════════════════════════════════════════════════
#                        HOOKS — put your own logic here
# ════════════════════════════════════════════════════════════════════════════

def on_person_recognised(name: str) -> None:
    """Called once per greeting (respects GREET_COOLDOWN_SEC). Add TTS/LLM here."""
    log.info(f"[main] Recognised: {name}")


def on_face_appeared() -> None:
    log.info("[main] Face detected — tracking")


def on_face_lost() -> None:
    log.info("[main] Face lost — standby")


# ════════════════════════════════════════════════════════════════════════════
#                                  INTERNALS
# ════════════════════════════════════════════════════════════════════════════

def apply_config_overrides() -> types.ModuleType:
    """
    Push the SETTINGS above into the `config` module so FaceDetector,
    FaceRecogniser, FaceBox and EmbeddingsLoader (which all read `config`)
    see them. If config.py doesn't exist, a stand-in module is created.
    """
    try:
        import config as cfg
    except ImportError:
        log.warning("[main] config.py not found — using built-in defaults")
        cfg = types.ModuleType("config")
        sys.modules["config"] = cfg

    overrides = {
        "INSIGHTFACE_MODEL":      FACE_MODEL,
        "INSIGHTFACE_DET_SIZE":   FACE_DET_SIZE,
        "FACE_CONFIDENCE_THRESH": FACE_DETECT_CONF,
        "FACE_SIM_THRESHOLD":     FACE_MATCH_THRESHOLD,
        "FACE_MIN_SIZE":          FACE_MIN_SIZE_PX,
        "FACES_DIR":              FACES_DIR,
        "FACE_CACHE_FILE":        FACE_CACHE_FILE,
    }
    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)

    # Make sure paths always exist (absolute → independent of launch dir)
    if not hasattr(cfg, "FACES_DIR"):
        cfg.FACES_DIR = os.path.join(ROOT, "faces")
    if not hasattr(cfg, "FACE_CACHE_FILE"):
        cfg.FACE_CACHE_FILE = os.path.join(ROOT, ".face_cache.pkl")
    return cfg


def apply_eye_tweaks(rbe) -> None:
    """Write tweakable values into roboeyes_face_new's module globals.
    Its functions read these at call time, so no edits to that file are needed."""
    rbe.FPS            = RENDER_FPS
    rbe.EYE_TRAVEL_X   = EYE_TRAVEL_X
    rbe.EYE_TRAVEL_Y   = EYE_TRAVEL_Y
    rbe.DEAD_ZONE      = DEAD_ZONE
    rbe.TRACKING_GAIN  = TRACKING_GAIN
    rbe.INVERT_X       = INVERT_X
    rbe.INVERT_Y       = INVERT_Y
    rbe.CYAN           = EYE_COLOR
    for emo, mood in EMOTION_TO_MOOD_EXTRA.items():
        rbe.EMOTION_TO_MOOD[emo.lower()] = mood


class GazeSmoother:
    """
    Critically-damped spring (a.k.a. SmoothDamp) on the eye offset.
    Position AND velocity are carried from frame to frame, so a new/late/noisy
    detection only changes where the eyes are heading — never makes them stop
    or jump. Runs at render rate with the real frame time.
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
        if (target - cur > 0) == (out > target):      # don't overshoot
            out, vel = target, 0.0
        return out, vel

    def update(self, tx, ty, dt):
        dt = max(1e-3, min(dt, 0.05))
        self.x, self.vx = self._axis(self.x, tx, self.vx, dt)
        self.y, self.vy = self._axis(self.y, ty, self.vy, dt)
        return self.x, self.y


class CameraAdapter:
    """
    Makes the Camera singleton look like a cv2.VideoCapture
    (isOpened / read / release) — that is exactly what FaceTrackerThread expects.
    Also downscales frames and throttles how often the tracker pulls them.
    """

    def __init__(self, cam, process_width: int = 0, fps_limit: float = 0):
        self._cam = cam
        self._proc_w = process_width
        self._min_dt = (1.0 / fps_limit) if fps_limit and fps_limit > 0 else 0.0
        self._last_read = 0.0

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        if self._proc_w and frame.shape[1] != self._proc_w:
            scale = self._proc_w / frame.shape[1]
            frame = cv2.resize(frame, (self._proc_w, int(frame.shape[0] * scale)),
                               interpolation=cv2.INTER_AREA)
        return frame

    # cv2.VideoCapture-compatible surface ──────────────
    def isOpened(self) -> bool:
        return self._cam.is_open()

    def read(self):
        if self._min_dt:
            wait = self._min_dt - (time.time() - self._last_read)
            if wait > 0:
                time.sleep(wait)
        frame = self._cam.get_frame()
        self._last_read = time.time()
        if frame is None:
            time.sleep(0.01)
            return False, None
        return True, self._prep(frame)

    def release(self):
        try:
            self._cam.release()
        except Exception as e:
            log.warning(f"[main] camera release: {e}")

    # extra ────────────────────────────────────────────
    def latest(self):
        """Newest processed frame without throttling (for other consumers)."""
        frame = self._cam.get_frame()
        return None if frame is None else self._prep(frame)


class ObjectThread(threading.Thread):
    """Runs ObjectDetector on the newest frame at a fixed interval."""

    def __init__(self, detector, source: CameraAdapter, interval: float):
        super().__init__(daemon=True)
        self._det, self._src, self._interval = detector, source, interval
        self._running = True
        self._lock = threading.Lock()
        self._dets = []

    def run(self):
        while self._running:
            frame = self._src.latest()
            if frame is not None:
                try:
                    dets = self._det.detect(frame)
                    with self._lock:
                        self._dets = dets
                except Exception as e:
                    log.warning(f"[main] object detect error: {e}")
            time.sleep(self._interval)

    def get(self):
        with self._lock:
            return list(self._dets)

    def stop(self):
        self._running = False



class FastFaceDetector:
    """
    Wraps your FaceDetector for low-latency tracking.

    Your FaceDetector.detect() calls app.get(), which runs EVERY InsightFace model
    (detection + 3D/2D landmarks + gender/age + recognition) on every frame.
    Tracking only needs boxes, so here we call just the detection model, and the
    512-d embedding is computed lazily (see LazyFaceBox) on the recognition
    thread, only when the tracker actually asks to identify a face.
    """

    def __init__(self, inner):
        self._inner = inner
        self._app = inner.get_app()
        self._conf = getattr(inner, "_conf_thresh", 0.35)
        self._rec = self._app.models.get("recognition")
        self._last_faces = []
        self.last_ms = 0.0                       # smoothed detect time, shown in HUD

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
            log.warning(f"[main] fast detect error: {e}")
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
                boxes.append(LazyFaceBox(x1, y1, max(1, x2 - x1), max(1, y2 - y1),
                                         score, kps, frame, self._rec,
                                         bboxes[i].copy()))
        self._last_faces = boxes
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_ms = ms if self.last_ms == 0 else self.last_ms * 0.9 + ms * 0.1
        return boxes

    def release(self):
        self._inner.release()


def _make_lazy_facebox_class():
    from vision.face_detect import FaceBox

    class LazyFaceBox(FaceBox):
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
                    log.warning(f"[main] embedding failed: {e}")
            return self._normed_embedding

    return LazyFaceBox


LazyFaceBox = None   # created lazily so demo mode doesn't need insightface

def open_camera():
    """Open the CSI camera and wait for a real frame. Returns CameraAdapter or None."""
    from vision.camera import Camera
    try:
        cam = Camera.get_instance(
            sensor_id=CAMERA_SENSOR_ID, width=CAMERA_CAPTURE_WIDTH,
            height=CAMERA_CAPTURE_HEIGHT, fps=CAMERA_FPS, flip_method=CAMERA_FLIP)
    except Exception as e:
        log.error(f"[main] Camera open failed: {e}")
        return None

    adapter = CameraAdapter(cam, PROCESS_WIDTH, DETECT_FPS_LIMIT)
    log.info("[main] Waiting for first camera frame ...")
    t0 = time.time()
    while time.time() - t0 < CAMERA_WARMUP_SEC:
        frame = adapter.latest()
        if frame is not None:
            h, w = frame.shape[:2]
            log.info(f"[main] Camera ready — processing at {w}x{h}, "
                     f"brightness={frame.mean():.0f}")
            return adapter
        time.sleep(0.1)

    log.error("[main] Camera opened but produced no frames "
              "(check ribbon cable / other process using the camera).")
    adapter.release()
    return None


def parse_args():
    p = argparse.ArgumentParser(description="Robot eyes + vision launcher")
    p.add_argument("--demo", action="store_true", help="no camera / InsightFace; fake sweeping face")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--debug", action="store_true", help="open cv2 camera debug window")
    p.add_argument("--no-objects", action="store_true", help="disable object detection")
    p.add_argument("--run-seconds", type=float, default=0, help=argparse.SUPPRESS)  # for testing
    args, _ = p.parse_known_args()
    return args


# ════════════════════════════════════════════════════════════════════════════
#                                    MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    demo_forced = FORCE_DEMO_MODE or args.demo
    fullscreen  = START_FULLSCREEN or args.fullscreen
    show_debug  = START_WITH_CAMERA_DEBUG or args.debug
    want_objects = ENABLE_OBJECT_DETECTION and not args.no_objects

    cfg = apply_config_overrides()

    # roboeyes_face_new is imported AFTER overrides so its own `import config` sees them.
    import roboeyes_face_new as rbe
    apply_eye_tweaks(rbe)

    # ── pygame / eyes ────────────────────────────────────────────────
    pygame.init()
    canvas_w, canvas_h = EYES_W, EYES_H + INFO_H
    flags = pygame.FULLSCREEN if fullscreen else 0
    display = pygame.display.set_mode((0, 0) if fullscreen else (canvas_w, canvas_h), flags)
    pygame.display.set_caption(WINDOW_TITLE)
    screen   = pygame.Surface((canvas_w, canvas_h))
    eye_surf = pygame.Surface((EYES_W, EYES_H))

    eyes = rbe.RoboEyes(eye_surf)
    eyes.eye_l_width = eyes.eye_r_width   = EYE_WIDTH
    eyes.eye_l_height = eyes.eye_r_height = EYE_HEIGHT
    eyes.eye_l_radius = eyes.eye_r_radius = EYE_RADIUS
    eyes.space_between = EYE_SPACING
    eyes.LERP_POS, eyes.LERP_LID = EYE_LERP_POS, EYE_LERP_LID
    eyes.begin(EYES_W, EYES_H, RENDER_FPS)

    # ── vision stack ─────────────────────────────────────────────────
    source: CameraAdapter | None = None
    detector = recogniser = None
    demo = demo_forced

    if not demo:
        source = open_camera()
        if source is None:
            if ALLOW_DEMO_FALLBACK:
                log.warning("[main] → falling back to DEMO mode")
                demo = True
            else:
                pygame.quit()
                sys.exit("Camera unavailable and ALLOW_DEMO_FALLBACK is False")

    if not demo:
        try:
            from vision.face_detect import FaceDetector
            from vision.face_recognition import FaceRecogniser
            detector   = FaceDetector(cfg)
            recogniser = FaceRecogniser(cfg, detector)      # shares the InsightFace app
            try:
                import onnxruntime as ort
                provs = ort.get_available_providers()
                if "CUDAExecutionProvider" not in provs:
                    log.warning("[main] CUDAExecutionProvider NOT available (%s) — InsightFace is "
                                "running on CPU, which causes heavy lag. Install onnxruntime-gpu "
                                "for JetPack." % provs)
            except Exception:
                pass
            if FAST_TRACKING:
                global LazyFaceBox
                LazyFaceBox = _make_lazy_facebox_class()
                detector = FastFaceDetector(detector)
                log.info("[main] Fast tracking ON (detector-only per frame)")
            log.info(f"[main] Known people: {recogniser.known_people or 'none (add photos to faces/<name>/)'}")
        except Exception as e:
            import traceback; traceback.print_exc()
            log.error(f"[main] InsightFace load failed: {e}")
            if ALLOW_DEMO_FALLBACK:
                log.warning("[main] → falling back to DEMO mode")
                demo = True
                if source:
                    source.release(); source = None
            else:
                pygame.quit(); sys.exit(1)

    if demo:
        detector, recogniser = rbe._StubDetector(), rbe._StubRecogniser()
        cam_w, cam_h = rbe.CAM_W, rbe.CAM_H
    else:
        first = source.latest()
        cam_h, cam_w = first.shape[:2]

    # Optional legacy loader (inventory only)
    if ENABLE_EMBEDDINGS_LOADER:
        try:
            from vision.embeddings_loader import EmbeddingsLoader
            loader = EmbeddingsLoader(cfg.FACES_DIR)
            log.info(f"[main] Legacy embedding.json faces: {loader.names()}")
        except Exception as e:
            log.warning(f"[main] EmbeddingsLoader skipped: {e}")

    # Optional object detection
    obj_thread = None
    if want_objects and not demo:
        try:
            from vision.object_detect import ObjectDetector
            od = ObjectDetector(OBJECT_MODEL_PATH, OBJECT_CONF, OBJECT_IOU, "0", OBJECT_IMG_SIZE)
            od._load_model()                      # raises NotImplementedError until you fill it in
            obj_thread = ObjectThread(od, source, OBJECT_INTERVAL_SEC)
            obj_thread.start()
            log.info("[main] Object detection running")
        except NotImplementedError:
            log.warning("[main] Object detection enabled but ObjectDetector._load_model() "
                        "isn't implemented yet — skipping.")
        except Exception as e:
            log.warning(f"[main] Object detection disabled: {e}")

    # ── tracker thread (capture → detect → recognise → smooth) ───────
    tracker = rbe.FaceTrackerThread(
        source, detector, recogniser, cam_w, cam_h,
        recognition_interval=RECOGNITION_INTERVAL,
        lost_face_grace=LOST_FACE_GRACE,
        center_smooth_tau=CENTER_SMOOTH_TAU,
        velocity_tau=VELOCITY_TAU,
        max_extrapolation=MAX_EXTRAPOLATION,
        show_debug=show_debug,
    )
    tracker.start()

    # ── emotion plumbing ─────────────────────────────────────────────
    # One shared slot: keys, this loop AND BehaviourManager (rbe.eyes_set_emotion)
    # all write here, the render loop reads it every frame.
    def set_emotion(name: str):
        rbe.eyes_set_emotion(name)

    def get_emotion() -> str:
        return rbe._global_emotion_ref["value"]

    key_map = {}
    for k, emo in KEY_EMOTIONS.items():
        code = getattr(pygame, f"K_{k}", None)
        if code is not None:
            key_map[code] = emo

    set_emotion(WAKE_EMOTION)
    standby_mood = getattr(rbe, STANDBY_MOOD, rbe.TIRED)
    eyes.set_mood(standby_mood)
    eyes.set_autoblinker(rbe.ON, *STANDBY_BLINK_INTERVAL)
    eyes.set_idle_mode(rbe.ON, *STANDBY_WANDER)

    font   = pygame.font.SysFont("monospace", 13)
    font_b = pygame.font.SysFont("monospace", 13, bold=True)
    clock  = pygame.time.Clock()

    gaze = GazeSmoother(GAZE_SMOOTH_TIME, GAZE_MAX_SPEED)
    last_target = None
    last_frame_t = time.time()
    had_face, last_applied_emotion = False, ""
    greeted: dict[str, float] = {}
    last_name_ts, greet_until = 0.0, 0.0
    last_reload_check = time.time()
    reloading = False
    hud_on = SHOW_HUD
    t_start = time.time()

    mode_txt = "DEMO" if demo else "LIVE"
    log.info(f"[main] Running ({mode_txt}).  1-8 emotion | D debug | F fullscreen | "
             f"H HUD | R reload faces | ESC quit")

    def reload_faces():
        nonlocal reloading
        if reloading or demo:
            return
        reloading = True
        def work():
            nonlocal reloading
            try:
                recogniser.reload()
            except Exception as e:
                log.error(f"[main] reload failed: {e}")
            finally:
                reloading = False
        threading.Thread(target=work, daemon=True).start()

    running = True
    try:
        while running:
            now = time.time()
            dt = now - last_frame_t
            last_frame_t = now

            # ── events ───────────────────────────────────────────────
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key in key_map:
                        set_emotion(key_map[ev.key]); greet_until = 0.0
                    elif ev.key == pygame.K_d:
                        tracker.show_debug = not tracker.show_debug
                    elif ev.key == pygame.K_h:
                        hud_on = not hud_on
                    elif ev.key == pygame.K_r:
                        reload_faces()
                    elif ev.key == pygame.K_f:
                        fullscreen = not fullscreen
                        display = pygame.display.set_mode(
                            (0, 0) if fullscreen else (canvas_w, canvas_h),
                            pygame.FULLSCREEN if fullscreen else 0)

            if args.run_seconds and now - t_start > args.run_seconds:
                running = False

            # ── optional periodic face DB refresh ────────────────────
            if FACE_AUTO_RELOAD_SEC > 0 and not demo and now - last_reload_check > FACE_AUTO_RELOAD_SEC:
                last_reload_check = now
                # _load_known_faces() only re-encodes if the faces/ fingerprint changed
                threading.Thread(target=recogniser._load_known_faces, daemon=True).start()

            # ── tracker snapshot ─────────────────────────────────────
            st = tracker.get_state()
            face_present = st["face_present"]
            person_name, name_ts = st["person_name"], st["name_ts"]

            # ── wake / sleep transitions ─────────────────────────────
            if face_present and not had_face:
                eyes.suppress_idle(True)
                eyes.set_idle_mode(rbe.OFF)
                eyes.set_autoblinker(rbe.ON, *WAKE_BLINK_INTERVAL)
                eyes.blink()
                set_emotion(WAKE_EMOTION)
                gaze.snap(eyes._off_x, eyes._off_y)   # start from where the eyes really are
                last_target = None
                last_applied_emotion = ""          # force mood re-apply
                on_face_appeared()
            elif not face_present and had_face:
                eyes.suppress_idle(False)
                eyes.set_offset(0.0, 0.0)
                eyes.set_mood(standby_mood)
                eyes.set_idle_mode(rbe.ON, *STANDBY_WANDER)
                eyes.set_autoblinker(rbe.ON, *STANDBY_BLINK_INTERVAL)
                set_emotion(STANDBY_EMOTION)
                greet_until = 0.0
                on_face_lost()
            had_face = face_present

            # ── greeting on (new) recognition ────────────────────────
            if GREET_ON_RECOGNITION and person_name and name_ts > last_name_ts:
                last_name_ts = name_ts
                if now - greeted.get(person_name, 0.0) >= GREET_COOLDOWN_SEC:
                    greeted[person_name] = now
                    set_emotion(GREET_EMOTION)
                    greet_until = now + GREET_HOLD_SEC
                    on_person_recognised(person_name)
            if greet_until and now > greet_until:
                greet_until = 0.0
                if get_emotion() == GREET_EMOTION:
                    set_emotion(WAKE_EMOTION)

            # ── eye gaze ─────────────────────────────────────────────
            if face_present:
                if st["raw_face_count"] > 0 or last_target is None or not GAZE_HOLD_ON_MISS:
                    target = tracker.current_offset()
                    last_target = target
                else:                               # detector missed this frame → hold
                    target = last_target
            else:
                target, last_target = (0.0, 0.0), None
            eyes.set_offset(*gaze.update(target[0], target[1], dt))

            # ── emotion → mood (only on change) ──────────────────────
            emotion = get_emotion()
            if face_present and emotion != last_applied_emotion:
                eyes.set_mood(rbe.EMOTION_TO_MOOD.get(emotion, rbe.DEFAULT))
                anim = rbe.EMOTION_TO_ANIM.get(emotion)
                if anim == "laugh":      eyes.anim_laugh()
                elif anim == "confused": eyes.anim_confused()
                last_applied_emotion = emotion

            eyes.update()

            # ── render ───────────────────────────────────────────────
            screen.fill((8, 8, 8))
            screen.blit(eye_surf, (0, 0))

            if hud_on:
                pygame.draw.line(screen, (28, 28, 28), (0, EYES_H), (EYES_W, EYES_H))
                sy = EYES_H + 8

                fc_col = (0, 210, 80) if face_present else (60, 60, 60)
                screen.blit(font.render(f"faces: {st['raw_face_count']}", True, fc_col), (12, sy))

                if person_name and now - name_ts < NAME_HOLD_SEC:
                    t = font_b.render(f"Hello, {person_name}!", True, tuple(EYE_COLOR))
                    screen.blit(t, (EYES_W // 2 - t.get_width() // 2, sy))

                em = font.render(f"emotion: {emotion}", True, (100, 100, 100))
                screen.blit(em, (EYES_W - em.get_width() - 12, sy))

                screen.blit(font.render(
                    f"offset x:{eyes._toff_x:+.0f}  fps:{clock.get_fps():4.1f}  "
                    f"det:{getattr(detector, 'last_ms', 0):3.0f}ms  "
                    f"mode:{mode_txt}{'  (reloading faces…)' if reloading else ''}",
                    True, (60, 60, 80)), (12, sy + 18))

                if obj_thread is not None:
                    counts = {}
                    for d in obj_thread.get():
                        counts[d.label] = counts.get(d.label, 0) + 1
                    obj_line = ", ".join(f"{k}×{v}" for k, v in counts.items()) or "—"
                    screen.blit(font.render(f"objects: {obj_line}"[:78], True, (90, 90, 60)),
                                (12, sy + 36))

                screen.blit(font.render(
                    "1-8 emotion  D debug  F fullscreen  H hud  R reload faces  ESC quit",
                    True, (45, 45, 45)), (12, canvas_h - 16))

            # ── present (letterboxed if fullscreen) ──────────────────
            if fullscreen:
                dw, dh = display.get_size()
                sc = min(dw / canvas_w, dh / canvas_h)
                nw, nh = int(canvas_w * sc), int(canvas_h * sc)
                display.fill((0, 0, 0))
                display.blit(pygame.transform.smoothscale(screen, (nw, nh)),
                             ((dw - nw) // 2, (dh - nh) // 2))
            else:
                display.blit(screen, (0, 0))

            pygame.display.flip()
            clock.tick(RENDER_FPS)

    except KeyboardInterrupt:
        pass
    finally:
        log.info("[main] Shutting down ...")
        tracker.stop()
        if obj_thread:
            obj_thread.stop()
        tracker.join(timeout=2.0)
        if source:
            source.release()
        if HAS_CV2:
            try: cv2.destroyAllWindows()
            except Exception: pass
        try: detector.release()
        except Exception: pass
        pygame.quit()


if __name__ == "__main__":
    main()