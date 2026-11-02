"""
motion_executor.py
==================
Dual-arm gesture executor with:
  - True non-blocking play() via threading
  - Crossfade on gesture switch (no snap through neutral)
  - Per-side angle tracking for seamless transitions
  - Atomic set_both_arms() on every tick to keep arms in sync
"""

import os
import threading
import time
from typing import Dict, List, Optional, Callable

import yaml

from motion.servo_controller import ServoController
from motion.safety_limits import JOINT_LIMITS, JOINTS, mirror_angles

GESTURE_DIR   = os.path.join(os.path.dirname(__file__), "gesture")
CROSSFADE_SEC = 0.35   # seconds to blend captured pose → new gesture kf[0]


# ── Easing ───────────────────────────────────────────────────────────
def _ease_io(t):
    if t < 0.5: return 4*t*t*t
    p = 2*t-2;  return 0.5*p*p*p+1

def _ease_in(t):
    return t * t * t

def _lerp(a, b, t):
    return a + (b - a) * t

def _lerp_dict(d0, d1, t):
    return {j: _lerp(d0.get(j,0.0), d1.get(j,0.0), t) for j in JOINTS}


# ── Gesture ──────────────────────────────────────────────────────────
class Gesture:
    """Parses a dual-arm gesture YAML with right_joints / left_joints per keyframe."""

    def __init__(self, path: str):
        with open(path) as f:
            d = yaml.safe_load(f)

        self.name        = d["name"]
        self.description = d.get("description", "")
        self.loop        = d.get("loop", False)
        self.speed       = d.get("speed_multiplier", 1.0)
        self.keyframes   = d["keyframes"]
        self.duration    = self.keyframes[-1]["time"] / self.speed

        # Validate: every keyframe must have right_joints and left_joints
        for i, kf in enumerate(self.keyframes):
            if "right_joints" not in kf or "left_joints" not in kf:
                raise ValueError(
                    f"Gesture '{self.name}' keyframe {i} is missing "
                    f"'right_joints' or 'left_joints'. "
                    f"Old-style 'joints' key is no longer supported."
                )

    def angles_at(self, t: float) -> Dict[str, Dict[str, float]]:
        """
        Returns {"right": {...}, "left": {...}} at time t (real seconds).
        Left arm angles have shoulder_yaw automatically negated (mirroring).
        """
        t_sc = max(0.0, min(self.keyframes[-1]["time"], t * self.speed))

        kf0 = self.keyframes[0];  kf1 = self.keyframes[-1]
        for i in range(len(self.keyframes) - 1):
            if self.keyframes[i]["time"] <= t_sc <= self.keyframes[i+1]["time"]:
                kf0 = self.keyframes[i];  kf1 = self.keyframes[i+1];  break

        t0, t1 = kf0["time"], kf1["time"]
        alpha   = 0.0 if t1 == t0 else _ease_io((t_sc - t0) / (t1 - t0))

        right = {j: _lerp(kf0["right_joints"].get(j, 0.0),
                           kf1["right_joints"].get(j, 0.0), alpha)
                 for j in JOINTS}
        left_raw = {j: _lerp(kf0["left_joints"].get(j, 0.0),
                              kf1["left_joints"].get(j, 0.0), alpha)
                    for j in JOINTS}
        left = mirror_angles(left_raw)   # flip shoulder_yaw sign

        return {"right": right, "left": left}

    def start_pose(self) -> Dict[str, Dict[str, float]]:
        """Returns the mirrored angles at time=0 (kf[0])."""
        right = {j: self.keyframes[0]["right_joints"].get(j, 0.0) for j in JOINTS}
        left  = mirror_angles(
                    {j: self.keyframes[0]["left_joints"].get(j, 0.0) for j in JOINTS}
                )
        return {"right": right, "left": left}


# ── Motion Executor ──────────────────────────────────────────────────
class MotionExecutor:
    """
    Dual-arm gesture playback engine.

    Parameters
    ----------
    simulate : bool  — no hardware if True
    port : str       — ESP32 serial port
    tick_rate : float — Hz (default 50)
    on_frame_callback : callable(right_angles, left_angles)
        Called on every tick. Used by the 3D simulator.
    """

    def __init__(self,
                 simulate: bool = True,
                 port: str = "/dev/ttyUSB0",
                 tick_rate: float = 50.0,
                 on_frame_callback: Optional[Callable] = None):

        self.simulate  = simulate
        self.tick_rate = tick_rate
        self.dt        = 1.0 / tick_rate
        self.on_frame_callback = on_frame_callback

        self.servo = ServoController(port=port)
        if not self.simulate:
            if not self.servo.connect():
                print("[MotionExecutor] WARNING: ESP32 connect failed — "
                      "commands will be no-ops until reconnected.")

        # Last commanded angles per side (for crossfade capture)
        self._last: Dict[str, Dict[str, float]] = {
            "right": {j: 0.0 for j in JOINTS},
            "left":  {j: 0.0 for j in JOINTS},
        }

        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock   = threading.Lock()

        self._gestures: Dict[str, Gesture] = {}
        self._load_all()

    # ── Loading ──────────────────────────────────────────────────────
    def _load_all(self):
        if not os.path.isdir(GESTURE_DIR):
            print(f"[MotionExecutor] Gesture dir not found: {GESTURE_DIR}")
            return
        for fname in sorted(os.listdir(GESTURE_DIR)):
            if fname.endswith(".yaml"):
                path = os.path.join(GESTURE_DIR, fname)
                try:
                    g = Gesture(path)
                    self._gestures[g.name] = g
                    print(f"[MotionExecutor] Loaded '{g.name}'  ({g.duration:.1f}s)")
                except Exception as exc:
                    print(f"[MotionExecutor] Error loading {fname}: {exc}")

    def available_gestures(self) -> List[str]:
        return list(self._gestures.keys())

    # ── Internal playback loop ───────────────────────────────────────
    def _run(self, gesture: Gesture,
             from_r: Dict[str, float], from_l: Dict[str, float],
             cancel: threading.Event):
        """
        Runs one gesture to completion (or until cancel is set).

        Starts with a CROSSFADE_SEC blend from (from_r, from_l) → gesture kf[0],
        then plays the gesture normally.
        """
        start = gesture.start_pose()
        to_r  = start["right"]
        to_l  = start["left"]

        t = 0.0
        while not cancel.is_set():

            # ── Crossfade ─────────────────────────────────────────────
            if t < CROSSFADE_SEC:
                alpha = _ease_in(t / CROSSFADE_SEC)
                right = _lerp_dict(from_r, to_r, alpha)
                left  = _lerp_dict(from_l, to_l, alpha)

            # ── Normal playback ───────────────────────────────────────
            else:
                g_t = t - CROSSFADE_SEC
                if g_t >= gesture.duration:
                    if gesture.loop:
                        t = CROSSFADE_SEC   # restart without re-crossfading
                        continue
                    else:
                        # Drive to final pose then exit
                        poses = gesture.angles_at(gesture.duration)
                        self._push(poses["right"], poses["left"], cancel)
                        break
                poses = gesture.angles_at(g_t)
                right = poses["right"]
                left  = poses["left"]

            self._push(right, left, cancel)
            t += self.dt
            if not cancel.is_set():
                time.sleep(self.dt)

        print(f"[MotionExecutor] '{gesture.name}' done.")

    def _push(self, right: Dict[str, float], left: Dict[str, float],
              cancel: threading.Event):
        """Send both arm angles atomically and update _last."""
        if cancel.is_set():
            return
        if not self.simulate:
            self.servo.set_full_body_pose(right_angles=right, left_angles=left)
        with self._lock:
            self._last["right"] = dict(right)
            self._last["left"]  = dict(left)
        if self.on_frame_callback:
            self.on_frame_callback(right, left)
        if self.simulate:
            r_str = " ".join(f"{j[:3]}={v:+5.1f}" for j,v in right.items())
            l_str = " ".join(f"{j[:3]}={v:+5.1f}" for j,v in left.items())
            print(f"  R[{r_str}]  L[{l_str}]", end="\r")

    # ── Public API ───────────────────────────────────────────────────
    def play(self, name: str, blocking: bool = True):
        """
        Play a gesture.

        blocking=True  → caller waits until gesture finishes.
        blocking=False → returns immediately; runs in background thread.
                         A new play() call cancels the running gesture
                         and crossfades into the new one from wherever
                         both arms currently are.
        """
        if name not in self._gestures:
            print(f"[MotionExecutor] Unknown: '{name}'. "
                  f"Available: {self.available_gestures()}")
            return

        gesture = self._gestures[name]

        # Capture current pose before stopping previous thread
        with self._lock:
            from_r = dict(self._last["right"])
            from_l = dict(self._last["left"])

        # Cancel old thread
        if self._thread and self._thread.is_alive():
            self._cancel.set()
            self._thread.join(timeout=0.5)

        self._cancel = threading.Event()

        print(f"[MotionExecutor] → '{gesture.name}'  ({gesture.duration:.1f}s)")

        if blocking:
            self._run(gesture, from_r, from_l, self._cancel)
        else:
            self._thread = threading.Thread(
                target=self._run,
                args=(gesture, from_r, from_l, self._cancel),
                daemon=True,
                name=f"gesture-{name}"
            )
            self._thread.start()

    def stop(self):
        """Cancel current gesture and home both arms."""
        self._cancel.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        print("[MotionExecutor] Stopped — homing.")
        if not self.simulate:
            self.servo.home_all()
        with self._lock:
            self._last = {"right": {j:0.0 for j in JOINTS},
                          "left":  {j:0.0 for j in JOINTS}}

    def is_playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self):
        """Block until current non-blocking gesture finishes."""
        if self._thread:
            self._thread.join()

    def shutdown(self):
        self.stop()
        if not self.simulate:
            self.servo.close()

