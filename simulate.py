"""
simulate.py
===========
Dual-arm 3D matplotlib visualisation for the V2 robot.

Both arms hang straight down at rest (0° all joints).
Left arm is a physical mirror of the right — shoulder origin is at -SH_OFFSET on X,
and shoulder_yaw is negated so "forward swing" means the same physical direction
on both sides.

Keys:
  1 = Greet      2 = Explain     3 = Thinking    4 = Idle
  SPACE = Stop   Q = Quit

Run:
  python simulate.py
  python simulate.py -g greet
  python simulate.py --list
"""

import argparse
import math
import os
import sys
from typing import Dict

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import yaml

# ── Physical dimensions (mm) ─────────────────────────────────────────
ROBOT_H   = 1067.0
SH_H      = ROBOT_H * 0.75      # shoulder height  = 800 mm
UA_LEN    = ROBOT_H * 0.19      # upper arm        = 203 mm
FA_LEN    = ROBOT_H * 0.15      # forearm          = 160 mm
HAND_LEN  = ROBOT_H * 0.11      # hand             = 117 mm
SH_OFFSET = ROBOT_H * 0.08      # lateral offset   =  85 mm  (+X right, -X left)

# ── Timing ───────────────────────────────────────────────────────────
FPS           = 30
DT            = 1.0 / FPS
SMOOTH_ALPHA  = 0.20
CROSSFADE_SEC = 0.35

GESTURE_DIR = os.path.join(os.path.dirname(__file__), "motion", "gesture")
JOINTS      = ["shoulder_pitch", "shoulder_yaw", "elbow", "wrist"]

# Visual style per side
ARM_STYLE = {
    "right": {
        "upper":  {"color": "#0d0d0d", "lw": 9.0},
        "forearm":{"color": "#2a2a2a", "lw": 6.0},
        "hand":   {"color": "#505050", "lw": 3.5},
        "shadow": {"color": "0.65",    "lw": 1.2},
        "dots":   ["#000000", "#1a1a1a", "#3a3a3a", "#606060"],
        "label":  "RIGHT",
    },
    "left": {
        "upper":  {"color": "#003580", "lw": 9.0},   # dark blue — distinct
        "forearm":{"color": "#1a5aab", "lw": 6.0},
        "hand":   {"color": "#4a80c8", "lw": 3.5},
        "shadow": {"color": "0.72",    "lw": 1.0},
        "dots":   ["#002266", "#003580", "#1a5aab", "#4a80c8"],
        "label":  "LEFT",
    },
}


# ── Math helpers ─────────────────────────────────────────────────────
def _rot_axis(axis: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    k = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]], dtype=float)
    return np.eye(3) + math.sin(a)*K + (1 - math.cos(a))*(K @ K)

def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v

def _lerp(a, b, t): return a + (b - a) * t
def _ease_io(t):
    if t < 0.5: return 4*t*t*t
    p = 2*t-2;  return 0.5*p*p*p+1
def _ease_in(t): return t * t * t


# ── Forward kinematics ───────────────────────────────────────────────
def forward_kinematics(angles: Dict[str, float],
                       side: str = "right") -> Dict[str, np.ndarray]:
    """
    Compute world-space positions: shoulder, elbow, wrist, fingertip.

    side="right" → shoulder at +SH_OFFSET on X, yaw as-is.
    side="left"  → shoulder at -SH_OFFSET on X, yaw negated
                   (mirroring already applied in YAML / motion_executor;
                    we negate again here ONLY for the FK geometry so the
                    left arm physically mirrors the right in 3D space).

    REST (all 0°) → arm hangs straight DOWN (-Z). Matches real servo neutral.

    Conventions:
      shoulder_pitch > 0 → arm lifts upward
      shoulder_yaw   > 0 → arm swings forward (+Y)  [right arm]
                           arm swings forward (+Y)  [left arm, already negated]
      elbow          > 0 → forearm bends forward
      wrist          > 0 → hand tilts up
    """
    sp  = angles.get("shoulder_pitch", 0.0)
    sy  = angles.get("shoulder_yaw",   0.0)
    el  = angles.get("elbow",          0.0)
    wr  = angles.get("wrist",          0.0)

    x_sign = 1.0 if side == "right" else -1.0

    # Shoulder origin
    shoulder = np.array([x_sign * SH_OFFSET, 0.0, SH_H])

    # Pitch axis — lateral outward from spine (right: +X, left: -X)
    pitch_axis = np.array([x_sign, 0.0, 0.0])

    # Rest: arm hangs down
    rest      = np.array([0.0, 0.0, -1.0])
    upper_dir = _rot_axis(pitch_axis, sp) @ rest             # pitch: lifts arm
    upper_dir = _rot_axis(np.array([0.0, 0.0, 1.0]), sy) @ upper_dir  # yaw
    upper_dir = _norm(upper_dir)

    elbow_pos = shoulder + upper_dir * UA_LEN

    # Elbow hinge — in plane of upper_dir and robot forward (+Y)
    fwd = np.array([0.0, 1.0, 0.0])
    elbow_hinge = np.cross(upper_dir, fwd)
    if np.linalg.norm(elbow_hinge) < 1e-6:
        elbow_hinge = pitch_axis
    elbow_hinge = _norm(elbow_hinge)

    forearm_dir = _rot_axis(elbow_hinge, el) @ upper_dir
    forearm_dir = _norm(forearm_dir)

    wrist_pos = elbow_pos + forearm_dir * FA_LEN

    # Wrist hinge — same lateral axis in forearm frame
    wrist_hinge = np.cross(forearm_dir, fwd)
    if np.linalg.norm(wrist_hinge) < 1e-6:
        wrist_hinge = elbow_hinge
    wrist_hinge = _norm(wrist_hinge)

    hand_dir = _rot_axis(wrist_hinge, wr) @ forearm_dir
    hand_dir = _norm(hand_dir)

    tip_pos = wrist_pos + hand_dir * HAND_LEN

    return {"shoulder": shoulder, "elbow": elbow_pos,
            "wrist": wrist_pos,   "fingertip": tip_pos}


# ── Gesture player ────────────────────────────────────────────────────
MIRRORED_JOINTS = {"shoulder_yaw"}   # must match safety_limits.py

def _mirror(angles):
    return {j: (-v if j in MIRRORED_JOINTS else v) for j, v in angles.items()}


class GesturePlayer:
    def __init__(self, path: str):
        with open(path) as f:
            d = yaml.safe_load(f)
        self.name        = d["name"]
        self.description = d.get("description", "")
        self.loop        = d.get("loop", False)
        self.speed       = d.get("speed_multiplier", 1.0)
        self.keyframes   = d["keyframes"]
        self.duration    = self.keyframes[-1]["time"] / self.speed

    def angles_at(self, t: float) -> Dict[str, Dict[str, float]]:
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
        return {"right": right, "left": _mirror(left_raw)}

    def start_pose(self):
        right    = {j: self.keyframes[0]["right_joints"].get(j, 0.0) for j in JOINTS}
        left_raw = {j: self.keyframes[0]["left_joints"].get(j, 0.0) for j in JOINTS}
        return {"right": right, "left": _mirror(left_raw)}


def load_gestures():
    out = {}
    if not os.path.isdir(GESTURE_DIR):
        print(f"[Simulator] Gesture dir not found: {GESTURE_DIR}")
        return out
    for fname in sorted(os.listdir(GESTURE_DIR)):
        if fname.endswith(".yaml"):
            try:
                g = GesturePlayer(os.path.join(GESTURE_DIR, fname))
                out[g.name] = g
            except Exception as e:
                print(f"[Simulator] Cannot load {fname}: {e}")
    return out


# ── Static body ───────────────────────────────────────────────────────
def _draw_body(ax):
    W  = ROBOT_H * 0.12
    BZ = ROBOT_H * 0.45
    TZ = SH_H

    for sx in [-W, W]:
        ax.plot([sx,sx],[0,0],[BZ,TZ], color="0.58", lw=1.4, ls="--")
    for z in [BZ, TZ]:
        ax.plot([-W,W],[0,0],[z,z],   color="0.58", lw=1.4, ls="--")

    # Head
    HZ = ROBOT_H * 0.88;  HR = ROBOT_H * 0.075
    u  = np.linspace(0, 2*np.pi, 24)
    v  = np.linspace(0, np.pi,   14)
    xs = HR * np.outer(np.cos(u), np.sin(v))
    ys = HR * np.outer(np.sin(u), np.sin(v))
    zs = HR * np.outer(np.ones(len(u)), np.cos(v)) + HZ
    ax.plot_wireframe(xs, ys, zs, color="0.60", lw=0.35, alpha=0.55)

    # Spine + floor
    ax.plot([0,0],[0,0],[BZ,TZ],    color="0.38", lw=0.8, ls=":")
    ax.plot([-W*3,W*3],[0,0],[0,0], color="0.80", lw=0.7)

    # Rest-position guide lines (dashed) for both shoulders
    for side_sign in [1, -1]:
        sh_x  = side_sign * SH_OFFSET
        tip_z = SH_H - (UA_LEN + FA_LEN + HAND_LEN)
        ax.plot([sh_x, sh_x],[0,0],[SH_H, tip_z],
                color="0.82", lw=0.7, ls=":", alpha=0.7)


# ── Arm drawing helpers ───────────────────────────────────────────────
def _init_one_arm(ax, pts, side: str) -> dict:
    """Create line objects for one arm. Returns keyed dict."""
    st  = ARM_STYLE[side]
    sh  = pts["shoulder"]
    el  = pts["elbow"]
    wr  = pts["wrist"]
    ti  = pts["fingertip"]
    pfx = side[0]           # "r" or "l"
    lines = {}

    def seg(p0, p1, style, key):
        l, = ax.plot([p0[0],p1[0]], [p0[1],p1[1]], [p0[2],p1[2]],
                     solid_capstyle="round", **style)
        lines[key] = l

    def shadow(p0, p1, key):
        l, = ax.plot([p0[0],p1[0]], [p0[1],p1[1]], [0,0],
                     color=st["shadow"]["color"], lw=st["shadow"]["lw"],
                     ls="--", alpha=0.40)
        lines[key] = l

    shadow(sh, el, f"{pfx}_s_ua")
    shadow(el, wr, f"{pfx}_s_fa")
    shadow(wr, ti, f"{pfx}_s_hd")
    seg(sh, el, st["upper"],   f"{pfx}_upper")
    seg(el, wr, st["forearm"], f"{pfx}_forearm")
    seg(wr, ti, st["hand"],    f"{pfx}_hand")

    dot_colors = st["dots"]
    dot_sizes  = [65, 48, 36, 18]
    for (key, p), sz, col in zip(
            [("shoulder",sh),("elbow",el),("wrist",wr),("fingertip",ti)],
            dot_sizes, dot_colors):
        lines[f"{pfx}_{key}"] = ax.scatter(
            [p[0]], [p[1]], [p[2]], s=sz, color=col,
            zorder=6, edgecolors="white", linewidths=0.7)
    return lines


def _update_one_arm(lines, pts, side: str):
    pfx = side[0]
    sh  = pts["shoulder"]
    el  = pts["elbow"]
    wr  = pts["wrist"]
    ti  = pts["fingertip"]

    def upd(key, p0, p1):
        lines[key].set_data_3d([p0[0],p1[0]], [p0[1],p1[1]], [p0[2],p1[2]])

    upd(f"{pfx}_upper",   sh, el)
    upd(f"{pfx}_forearm", el, wr)
    upd(f"{pfx}_hand",    wr, ti)
    for sk,p0,p1 in [(f"{pfx}_s_ua",sh,el),(f"{pfx}_s_fa",el,wr),
                      (f"{pfx}_s_hd",wr,ti)]:
        lines[sk].set_data_3d([p0[0],p1[0]], [p0[1],p1[1]], [0,0])
    for key, p in [(f"{pfx}_shoulder",sh),(f"{pfx}_elbow",el),
                   (f"{pfx}_wrist",wr),   (f"{pfx}_fingertip",ti)]:
        lines[key]._offsets3d = ([p[0]], [p[1]], [p[2]])


# ── Main simulator ────────────────────────────────────────────────────
class ArmSimulator:

    KEY_MAP = {"1":"greet","2":"explain","3":"thinking","4":"ideal"}

    def __init__(self):
        self.gestures = load_gestures()

        # Smooth angles per side — start at 0° (arms hanging down)
        self._smooth = {
            "right": {j: 0.0 for j in JOINTS},
            "left":  {j: 0.0 for j in JOINTS},
        }

        # Gesture state
        self._gesture: GesturePlayer | None = None
        self._t       = 0.0
        self._playing = False

        # Crossfade state — per side
        self._cf_active = False
        self._cf_t      = 0.0
        self._cf_from   = {"right":{j:0.0 for j in JOINTS},
                           "left": {j:0.0 for j in JOINTS}}
        self._cf_to     = {"right":{j:0.0 for j in JOINTS},
                           "left": {j:0.0 for j in JOINTS}}

        self._build_figure()

    # ── Figure ───────────────────────────────────────────────────────
    def _build_figure(self):
        plt.style.use("grayscale")
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.patch.set_facecolor("#f0f0f0")

        # 3-D view — wider to fit both arms comfortably
        self.ax3d    = self.fig.add_axes([0.01, 0.09, 0.65, 0.85], projection="3d")
        self.ax_info = self.fig.add_axes([0.68, 0.09, 0.30, 0.85])
        self.ax_info.axis("off")

        self.fig.suptitle(
            "V2 Robot Dual-Arm Simulator  ·  3.5 ft Humanoid  ·  8 Servos",
            fontsize=11, fontweight="bold", y=0.98, fontfamily="monospace"
        )
        self.fig.text(
            0.5, 0.01,
            "1=Greet   2=Explain   3=Thinking   4=Idle   SPACE=Stop   Q=Quit",
            ha="center", fontsize=9, color="0.45", fontfamily="monospace"
        )

        self._setup_ax3d()
        _draw_body(self.ax3d)

        # Initialise both arms at rest (hanging down)
        pts_r = forward_kinematics(self._smooth["right"], "right")
        pts_l = forward_kinematics(self._smooth["left"],  "left")
        self._arm_lines = {}
        self._arm_lines.update(_init_one_arm(self.ax3d, pts_r, "right"))
        self._arm_lines.update(_init_one_arm(self.ax3d, pts_l, "left"))

        self._panel_txt = self._init_panel()

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._anim = animation.FuncAnimation(
            self.fig, self._tick, interval=int(1000/FPS), blit=False
        )

    def _setup_ax3d(self):
        ax = self.ax3d
        ax.set_facecolor("#e8e8e8")
        S  = ROBOT_H
        # Wide enough for both arms side by side
        ax.set_xlim(-S*0.50, S*0.50)
        ax.set_ylim(-S*0.25, S*0.35)
        ax.set_zlim(0, S*1.05)

        ax.set_xlabel("X lateral (mm)",  fontsize=7, color="0.50")
        ax.set_ylabel("Y forward (mm)",  fontsize=7, color="0.50")
        ax.set_zlabel("Z height  (mm)",  fontsize=7, color="0.50")
        ax.tick_params(labelsize=6, colors="0.55")

        # Front-centre view — see both arms symmetrically
        ax.view_init(elev=18, azim=-90)

        for hz in [SH_H, ROBOT_H*0.45]:
            ax.plot([-S*0.45, S*0.45],[0,0],[hz,hz],
                    color="0.83", lw=0.4, ls=":")

        ax.set_title(
            "BLACK = Right arm   BLUE = Left arm   "
            "Rest = straight down",
            fontsize=8, color="0.38", pad=5
        )

    # ── Info panel ───────────────────────────────────────────────────
    def _init_panel(self) -> dict:
        ax = self.ax_info
        T  = ax.transAxes
        txt = {}

        def head(y, s, color="0.12"):
            ax.text(0.03, y, s, transform=T, fontsize=9.5, fontweight="bold",
                    fontfamily="monospace", color=color)

        def row(y, label, key):
            ax.text(0.03, y, label, transform=T, fontsize=8,
                    fontfamily="monospace", color="0.45")
            txt[key] = ax.text(0.75, y, "+0.0°", transform=T, fontsize=8,
                               fontweight="bold", fontfamily="monospace",
                               color="0.10")

        # DOF legend
        head(0.97, "DOF LAYOUT  (per arm × 2)")
        dof = [
            "  Shoulder [DS3235 × 2]",
            "  ├─ Pitch  hang→raise   ch R:0 L:4",
            "  └─ Yaw    fwd/back     ch R:1 L:5",
            "  Elbow   [RDS3218]      ch R:2 L:6",
            "  └─ Bend  fwd",
            "  Wrist   [MG996R]       ch R:3 L:7",
            "  └─ Tilt  up/down",
        ]
        for i, ln in enumerate(dof):
            ax.text(0.03, 0.88 - i*0.044, ln, transform=T, fontsize=7.5,
                    fontfamily="monospace", color="0.43")

        # Right arm angles
        head(0.54, "RIGHT ARM  (black)", color="0.10")
        row(0.49, "  Pitch", "r_shoulder_pitch")
        row(0.44, "  Yaw  ", "r_shoulder_yaw")
        row(0.39, "  Elbow", "r_elbow")
        row(0.34, "  Wrist", "r_wrist")

        # Left arm angles
        head(0.28, "LEFT ARM  (blue)", color="0.10")
        row(0.23, "  Pitch", "l_shoulder_pitch")
        row(0.18, "  Yaw  ", "l_shoulder_yaw")
        row(0.13, "  Elbow", "l_elbow")
        row(0.08, "  Wrist", "l_wrist")

        # Crossfade indicator
        txt["cf_status"] = ax.text(
            0.03, 0.02, "", transform=T, fontsize=7.5,
            fontfamily="monospace", color="0.50", style="italic"
        )

        # Gesture name + time
        txt["gesture_name"] = ax.text(
            0.03, -0.04, "— idle —", transform=T,
            fontsize=10, fontweight="bold", fontfamily="monospace", color="0.10"
        )
        txt["time_str"] = ax.text(
            0.03, -0.10, "t = 0.00 s", transform=T,
            fontsize=8.5, fontfamily="monospace", color="0.45"
        )

        # Gestures menu
        head(-0.18, "GESTURES")
        km = {"greet":"1","explain":"2","thinking":"3","ideal":"4"}
        for i, name in enumerate(sorted(self.gestures.keys())):
            ax.text(0.03, -0.24 - i*0.055,
                    f"  [{km.get(name,'?')}] {name}",
                    transform=T, fontsize=8.5,
                    fontfamily="monospace", color="0.38")

        # Hardware chain
        head(-0.48, "CHAIN")
        ax.text(0.03, -0.54,
                "  RPi5/Jetson → ESP32\n"
                "  → PCA9685  → 8 Servos",
                transform=T, fontsize=7.5, fontfamily="monospace", color="0.45")

        return txt

    def _update_panel(self):
        for j in JOINTS:
            rk = f"r_{j}";  lk = f"l_{j}"
            if rk in self._panel_txt:
                self._panel_txt[rk].set_text(f"{self._smooth['right'][j]:+6.1f}°")
            if lk in self._panel_txt:
                self._panel_txt[lk].set_text(f"{self._smooth['left'][j]:+6.1f}°")

        name = self._gesture.name.upper() if self._gesture else "— IDLE —"
        self._panel_txt["gesture_name"].set_text(name)
        self._panel_txt["time_str"].set_text(f"t = {self._t:.2f} s")

        if self._cf_active:
            pct = min(100, int(self._cf_t / CROSSFADE_SEC * 100))
            bar = "█"*(pct//10) + "░"*(10 - pct//10)
            self._panel_txt["cf_status"].set_text(f"  blend [{bar}] {pct}%")
        else:
            self._panel_txt["cf_status"].set_text("")

    # ── Animation tick ───────────────────────────────────────────────
    def _tick(self, _frame):
        target = {s: dict(self._smooth[s]) for s in ("right","left")}

        if self._playing and self._gesture:

            # ── Crossfade ─────────────────────────────────────────────
            if self._cf_active:
                alpha = _ease_in(self._cf_t / CROSSFADE_SEC)
                for s in ("right","left"):
                    target[s] = {j: _lerp(self._cf_from[s].get(j,0.0),
                                          self._cf_to[s].get(j,0.0), alpha)
                                 for j in JOINTS}
                self._cf_t += DT
                if self._cf_t >= CROSSFADE_SEC:
                    self._cf_active = False
                    self._t         = 0.0

            # ── Normal playback ───────────────────────────────────────
            else:
                poses = self._gesture.angles_at(self._t)
                target["right"] = poses["right"]
                target["left"]  = poses["left"]
                self._t += DT

                if self._t > self._gesture.duration:
                    if self._gesture.loop:
                        self._t = 0.0
                    else:
                        self._playing = False
                        self._t = self._gesture.duration

        # EMA smooth both sides
        for s in ("right","left"):
            for j in JOINTS:
                self._smooth[s][j] = _lerp(
                    self._smooth[s][j], target[s].get(j, 0.0), SMOOTH_ALPHA
                )

        # FK + redraw both arms
        pts_r = forward_kinematics(self._smooth["right"], "right")
        pts_l = forward_kinematics(self._smooth["left"],  "left")
        _update_one_arm(self._arm_lines, pts_r, "right")
        _update_one_arm(self._arm_lines, pts_l, "left")
        self._update_panel()

    # ── Keyboard ─────────────────────────────────────────────────────
    def _on_key(self, event):
        if event.key in self.KEY_MAP:
            name = self.KEY_MAP[event.key]
            if name not in self.gestures:
                return
            new_g = self.gestures[name]
            start = new_g.start_pose()

            self._cf_from   = {s: dict(self._smooth[s]) for s in ("right","left")}
            self._cf_to     = {"right": start["right"], "left": start["left"]}
            self._cf_t      = 0.0
            self._cf_active = True
            self._gesture   = new_g
            self._t         = 0.0
            self._playing   = True
            print(f"[Simulator] → {name}")

        elif event.key == " ":
            self._cf_from   = {s: dict(self._smooth[s]) for s in ("right","left")}
            self._cf_to     = {"right":{j:0.0 for j in JOINTS},
                               "left": {j:0.0 for j in JOINTS}}
            self._cf_t      = 0.0
            self._cf_active = True
            self._playing   = False
            self._gesture   = None
            print("[Simulator] Stopped — blending to neutral")

        elif event.key in ("q","Q","escape"):
            plt.close("all");  sys.exit(0)

    def play_gesture(self, name: str):
        if name in self.gestures:
            g = self.gestures[name]
            self._cf_from   = {s: dict(self._smooth[s]) for s in ("right","left")}
            self._cf_to     = g.start_pose()
            self._cf_t      = 0.0
            self._cf_active = True
            self._gesture   = g
            self._t         = 0.0
            self._playing   = True

    def run(self):
        print("\n" + "═"*62)
        print("  V2 Robot — Dual-Arm 3D Simulator")
        print("═"*62)
        print(f"  Height      : {ROBOT_H:.0f} mm  (3.5 ft)")
        print(f"  Rest pose   : BOTH ARMS HANGING STRAIGHT DOWN")
        print(f"  Right arm   : BLACK  |  Left arm: BLUE")
        print(f"  Mirroring   : shoulder_yaw sign flipped on left")
        print(f"  Segments    : UA={UA_LEN:.0f}  FA={FA_LEN:.0f}  Hand={HAND_LEN:.0f} mm")
        print(f"  Servos      : 8 total  (ch 0-3 right, ch 4-7 left)")
        print(f"  Chain       : RPi5/Jetson → ESP32 → PCA9685 → Servos")
        print("─"*62)
        print("  1=Greet    2=Explain    3=Thinking    4=Idle")
        print("  SPACE=Stop    Q=Quit")
        print("  Switching mid-gesture blends smoothly — no neutral snap")
        print("═"*62 + "\n")
        plt.show()


# ── CLI ──────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="V2 Robot Dual-Arm 3D Simulator")
    p.add_argument("--gesture","-g", default=None)
    p.add_argument("--list",   "-l", action="store_true")
    args = p.parse_args()

    sim = ArmSimulator()
    if args.list:
        print("Available gestures:")
        for name, g in sim.gestures.items():
            print(f"  {name:<14} — {g.description}  ({g.duration:.1f}s)")
        sys.exit(0)
    if args.gesture:
        sim.play_gesture(args.gesture)
    sim.run()


if __name__ == "__main__":
    main()






# """
# simulate.py
# ===========
# 3D matplotlib visualisation of the V2 robot arm.

# Changes in this version
# -----------------------
# 1.  ARM REST = STRAIGHT DOWN (not T-pose).
#     At 0° on all joints the arm hangs along -Z, matching how a shoulder
#     servo sits when the robot stands upright.  This makes simulation
#     angles identical to real servo angles.

# 2.  CORRECT HINGE AXES for elbow and wrist.
#     With the arm hanging down the hinge axes are re-derived in the local
#     frame of each segment so elbow bends forward and wrist tilts correctly.

# 3.  CROSSFADE ON GESTURE SWITCH — no snap through neutral.
#     When a new gesture is triggered mid-play, the simulator captures the
#     current smooth angles and blends from them into the new gesture's
#     first keyframe over CROSSFADE_SEC seconds before running normally.

# Robot: 3.5 ft = 1067 mm
# 4-servo arm (right side):
#   shoulder_pitch  DS3235   ch0  — raises arm up from hanging (-Z → +X)
#   shoulder_yaw    DS3235   ch1  — swings arm forward/back in Y
#   elbow           RDS3218  ch2  — bends forearm forward
#   wrist           MG996R   ch3  — tilts hand up/down

# World frame:
#   +X = right of robot (lateral)
#   +Y = forward of robot
#   +Z = up

# Run:
#   python simulate.py              # interactive window
#   python simulate.py -g greet     # auto-play one gesture
#   python simulate.py --list       # list all gestures
# """

# import argparse
# import math
# import os
# import sys
# from typing import Dict

# import matplotlib
# matplotlib.use("TkAgg")          # change to "Qt5Agg" if TkAgg unavailable
# import matplotlib.pyplot as plt
# import matplotlib.animation as animation
# import numpy as np
# import yaml

# # ── Physical dimensions (mm) ─────────────────────────────────────────
# ROBOT_H   = 1067.0               # 3.5 ft total height
# SH_H      = ROBOT_H * 0.75      # shoulder joint height       = 800 mm
# UA_LEN    = ROBOT_H * 0.19      # upper arm  (shoulder→elbow) = 203 mm
# FA_LEN    = ROBOT_H * 0.15      # forearm    (elbow→wrist)    = 160 mm
# HAND_LEN  = ROBOT_H * 0.11      # hand       (wrist→tip)      = 117 mm
# SH_OFFSET = ROBOT_H * 0.08      # shoulder X from spine       =  85 mm

# # ── Timing ───────────────────────────────────────────────────────────
# FPS           = 30
# DT            = 1.0 / FPS
# SMOOTH_ALPHA  = 0.20             # EMA per-frame blend factor
# CROSSFADE_SEC = 0.35             # seconds to blend into new gesture

# GESTURE_DIR = os.path.join(os.path.dirname(__file__), "motion", "gesture")
# JOINTS      = ["shoulder_pitch", "shoulder_yaw", "elbow", "wrist"]


# # ── Math helpers ─────────────────────────────────────────────────────
# def _rot_axis(axis: np.ndarray, deg: float) -> np.ndarray:
#     """Rodrigues rotation of angle deg° around unit-vector axis."""
#     a = math.radians(deg)
#     k = axis / (np.linalg.norm(axis) + 1e-12)
#     K = np.array([[    0, -k[2],  k[1]],
#                   [ k[2],     0, -k[0]],
#                   [-k[1],  k[0],     0]], dtype=float)
#     return np.eye(3) + math.sin(a)*K + (1.0 - math.cos(a))*(K @ K)

# def _norm(v: np.ndarray) -> np.ndarray:
#     n = np.linalg.norm(v)
#     return v / n if n > 1e-9 else v

# def _lerp(a, b, t):
#     return a + (b - a) * t

# def _ease_io(t):
#     if t < 0.5: return 4*t*t*t
#     p = 2*t-2;  return 0.5*p*p*p+1

# def _ease_in(t):
#     return t * t * t


# # ── Forward kinematics ───────────────────────────────────────────────
# def forward_kinematics(angles: Dict[str, float]) -> Dict[str, np.ndarray]:
#     """
#     Compute world-space 3-D positions:
#         shoulder, elbow, wrist, fingertip

#     REST POSITION (all angles = 0):
#         Arm hangs straight DOWN along -Z from the shoulder.
#         This matches the real servo neutral (no command applied).

#     Angle conventions:
#         shoulder_pitch > 0  → arm swings upward   (from -Z toward +X)
#         shoulder_yaw   > 0  → arm swings forward  (toward +Y)
#         elbow          > 0  → forearm bends forward/up (away from body)
#         wrist          > 0  → hand tilts upward
#     """
#     sp = angles.get("shoulder_pitch", 0.0)
#     sy = angles.get("shoulder_yaw",   0.0)
#     el = angles.get("elbow",          0.0)
#     wr = angles.get("wrist",          0.0)

#     # ── Shoulder joint origin ─────────────────────────────────────────
#     shoulder = np.array([SH_OFFSET, 0.0, SH_H])

#     # ── Upper arm ─────────────────────────────────────────────────────
#     # REST direction: arm points straight DOWN (-Z).
#     # shoulder_pitch rotates around the lateral axis (+X-axis of robot)
#     #   → positive pitch lifts arm forward/upward (away from -Z toward +Y/+Z)
#     # shoulder_yaw rotates around the vertical axis (+Z-axis)
#     #   → positive yaw swings arm toward +Y (forward)
#     #
#     # Application order: yaw first (in world frame), then pitch
#     # This matches the physical 2-DOF gimbal mount order on the robot.

#     rest = np.array([0.0, 0.0, -1.0])           # arm hangs DOWN at 0°

#     # Pitch axis = robot's +X (lateral right)
#     pitch_axis = np.array([1.0, 0.0, 0.0])
#     upper_dir  = _rot_axis(pitch_axis, sp) @ rest

#     # Yaw axis = world +Z (up)
#     yaw_axis  = np.array([0.0, 0.0, 1.0])
#     upper_dir = _rot_axis(yaw_axis, sy) @ upper_dir
#     upper_dir = _norm(upper_dir)

#     elbow_pos = shoulder + upper_dir * UA_LEN

#     # ── Forearm — elbow 1-DOF ─────────────────────────────────────────
#     # The elbow hinge bends the forearm in the plane that contains
#     # upper_dir and the robot's forward direction (+Y).
#     # Hinge axis = cross(upper_dir, forward_Y) — lies laterally
#     # so positive elbow bends forearm forward/away from body.
#     fwd = np.array([0.0, 1.0, 0.0])             # robot forward
#     elbow_hinge = np.cross(upper_dir, fwd)
#     if np.linalg.norm(elbow_hinge) < 1e-6:
#         # Degenerate (arm pointing exactly forward): fall back to lateral
#         elbow_hinge = np.array([1.0, 0.0, 0.0])
#     elbow_hinge = _norm(elbow_hinge)

#     forearm_dir = _rot_axis(elbow_hinge, el) @ upper_dir
#     forearm_dir = _norm(forearm_dir)

#     wrist_pos = elbow_pos + forearm_dir * FA_LEN

#     # ── Hand — wrist 1-DOF ────────────────────────────────────────────
#     # Wrist hinge same lateral axis as elbow hinge (re-computed in
#     # the forearm's local frame for correctness).
#     wrist_hinge = np.cross(forearm_dir, fwd)
#     if np.linalg.norm(wrist_hinge) < 1e-6:
#         wrist_hinge = elbow_hinge
#     wrist_hinge = _norm(wrist_hinge)

#     hand_dir = _rot_axis(wrist_hinge, wr) @ forearm_dir
#     hand_dir = _norm(hand_dir)

#     tip_pos = wrist_pos + hand_dir * HAND_LEN

#     return {
#         "shoulder":  shoulder,
#         "elbow":     elbow_pos,
#         "wrist":     wrist_pos,
#         "fingertip": tip_pos,
#     }


# # ── Gesture loading ───────────────────────────────────────────────────
# class GesturePlayer:
#     def __init__(self, path: str):
#         with open(path) as f:
#             d = yaml.safe_load(f)
#         self.name        = d["name"]
#         self.description = d.get("description", "")
#         self.loop        = d.get("loop", False)
#         self.speed       = d.get("speed_multiplier", 1.0)
#         self.keyframes   = d["keyframes"]
#         self.duration    = self.keyframes[-1]["time"] / self.speed

#     def angles_at(self, t: float) -> Dict[str, float]:
#         t_sc = max(0.0, min(self.keyframes[-1]["time"], t * self.speed))
#         kf0 = self.keyframes[0];  kf1 = self.keyframes[-1]
#         for i in range(len(self.keyframes) - 1):
#             if self.keyframes[i]["time"] <= t_sc <= self.keyframes[i+1]["time"]:
#                 kf0 = self.keyframes[i];  kf1 = self.keyframes[i+1];  break
#         t0, t1 = kf0["time"], kf1["time"]
#         alpha = 0.0 if t1 == t0 else _ease_io((t_sc - t0) / (t1 - t0))
#         return {j: _lerp(kf0["joints"].get(j, 0.0),
#                           kf1["joints"].get(j, 0.0), alpha)
#                 for j in JOINTS}


# def load_gestures() -> Dict[str, GesturePlayer]:
#     out = {}
#     if not os.path.isdir(GESTURE_DIR):
#         print(f"[Simulator] Gesture dir not found: {GESTURE_DIR}")
#         return out
#     for fname in sorted(os.listdir(GESTURE_DIR)):
#         if fname.endswith(".yaml"):
#             try:
#                 g = GesturePlayer(os.path.join(GESTURE_DIR, fname))
#                 out[g.name] = g
#             except Exception as e:
#                 print(f"[Simulator] Cannot load {fname}: {e}")
#     return out


# # ── Static body drawing ───────────────────────────────────────────────
# def _draw_body(ax):
#     W  = ROBOT_H * 0.12          # torso half-width
#     BZ = ROBOT_H * 0.45          # waist height
#     TZ = SH_H                    # shoulder / torso top

#     # Torso outline
#     for sx in [-W, W]:
#         ax.plot([sx, sx], [0, 0], [BZ, TZ], color="0.60", lw=1.4, ls="--")
#     for z in [BZ, TZ]:
#         ax.plot([-W, W], [0, 0], [z, z],    color="0.60", lw=1.4, ls="--")

#     # Head (wireframe sphere)
#     HZ = ROBOT_H * 0.88;  HR = ROBOT_H * 0.075
#     u  = np.linspace(0, 2*np.pi, 24)
#     v  = np.linspace(0, np.pi,   14)
#     xs = HR * np.outer(np.cos(u), np.sin(v))
#     ys = HR * np.outer(np.sin(u), np.sin(v))
#     zs = HR * np.outer(np.ones(len(u)), np.cos(v)) + HZ
#     ax.plot_wireframe(xs, ys, zs, color="0.65", lw=0.35, alpha=0.5)

#     # Spine and floor
#     ax.plot([0, 0], [0, 0], [BZ, TZ],         color="0.40", lw=0.8,  ls=":")
#     ax.plot([-W*2, W*2], [0, 0], [0, 0],       color="0.82", lw=0.6)

#     # Neutral arm position guide (dashed line straight down from shoulder)
#     sh = np.array([SH_OFFSET, 0.0, SH_H])
#     arm_tip = sh + np.array([0.0, 0.0, -1.0]) * (UA_LEN + FA_LEN + HAND_LEN)
#     ax.plot([sh[0], arm_tip[0]], [sh[1], arm_tip[1]], [sh[2], arm_tip[2]],
#             color="0.80", lw=0.8, ls=":", alpha=0.6)


# # ── Main simulator ────────────────────────────────────────────────────
# class ArmSimulator:

#     KEY_MAP = {"1": "greet", "2": "explain", "3": "thinking", "4": "ideal"}

#     def __init__(self):
#         self.gestures = load_gestures()

#         # All joints start at 0° → arm hangs straight down
#         self._smooth  = {j: 0.0 for j in JOINTS}

#         # Gesture playback state
#         self._gesture: GesturePlayer | None = None
#         self._t         = 0.0        # gesture clock
#         self._playing   = False

#         # Crossfade state
#         self._cf_active  = False     # True while blend is running
#         self._cf_t       = 0.0       # time within crossfade [0, CROSSFADE_SEC]
#         self._cf_from    = {j: 0.0 for j in JOINTS}   # captured pose at switch
#         self._cf_to      = {j: 0.0 for j in JOINTS}   # gesture kf[0]

#         self._build_figure()

#     # ── Figure ───────────────────────────────────────────────────────
#     def _build_figure(self):
#         plt.style.use("grayscale")
#         self.fig = plt.figure(figsize=(13, 8))
#         self.fig.patch.set_facecolor("#f2f2f2")

#         self.ax3d    = self.fig.add_axes([0.02, 0.09, 0.62, 0.85], projection="3d")
#         self.ax_info = self.fig.add_axes([0.66, 0.09, 0.32, 0.85])
#         self.ax_info.axis("off")

#         self.fig.suptitle(
#             "V2 Robot Arm Simulator  ·  3.5 ft Humanoid  ·  4-Servo Arm  "
#             "(arm-down rest)",
#             fontsize=11, fontweight="bold", y=0.98, fontfamily="monospace"
#         )
#         self.fig.text(
#             0.5, 0.01,
#             "1=Greet   2=Explain   3=Thinking   4=Idle   "
#             "SPACE=Stop   Q=Quit",
#             ha="center", fontsize=9, color="0.45", fontfamily="monospace"
#         )

#         self._setup_ax3d()
#         _draw_body(self.ax3d)

#         pts = forward_kinematics(self._smooth)
#         self._arm_lines = self._init_arm(pts)
#         self._arm_dots  = self._init_dots(pts)
#         self._panel_txt = self._init_panel()

#         self.fig.canvas.mpl_connect("key_press_event", self._on_key)
#         self._anim = animation.FuncAnimation(
#             self.fig, self._tick, interval=int(1000 / FPS), blit=False
#         )

#     def _setup_ax3d(self):
#         ax = self.ax3d
#         ax.set_facecolor("#eaeaea")
#         S = ROBOT_H

#         # View bounds — arm hangs below shoulder so include negative Z range
#         ax.set_xlim(-S * 0.05, S * 0.60)
#         ax.set_ylim(-S * 0.20, S * 0.30)
#         ax.set_zlim(0, S * 1.05)

#         ax.set_xlabel("X  lateral (mm)",  fontsize=7, color="0.50")
#         ax.set_ylabel("Y  forward (mm)",  fontsize=7, color="0.50")
#         ax.set_zlabel("Z  height  (mm)",  fontsize=7, color="0.50")
#         ax.tick_params(labelsize=6, colors="0.55")

#         # View angle: slightly elevated and from the front-right
#         ax.view_init(elev=15, azim=-55)

#         # Height reference lines
#         for hz in [SH_H, ROBOT_H * 0.45, SH_H - (UA_LEN + FA_LEN + HAND_LEN)]:
#             ax.plot([-S*0.05, S*0.5], [0, 0], [hz, hz],
#                     color="0.82", lw=0.4, ls=":")

#         ax.set_title(
#             f"Rest = arm DOWN  |  shoulder_pitch=0 → hanging  |  "
#             f"UA={UA_LEN:.0f}  FA={FA_LEN:.0f}  Hand={HAND_LEN:.0f} mm",
#             fontsize=7.5, color="0.40", pad=5
#         )

#     # ── Arm geometry ─────────────────────────────────────────────────
#     def _init_arm(self, pts) -> dict:
#         sh, el, wr, ti = pts["shoulder"], pts["elbow"], pts["wrist"], pts["fingertip"]
#         lines = {}

#         def seg(p0, p1, lw, col, key):
#             l, = self.ax3d.plot(
#                 [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
#                 color=col, lw=lw, solid_capstyle="round"
#             )
#             lines[key] = l

#         def shadow(p0, p1, key):
#             l, = self.ax3d.plot(
#                 [p0[0], p1[0]], [p0[1], p1[1]], [0, 0],
#                 color="0.72", lw=1.0, ls="--", alpha=0.40
#             )
#             lines[key] = l

#         # Floor shadows
#         shadow(sh, el, "s_ua");  shadow(el, wr, "s_fa");  shadow(wr, ti, "s_hd")

#         # Arm links — thicker = heavier / closer to body
#         seg(sh, el, 9.0, "#0f0f0f", "upper")    # upper arm  — thickest
#         seg(el, wr, 6.0, "#303030", "forearm")  # forearm
#         seg(wr, ti, 3.5, "#585858", "hand")     # hand — thinnest

#         return lines

#     def _init_dots(self, pts) -> dict:
#         spec = [
#             ("shoulder",  65, "#000000"),
#             ("elbow",     48, "#222222"),
#             ("wrist",     36, "#484848"),
#             ("fingertip", 18, "#686868"),
#         ]
#         dots = {}
#         for key, sz, col in spec:
#             p = pts[key]
#             dots[key] = self.ax3d.scatter(
#                 [p[0]], [p[1]], [p[2]],
#                 s=sz, color=col, zorder=6,
#                 edgecolors="white", linewidths=0.7
#             )
#         return dots

#     def _update_arm(self, pts):
#         sh, el, wr, ti = pts["shoulder"], pts["elbow"], pts["wrist"], pts["fingertip"]

#         def upd(key, p0, p1):
#             self._arm_lines[key].set_data_3d(
#                 [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]]
#             )

#         upd("upper",  sh, el)
#         upd("forearm",el, wr)
#         upd("hand",   wr, ti)

#         # Shadows — keep Z=0
#         for sk, p0, p1 in [("s_ua", sh, el), ("s_fa", el, wr), ("s_hd", wr, ti)]:
#             self._arm_lines[sk].set_data_3d(
#                 [p0[0], p1[0]], [p0[1], p1[1]], [0, 0]
#             )

#         for key, p in [("shoulder", sh), ("elbow", el),
#                        ("wrist", wr), ("fingertip", ti)]:
#             self._arm_dots[key]._offsets3d = ([p[0]], [p[1]], [p[2]])

#     # ── Info panel ───────────────────────────────────────────────────
#     def _init_panel(self) -> dict:
#         ax = self.ax_info
#         T  = ax.transAxes
#         txt = {}

#         def head(y, s):
#             ax.text(0.05, y, s, transform=T, fontsize=9.5, fontweight="bold",
#                     fontfamily="monospace", color="0.15")

#         def row(y, label, key):
#             ax.text(0.05, y, label, transform=T, fontsize=8.5,
#                     fontfamily="monospace", color="0.45")
#             txt[key] = ax.text(0.68, y, "+0.0°", transform=T, fontsize=8.5,
#                                fontweight="bold", fontfamily="monospace",
#                                color="0.10")

#         # DOF diagram
#         head(0.97, "ARM DOF LAYOUT")
#         dof = [
#             "  Shoulder  [2 DOF — DS3235]",
#             "  ├─ Pitch  (hang→raise)  ch 0",
#             "  └─ Yaw    (fwd/back)    ch 1",
#             "  Elbow     [1 DOF — RDS3218]",
#             "  └─ Bend   (fwd)         ch 2",
#             "  Wrist     [1 DOF — MG996R]",
#             "  └─ Tilt   (up/down)     ch 3",
#         ]
#         for i, ln in enumerate(dof):
#             ax.text(0.05, 0.88 - i*0.047, ln, transform=T, fontsize=7.5,
#                     fontfamily="monospace", color="0.42")

#         # Live angles
#         head(0.54, "LIVE ANGLES")
#         row(0.48, "  Shoulder Pitch", "shoulder_pitch")
#         row(0.43, "  Shoulder Yaw  ", "shoulder_yaw")
#         row(0.38, "  Elbow         ", "elbow")
#         row(0.33, "  Wrist         ", "wrist")

#         # Crossfade indicator
#         txt["cf_status"] = ax.text(
#             0.05, 0.27, "", transform=T, fontsize=7.5,
#             fontfamily="monospace", color="0.50", style="italic"
#         )

#         # Segment lengths
#         head(0.22, "SEGMENTS (mm)")
#         for i, (nm, val) in enumerate([("Upper arm", UA_LEN),
#                                         ("Forearm",   FA_LEN),
#                                         ("Hand",      HAND_LEN)]):
#             ax.text(0.05, 0.17 - i*0.052,
#                     f"  {nm:<12} {val:5.0f}",
#                     transform=T, fontsize=8, fontfamily="monospace", color="0.45")

#         # Gesture menu
#         head(0.02, "GESTURES")
#         km = {"greet":"1","explain":"2","thinking":"3","ideal":"4"}
#         for i, name in enumerate(sorted(self.gestures.keys())):
#             ax.text(0.05, -0.04 - i*0.055,
#                     f"  [{km.get(name,'?')}]  {name}",
#                     transform=T, fontsize=8.5, fontfamily="monospace",
#                     color="0.38")

#         # Status
#         txt["gesture_name"] = ax.text(
#             0.05, -0.28, "— idle —", transform=T,
#             fontsize=10, fontweight="bold", fontfamily="monospace", color="0.10"
#         )
#         txt["time_str"] = ax.text(
#             0.05, -0.34, "t = 0.00 s", transform=T,
#             fontsize=8.5, fontfamily="monospace", color="0.45"
#         )

#         # Hardware chain
#         head(-0.42, "HARDWARE CHAIN")
#         ax.text(0.05, -0.48,
#                 "  RPi5/Jetson → ESP32\n"
#                 "  → PCA9685  → Servos",
#                 transform=T, fontsize=7.5, fontfamily="monospace", color="0.45")

#         return txt

#     def _update_panel(self):
#         for j in JOINTS:
#             if j in self._panel_txt:
#                 self._panel_txt[j].set_text(f"{self._smooth[j]:+6.1f}°")

#         name = self._gesture.name.upper() if self._gesture else "— IDLE —"
#         self._panel_txt["gesture_name"].set_text(name)
#         self._panel_txt["time_str"].set_text(f"t = {self._t:.2f} s")

#         # Show crossfade progress bar
#         if self._cf_active:
#             pct = min(100, int(self._cf_t / CROSSFADE_SEC * 100))
#             bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
#             self._panel_txt["cf_status"].set_text(f"  blend [{bar}] {pct}%")
#         else:
#             self._panel_txt["cf_status"].set_text("")

#     # ── Animation tick ───────────────────────────────────────────────
#     def _tick(self, _frame):
#         target = dict(self._smooth)  # default: hold current pose

#         if self._playing and self._gesture:

#             # ── Crossfade phase ───────────────────────────────────────
#             if self._cf_active:
#                 alpha = _ease_in(self._cf_t / CROSSFADE_SEC)
#                 target = {
#                     j: _lerp(self._cf_from.get(j, 0.0),
#                               self._cf_to.get(j, 0.0), alpha)
#                     for j in JOINTS
#                 }
#                 self._cf_t += DT
#                 if self._cf_t >= CROSSFADE_SEC:
#                     self._cf_active = False   # crossfade complete
#                     self._t         = 0.0     # gesture clock starts now

#             # ── Normal playback phase ─────────────────────────────────
#             else:
#                 target = self._gesture.angles_at(self._t)
#                 self._t += DT

#                 if self._t > self._gesture.duration:
#                     if self._gesture.loop:
#                         self._t = 0.0
#                     else:
#                         self._playing = False
#                         self._t       = self._gesture.duration

#         # EMA smooth toward target
#         for j in JOINTS:
#             self._smooth[j] = _lerp(self._smooth[j],
#                                      target.get(j, 0.0),
#                                      SMOOTH_ALPHA)

#         pts = forward_kinematics(self._smooth)
#         self._update_arm(pts)
#         self._update_panel()

#     # ── Keyboard input ───────────────────────────────────────────────
#     def _on_key(self, event):
#         if event.key in self.KEY_MAP:
#             name = self.KEY_MAP[event.key]
#             if name not in self.gestures:
#                 return

#             # Capture the CURRENT smooth angles — no snap through neutral
#             captured = dict(self._smooth)

#             new_g   = self.gestures[name]
#             kf0_pos = new_g.keyframes[0]["joints"]

#             # Set up crossfade
#             self._cf_from   = captured
#             self._cf_to     = {j: kf0_pos.get(j, 0.0) for j in JOINTS}
#             self._cf_t      = 0.0
#             self._cf_active = True

#             # Switch gesture
#             self._gesture = new_g
#             self._t       = 0.0
#             self._playing = True
#             print(f"[Simulator] → {name}  (crossfade from current pose)")

#         elif event.key == " ":
#             # Crossfade back to neutral
#             self._cf_from   = dict(self._smooth)
#             self._cf_to     = {j: 0.0 for j in JOINTS}
#             self._cf_t      = 0.0
#             self._cf_active = True
#             self._playing   = False
#             self._gesture   = None
#             print("[Simulator] Stopped — blending to neutral")

#         elif event.key in ("q", "Q", "escape"):
#             plt.close("all");  sys.exit(0)

#     # ── Public helpers ───────────────────────────────────────────────
#     def play_gesture(self, name: str):
#         """Programmatically start a gesture (used from CLI --gesture)."""
#         if name in self.gestures:
#             self._cf_from   = dict(self._smooth)
#             g               = self.gestures[name]
#             self._cf_to     = {j: g.keyframes[0]["joints"].get(j,0.0) for j in JOINTS}
#             self._cf_t      = 0.0
#             self._cf_active = True
#             self._gesture   = g
#             self._t         = 0.0
#             self._playing   = True

#     def run(self):
#         print("\n" + "═" * 58)
#         print("  V2 Robot Arm — 3D Simulator")
#         print("═" * 58)
#         print(f"  Height      :  {ROBOT_H:.0f} mm  (3.5 ft)")
#         print(f"  Rest pose   :  ARM HANGING STRAIGHT DOWN  (0° all joints)")
#         print(f"  Upper arm   :  {UA_LEN:.0f} mm  (19% of height)")
#         print(f"  Forearm     :  {FA_LEN:.0f} mm  (15% of height)")
#         print(f"  Hand        :  {HAND_LEN:.0f} mm  (11% of height)")
#         print(f"  Chain       :  RPi5/Jetson → ESP32 → PCA9685 → Servos")
#         print("─" * 58)
#         print("  1=Greet   2=Explain   3=Thinking   4=Idle")
#         print("  SPACE=Stop    Q=Quit")
#         print("  Switching gestures mid-play blends smoothly (no neutral snap)")
#         print("═" * 58 + "\n")
#         plt.show()


# # ── CLI ──────────────────────────────────────────────────────────────
# def main():
#     p = argparse.ArgumentParser(description="V2 Robot Arm 3D Simulator")
#     p.add_argument("--gesture", "-g", default=None,
#                    help="Auto-play a gesture on launch")
#     p.add_argument("--list", "-l", action="store_true",
#                    help="List gestures and exit")
#     args = p.parse_args()

#     sim = ArmSimulator()

#     if args.list:
#         print("Available gestures:")
#         for name, g in sim.gestures.items():
#             print(f"  {name:<14} — {g.description}  ({g.duration:.1f}s)")
#         sys.exit(0)

#     if args.gesture:
#         sim.play_gesture(args.gesture)

#     sim.run()


# if __name__ == "__main__":
#     main()

