"""
safety_limits.py
================
Hardware joint limits for the V2 dual-arm robot with Waist.

Robot Joint Layout:
  Waist   — 1 DOF  RDS5160 (60kg) — torso rotation (pan/yaw)
  Arm DOF (4 servos per arm = 8 arm servos total):
    Shoulder — 2 DOF  S8218   — pitch (up/down) + yaw (fwd/back)
    Elbow    — 1 DOF  DS3218  — bend
    Wrist    — 1 DOF  MG996R  — tilt

PCA9685 channel assignment:
  RIGHT arm: shoulder_pitch=0  shoulder_yaw=1  elbow=2  wrist=3
  LEFT arm:  shoulder_pitch=4  shoulder_yaw=5  elbow=6  wrist=7
  TORSO:     waist=8

Hardware chain:
  RPi5 / Jetson  --(UART/USB-Serial)-->  ESP32  --(I2C)-->  PCA9685  --(PWM)-->  Servos
"""

from dataclasses import dataclass
from typing import Dict, List


SIDES = ("right", "left")


@dataclass
class JointLimit:
    min_deg: float
    max_deg: float
    max_speed_deg_per_sec: float
    servo_model: str
    name: str


# Joint limits for all joints including torso/waist
JOINT_LIMITS: Dict[str, JointLimit] = {
    # Torso (1 DOF)
    "waist": JointLimit(
        min_deg=-60, max_deg=60,
        max_speed_deg_per_sec=30,      # Slower speed limit for heavy torso inertia
        servo_model="RDS5160",
        name="Waist (torso rotation left/right)"
    ),
    # Arm Joints (4 DOF per arm)
    "shoulder_pitch": JointLimit(
        min_deg=-15, max_deg=90,
        max_speed_deg_per_sec=60,
        servo_model="S8218",
        name="Shoulder Pitch (hang → raise)"
    ),
    "shoulder_yaw": JointLimit(
        min_deg=-45, max_deg=45,
        max_speed_deg_per_sec=45,
        servo_model="S8218",
        name="Shoulder Yaw (fwd / back swing)"
    ),
    "elbow": JointLimit(
        min_deg=0, max_deg=90,
        max_speed_deg_per_sec=80,
        servo_model="DS3218",
        name="Elbow (bend)"
    ),
    "wrist": JointLimit(
        min_deg=-45, max_deg=45,
        max_speed_deg_per_sec=90,
        servo_model="MG996R",
        name="Wrist (up/down tilt)"
    ),
}

JOINTS: List[str] = list(JOINT_LIMITS.keys())
ARM_JOINTS: List[str] = ["shoulder_pitch", "shoulder_yaw", "elbow", "wrist"]

# PCA9685 channel map
SERVO_CHANNELS: Dict[str, Dict[str, int]] = {
    "right": {"shoulder_pitch": 0, "shoulder_yaw": 1, "elbow": 2, "wrist": 3},
    "left":  {"shoulder_pitch": 4, "shoulder_yaw": 5, "elbow": 6, "wrist": 7},
    "torso": {"waist": 8},
}

# PWM calibration (microseconds), based on bench calibration:
#   waist              : RDS5160 -> 550-2500us
#   shoulder_pitch/yaw : S8218   -> 450-2750us
#   elbow              : DS3218  -> 500-2500us
#   wrist              : MG996R  -> 600-2400us
SERVO_PWM: Dict[str, Dict] = {
    "waist":          {"min_us": 415, "max_us": 2500, "center_deg": 0},
    "shoulder_pitch": {"min_us": 415, "max_us": 2500, "center_deg": 0},
    "shoulder_yaw":   {"min_us": 450, "max_us": 2750, "center_deg": 0},
    "elbow":          {"min_us": 500, "max_us": 2500, "center_deg": 0},
    "wrist":          {"min_us": 512, "max_us": 2612, "center_deg": 0},
}

# Joints whose sign is NEGATED when mirroring right→left arms
MIRRORED_JOINTS = {"shoulder_yaw"}

# ESP32 serial config
ESP32_BAUD      = 115200
# ESP32_PORT_HINT = "/dev/ttyUSB0"
ESP32_PORT_HINT = "/dev/ttyACM0"

def mirror_angles(angles: Dict[str, float]) -> Dict[str, float]:
    """
    Mirror a right-arm angle dict to produce the left-arm equivalent.
    Flips sign only on joints in MIRRORED_JOINTS.
    """
    out = {}
    for j, v in angles.items():
        if j in ARM_JOINTS:
            out[j] = -v if j in MIRRORED_JOINTS else v
    return out


class SafetyLimits:
    """Validates and clamps joint angles to hardware-safe limits."""

    def __init__(self):
        self.limits = JOINT_LIMITS

    def clamp(self, joint: str, angle: float) -> float:
        if joint not in self.limits:
            raise ValueError(f"Unknown joint '{joint}'. Valid: {JOINTS}")
        lim     = self.limits[joint]
        clamped = max(lim.min_deg, min(lim.max_deg, angle))
        if abs(clamped - angle) > 0.01:
            print(f"[SAFETY] {joint}: {angle:+.1f}° → {clamped:+.1f}°"
                  f"  [{lim.min_deg}, {lim.max_deg}]")
        return clamped

    def clamp_all(self, angles: Dict[str, float]) -> Dict[str, float]:
        return {j: self.clamp(j, a) for j, a in angles.items()}

    def validate_speed(self, joint: str, delta: float, dt: float) -> bool:
        if dt <= 0:
            return True
        speed = abs(delta) / dt
        limit = self.limits[joint].max_speed_deg_per_sec
        if speed > limit:
            print(f"[SAFETY] {joint}: {speed:.1f}°/s > limit {limit:.0f}°/s")
            return False
        return True

    def print_limits(self):
        print("\n── Joint Limits (Arms & Torso) ──────────────────────────────────")
        print(f"  {'Joint':<18} {'Model':<10}  "
              f"{'Ch':>4}  {'Min':>7}  {'Max':>7}  {'MaxSpd':>8}")
        print("  " + "─" * 60)
        
        # Print Torso
        j = "waist"
        lim = self.limits[j]
        ch = SERVO_CHANNELS["torso"][j]
        print(f"  {j:<18} {lim.servo_model:<10}  "
              f"{ch:>4}  "
              f"{lim.min_deg:>+6.0f}°  {lim.max_deg:>+6.0f}°  "
              f"{lim.max_speed_deg_per_sec:>6.0f}°/s")

        # Print Arm Joints
        for j in ARM_JOINTS:
            lim = self.limits[j]
            rc = SERVO_CHANNELS["right"][j]
            lc = SERVO_CHANNELS["left"][j]
            print(f"  {j:<18} {lim.servo_model:<10}  "
                  f"R:{rc} L:{lc} "
                  f"{lim.min_deg:>+6.0f}°  {lim.max_deg:>+6.0f}°  "
                  f"{lim.max_speed_deg_per_sec:>6.0f}°/s")
        print("─────────────────────────────────────────────────────────────\n")


safety = SafetyLimits()

# 