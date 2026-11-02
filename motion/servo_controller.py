

import json
import time
import serial  # pyserial
from typing import Dict, Optional
from motion.safety_limits import (
    JOINT_LIMITS,
    ARM_JOINTS,
    SERVO_CHANNELS,
    SERVO_PWM,
    SIDES,
    ESP32_BAUD,
    ESP32_PORT_HINT,
    SafetyLimits,
    mirror_angles,
)


class ServoController:
    """
    Translates joint angles (degrees) into PCA9685 microsecond PWM signals
    and transmits batch/single commands to the ESP32 via serial.
    Supports dual 4-DOF arms + 1-DOF Waist (Channel 8).
    """

    def __init__(self, port: str = ESP32_PORT_HINT, baudrate: int = ESP32_BAUD):
        self.port = port
        self.baudrate = baudrate
        self.safety = SafetyLimits()
        self.ser: Optional[serial.Serial] = None

    def connect(self) -> bool:
        """Establishes serial communication with the ESP32 and waits for 'ready' signal."""
        try:
            print(f"[SERVO] Connecting to ESP32 on {self.port} @ {self.baudrate} baud...")
            self.ser = serial.Serial(self.port, self.baudrate, timeout=2.0)
            time.sleep(1.5)  # Allow ESP32 reboot-on-connect time

            # Flush any boot artifacts
            self.ser.reset_input_buffer()

            # Wait up to 3 seconds for the {"ready":true} boot handshake
            start_time = time.time()
            while time.time() - start_time < 3.0:
                if self.ser.in_waiting > 0:
                    line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if '"ready":true' in line:
                        print("[SERVO] ESP32 handshake successful: Ready.")
                        return True

            print("[SERVO] Connected, but did not receive explicit ready ping. Proceeding...")
            return True

        except serial.SerialException as e:
            print(f"[SERVO ERROR] Failed to connect on {self.port}: {e}")
            self.ser = None
            return False

    def close(self):
        """Closes the active serial connection."""
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[SERVO] Serial connection closed.")

    def angle_to_us(self, joint_name: str, angle_deg: float) -> int:
        """
        Converts target degrees to pulse width microseconds (us) based on 
        per-servo mapping in SERVO_PWM.
        """
        cfg = SERVO_PWM[joint_name]
        lim = JOINT_LIMITS[joint_name]

        min_us = cfg["min_us"]
        max_us = cfg["max_us"]

        # Map degree range [min_deg, max_deg] -> microsecond range [min_us, max_us]
        deg_span = lim.max_deg - lim.min_deg
        us_span = max_us - min_us

        if deg_span == 0:
            return cfg.get("center_deg", 1500)

        # Linear interpolation
        norm = (angle_deg - lim.min_deg) / deg_span
        us = min_us + (norm * us_span)

        return int(round(us))

    def _send_payload(self, payload: dict) -> bool:
        """Encodes and sends a single JSON command string to the ESP32."""
        if not self.ser or not self.ser.is_open:
            print("[SERVO ERROR] Serial port is not open.")
            return False

        cmd_str = json.dumps(payload) + "\n"
        self.ser.write(cmd_str.encode("utf-8"))

        # Read JSON reply from ESP32
        response_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
        if not response_line:
            print("[SERVO WARN] No reply from ESP32 (timeout).")
            return False

        try:
            resp = json.loads(response_line)
            if resp.get("ok"):
                return True
            else:
                print(f"[SERVO ERROR] ESP32 returned error: {resp.get('err')}")
                return False
        except json.JSONDecodeError:
            print(f"[SERVO ERROR] Malformed JSON from ESP32: {response_line}")
            return False

    def set_waist(self, angle_deg: float) -> bool:
        """Sets the waist (RDS5160 60kg torso servo, Ch 8) angle directly."""
        clamped_deg = self.safety.clamp("waist", angle_deg)
        ch = SERVO_CHANNELS["torso"]["waist"]
        us = self.angle_to_us("waist", clamped_deg)

        payload = {"ch": ch, "us": us}
        return self._send_payload(payload)

    def set_single_joint(self, side: str, joint: str, angle_deg: float) -> bool:
        """Sets a single arm joint angle on the specified arm ('right' or 'left')."""
        if side not in SIDES:
            raise ValueError(f"Invalid side '{side}'. Must be 'right' or 'left'.")

        clamped_deg = self.safety.clamp(joint, angle_deg)
        ch = SERVO_CHANNELS[side][joint]
        us = self.angle_to_us(joint, clamped_deg)

        payload = {"ch": ch, "us": us}
        return self._send_payload(payload)

    def set_arm_pose(self, side: str, angles: Dict[str, float]) -> bool:
        """Sets all 4 joint angles for a single arm using a single batch payload."""
        if side not in SIDES:
            raise ValueError(f"Invalid side '{side}'. Must be 'right' or 'left'.")

        batch_items = []
        clamped_angles = self.safety.clamp_all(angles)

        for joint, deg in clamped_angles.items():
            if joint in ARM_JOINTS:
                ch = SERVO_CHANNELS[side][joint]
                us = self.angle_to_us(joint, deg)
                batch_items.append({"ch": ch, "us": us})

        payload = {"batch": batch_items}
        return self._send_payload(payload)

    def set_full_body_pose(
        self,
        right_angles: Dict[str, float],
        left_angles: Optional[Dict[str, float]] = None,
        waist_deg: float = 0.0,
    ) -> bool:
        """
        Commands Right Arm, Left Arm, and Waist simultaneously in 1 batch frame (9 channels).
        If left_angles is None, automatically computes mirrored positions from right_angles.
        """
        if left_angles is None:
            left_angles = mirror_angles(right_angles)

        batch_items = []

        # 1. Waist (Channel 8)
        clamped_waist = self.safety.clamp("waist", waist_deg)
        waist_ch = SERVO_CHANNELS["torso"]["waist"]
        waist_us = self.angle_to_us("waist", clamped_waist)
        batch_items.append({"ch": waist_ch, "us": waist_us})

        # 2. Right Arm (Channels 0-3)
        clamped_right = self.safety.clamp_all(right_angles)
        for joint, deg in clamped_right.items():
            if joint in ARM_JOINTS:
                ch = SERVO_CHANNELS["right"][joint]
                us = self.angle_to_us(joint, deg)
                batch_items.append({"ch": ch, "us": us})

        # 3. Left Arm (Channels 4-7)
        clamped_left = self.safety.clamp_all(left_angles)
        for joint, deg in clamped_left.items():
            if joint in ARM_JOINTS:
                ch = SERVO_CHANNELS["left"][joint]
                us = self.angle_to_us(joint, deg)
                batch_items.append({"ch": ch, "us": us})

        payload = {"batch": batch_items}
        return self._send_payload(payload)

    def home_all(self) -> bool:
        """
        Safely homes the entire upper body (Right Arm, Left Arm, and Waist Ch 8) 
        to 0.0° neutral position in a single batch operation.
        """
        zero_arm = {j: 0.0 for j in ARM_JOINTS}
        print("[SERVO] Homing full body (Arms + Waist Ch 8) to 0.0° neutral pose...")
        return self.set_full_body_pose(right_angles=zero_arm, left_angles=zero_arm, waist_deg=0.0)


# ── Simple Test Routine ────────────────────────────────────────────────
if __name__ == "__main__":
    controller = ServoController()
    controller.safety.print_limits()

    if controller.connect():
        try:
            # 1. Safely home all 9 channels (both arms + waist)
            controller.home_all()
            time.sleep(1.0)

            # 2. Test waist panning left
            print("[TEST] Turning waist to +20.0°...")
            controller.set_waist(20.0)
            time.sleep(1.0)

            # 3. Full body pose test
            test_arm_right = {
                "shoulder_pitch": 30.0,
                "shoulder_yaw": 0.0,
                "elbow": 45.0,
                "wrist": 0.0,
            }
            print("[TEST] Executing full-body pose (Waist -15°, Arms raised)...")
            controller.set_full_body_pose(
                right_angles=test_arm_right,
                waist_deg=-15.0  # Turn torso right while arms move
            )
            time.sleep(2.0)

            # 4. Return to home state
            controller.home_all()

        finally:
            controller.close()



