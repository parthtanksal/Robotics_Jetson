"""
core/controller.py
==================
Top-level orchestrator for the V2 Premium Robot.

Responsibilities:
  - Instantiate all subsystems in the right order
  - Wire them together
  - Provide a clean start() / stop() interface to main.py
  - Handle unexpected exceptions and attempt graceful recovery

Subsystem boot order:
  1. Logger (implicit — first import)
  2. MotionExecutor  (servo controller + gesture library)
  3. CameraStream    (threaded capture)
  4. FaceDetector    (OpenCV DNN / Haar)
  5. EmbeddingsLoader (load known faces from disk)
  6. FaceRecogniser   (warms up in background)
  7. StateMachine     (IDLE → DOZE FSM)
  8. BehaviourManager (perception → decision → action loop)

All subsystems are shut down in reverse order on stop().
"""

import signal
import sys
import time
import threading
from typing import Optional

from utils.logger        import get_logger
from utils.helper        import is_jetson
from core.state_manager  import StateMachine, State
from vision.camera       import CameraStream
from vision.face_detect  import FaceDetector
from vision.embeddings_loader import EmbeddingsLoader
from vision.face_recognition    import FaceRecogniser
from motion.motion_executor   import MotionExecutor
from behavior.behavior_manager import BehaviourManager
import config

log = get_logger(__name__)


class RobotController:
    """
    Wires all subsystems together and manages the robot lifecycle.

    Parameters
    ----------
    simulate : bool
        True  → no hardware (simulation mode)
        False → real ESP32 + camera
    port : str
        Serial port for ESP32 (overrides config.ESP32_PORT)
    idle_timeout_sec : float
        Seconds of inactivity before robot enters DOZE.
        Default 300 s (5 min). Pass 0 to disable DOZE.
    use_csi : bool
        True  → Jetson CSI GStreamer pipeline
        False → USB webcam
    """

    def __init__(
        self,
        simulate:         bool  = True,
        port:             str   = None,
        idle_timeout_sec: float = 300.0,
        use_csi:          bool  = False,
    ):
        self.simulate         = simulate
        self.port             = port or config.ESP32_PORT
        self.idle_timeout_sec = idle_timeout_sec
        self.use_csi          = use_csi

        # Subsystem references (set in _boot)
        self._motion:    Optional[MotionExecutor]    = None
        self._camera:    Optional[CameraStream]       = None
        self._detector:  Optional[FaceDetector]       = None
        self._embeddings:Optional[EmbeddingsLoader]   = None
        self._recognizer:Optional[FaceRecogniser]     = None
        self._sm:        Optional[StateMachine]        = None
        self._behaviour: Optional[BehaviourManager]   = None

        self._running    = False
        self._stop_evt   = threading.Event()

        log.info(
            f"[Controller] init — simulate={simulate}, port={self.port}, "
            f"idle_timeout={idle_timeout_sec:.0f}s, "
            f"jetson={is_jetson()}"
        )

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self) -> None:
        """Boot all subsystems and start the behaviour loop."""
        log.info("[Controller] booting subsystems...")
        try:
            self._boot()
        except Exception as e:
            log.critical(f"[Controller] BOOT FAILED: {e}")
            self._emergency_shutdown()
            raise

        self._running = True
        log.info("[Controller] ✓ all subsystems up — robot is running")

        # Register OS signal handlers for clean shutdown
        signal.signal(signal.SIGINT,  self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def stop(self) -> None:
        """Stop all subsystems gracefully."""
        if not self._running:
            return
        self._running = False
        log.info("[Controller] shutting down...")
        self._stop_evt.set()

        # Reverse boot order
        if self._behaviour:
            try: self._behaviour.stop()
            except Exception as e: log.error(f"[Controller] behaviour stop error: {e}")

        if self._recognizer:
            try: self._recognizer.shutdown()
            except Exception as e: log.error(f"[Controller] recognizer stop error: {e}")

        # Camera and motion are stopped inside BehaviourManager.stop()
        # but call them defensively
        if self._camera:
            try: self._camera.stop()
            except Exception: pass

        if self._motion:
            try: self._motion.shutdown()
            except Exception: pass

        log.info("[Controller] shutdown complete")

    def run_forever(self) -> None:
        """
        Block until stop() is called or a signal is received.
        Call after start().
        """
        log.info("[Controller] running — press Ctrl+C to stop")
        try:
            while self._running and not self._stop_evt.is_set():
                self._stop_evt.wait(timeout=1.0)
                self._heartbeat()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    # ── Boot sequence ─────────────────────────────────────────────────

    def _boot(self) -> None:
        # 1. Motion / Servos
        log.info("[Controller] [1/7] MotionExecutor...")
        self._motion = MotionExecutor(
            simulate = self.simulate,
            port     = self.port,
        )

        # 2. Camera
        log.info("[Controller] [2/7] CameraStream...")
        self._camera = CameraStream(
            use_csi  = self.use_csi and not self.simulate,
            simulate = self.simulate,
        )
        self._camera.start()

        # 3. Face Detector
        log.info("[Controller] [3/7] FaceDetector...")
        self._detector = FaceDetector(backend="auto")

        # 4. Known Face Embeddings
        log.info("[Controller] [4/7] EmbeddingsLoader...")
        self._embeddings = EmbeddingsLoader(
            auto_reload         = True,
            reload_interval_sec = 30.0,
        )
        if self._embeddings.is_empty():
            log.warning(
                "[Controller] No faces enrolled yet. "
                "Robot will greet everyone as 'unknown'. "
                "Run enroll_face.py to add known faces."
            )
        else:
            log.info(f"[Controller] Known faces: {self._embeddings.names()}")

        # 5. Face Recognizer
        log.info("[Controller] [5/7] FaceRecogniser (warmup in background)...")
        self._recognizer = FaceRecogniser(
            embeddings = self._embeddings,
            warmup     = not self.simulate,   # skip warmup in sim (no GPU)
        )

        # 6. State Machine
        log.info("[Controller] [6/7] StateMachine...")
        doze_timeout = self.idle_timeout_sec if self.idle_timeout_sec > 0 else 1e9
        self._sm = StateMachine(
            idle_timeout_sec = doze_timeout,
            scan_timeout_sec = config.SCAN_TIMEOUT_SEC,
        )

        # 7. Behaviour Manager
        log.info("[Controller] [7/7] BehaviourManager...")
        self._behaviour = BehaviourManager(
            motion        = self._motion,
            camera        = self._camera,
            detector      = self._detector,
            recognizer    = self._recognizer,
            state_machine = self._sm,
            simulate      = self.simulate,
            idle_timeout_sec = self.idle_timeout_sec,
        )
        self._behaviour.start()

    # ── Runtime heartbeat ─────────────────────────────────────────────

    def _heartbeat(self) -> None:
        """
        Called every second by run_forever().
        Logs a periodic status summary and checks for
        subsystem health.
        """
        if self._sm is None:
            return

        status = self._sm.status()
        log.debug(
            f"[Controller] ♥  state={status['state']}  "
            f"in_state={status['time_in_state_sec']:.0f}s  "
            f"idle={status['idle_seconds']:.0f}s"
        )

        # Reload face DB periodically
        if self._embeddings:
            self._embeddings.maybe_reload()

    # ── Error recovery ────────────────────────────────────────────────

    def _emergency_shutdown(self) -> None:
        """Best-effort cleanup if boot fails mid-way."""
        log.error("[Controller] emergency shutdown")
        for obj in [self._motion, self._camera]:
            if obj is None:
                continue
            try:
                if hasattr(obj, "stop"):     obj.stop()
                if hasattr(obj, "shutdown"): obj.shutdown()
            except Exception:
                pass

    # ── Signal handling ───────────────────────────────────────────────

    def _signal_handler(self, sig, frame) -> None:
        log.info(f"[Controller] signal {sig} received — stopping")
        self._running = False
        self._stop_evt.set()

    # ── Status ────────────────────────────────────────────────────────

    @property
    def state(self) -> Optional[State]:
        return self._sm.state if self._sm else None

    def status(self) -> dict:
        return {
            "running":       self._running,
            "simulate":      self.simulate,
            "state_machine": self._sm.status() if self._sm else None,
            "camera_fps":    self._camera.actual_fps if self._camera else 0,
            "known_faces":   self._embeddings.count() if self._embeddings else 0,
        }

    def __repr__(self):
        mode = "SIM" if self.simulate else "HW"
        state = self._sm.state.name if self._sm else "BOOTING"
        return f"RobotController({mode}, state={state})"