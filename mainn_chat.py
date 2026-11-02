"""
main_chat.py
============
V2 Premium Robot — Chat-mode entry point.

Runs the full robot stack with ONE substitution:
  Audio (Whisper STT + speaker TTS) → terminal chat input/output.

Everything else is real and running:
  ✓ InsightFace face detection + recognition (IMX219 camera)
  ✓ GreetingManager  — cooldown, absence reset, group queue
  ✓ FPSController    — doze/idle/active loop rates
  ✓ StateMachine     — all states + transitions
  ✓ MotionExecutor   — gestures on Jetson (simulate=False) or laptop
  ✓ EngageManager    — shallow-ack, silence escalation, topic injection
  ✓ IntentRouter     — predefined + personality responses

How conversation works in chat mode:
  - When the robot enters INTERACT state it prints a prompt.
  - You type a message and press Enter.
  - The typed text goes through IntentRouter exactly as Whisper output would.
  - The robot's TTS response is printed instead of spoken.
  - Type 'quit' or press Ctrl-C to exit cleanly.

Swap back to real audio later:
  Replace _chat_tts()  with your audio/text_to_speech.py call.
  Replace _chat_input() thread with your Whisper STT listener.
  Both are isolated in the ChatAudioBridge class at the bottom — one
  file to change, nothing else touches.

Run:
    # Real Jetson hardware (camera + servos):
    python mainn_chat.py

    # Simulate (laptop / no camera / no servos):
    python mainn_chat.py --simulate

    # Override serial port:
    python mainn_chat.py --port /dev/ttyACM0
"""

import argparse
import sys
import os
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from utils.logger          import get_logger
from core.state_manager    import StateMachine, State
from vision.camera         import CameraStream
from vision.face_detect    import FaceDetector
from vision.face_recognition import FaceRecogniser
from motion.motion_executor import MotionExecutor
from behavior.behavior_manager import BehaviourManager
from brain.intent_router   import IntentRouter
import config

log = get_logger(__name__)

# ── Terminal colours ──────────────────────────────────────────────────
G = "\033[32m"; R = "\033[31m"; Y = "\033[33m"; C = "\033[36m"; W = "\033[0m"
B = "\033[34m"; M = "\033[35m"


# ══════════════════════════════════════════════════════════════════════
# ChatAudioBridge
# The ONLY class that needs changing when real audio is ready.
# Isolates all TTS + STT chat-mode logic from the robot stack.
# ══════════════════════════════════════════════════════════════════════

class ChatAudioBridge:
    """
    Replaces speaker TTS + Whisper STT with terminal I/O.

    Public API (same shape the robot expects):
        bridge.tts_fn(text)          → prints text (swap: speak aloud)
        bridge.start_listening()     → starts stdin reader thread
        bridge.stop()                → shuts down reader thread
        bridge.set_behaviour_manager(bm) → wires STT output to robot
    """

    _PROMPT = f"\n{G}You >{W} "

    def __init__(self, intent_router: IntentRouter, simulate: bool):
        self._router   = intent_router
        self._simulate = simulate
        self._bm: BehaviourManager = None    # set after BM is constructed
        self._stop_evt = threading.Event()
        self._thread: threading.Thread = None
        self._active   = False               # True only in INTERACT state

    def set_behaviour_manager(self, bm: BehaviourManager) -> None:
        self._bm = bm

    # ── TTS: print instead of speak ───────────────────────────────────

    def tts_fn(self, text: str) -> None:
        """Called by GreetingManager, EngageManager, personality — all TTS."""
        print(f"\n{C}[ROBOT]{W} {text}")

    # ── STT: read from stdin instead of Whisper ───────────────────────

    def start_listening(self) -> None:
        """Start the stdin reader thread. Runs for the life of the program."""
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._reader_loop,
            daemon=True,
            name="ChatInputThread",
        )
        self._thread.start()
        log.info("[ChatAudioBridge] stdin reader started")

    def stop(self) -> None:
        self._stop_evt.set()
        log.info("[ChatAudioBridge] stopped")

    def set_active(self, active: bool) -> None:
        """BehaviourManager calls this when entering/leaving INTERACT."""
        self._active = active
        if active:
            print(f"\n{Y}[INTERACT] Type your message and press Enter.{W}"
                  f"  {Y}('quit' to exit){W}")
            print(self._PROMPT, end="", flush=True)

    # ── Internal ──────────────────────────────────────────────────────

    def _reader_loop(self) -> None:
        """Reads stdin lines and routes them to the robot."""
        while not self._stop_evt.is_set():
            try:
                line = sys.stdin.readline()
            except (EOFError, KeyboardInterrupt):
                break

            if not line:
                time.sleep(0.05)
                continue

            text = line.strip()
            if not text:
                if self._active:
                    print(self._PROMPT, end="", flush=True)
                continue

            if text.lower() in ("quit", "exit", "q"):
                print(f"\n{Y}[Chat] Exiting...{W}")
                self._stop_evt.set()
                # Signal the main thread to shut down
                if self._bm:
                    self._bm.stop()
                break

            if not self._active:
                print(f"{Y}[Chat] Not in INTERACT yet — waiting for face detection{W}")
                continue

            # Route through IntentRouter (exactly what Whisper output does)
            self._process_utterance(text)
            print(self._PROMPT, end="", flush=True)

    def _process_utterance(self, text: str) -> None:
        try:
            route = self._router.route(text)
            log.debug(f"[ChatAudioBridge] intent={route.intent} "
                f"lang={route.lang} src={route.source}")

            if route.response:
                self.tts_fn(route.response)

            # Only tell BM about the utterance for engagement score tracking.
            # Do NOT let it speak its own response — router already handled it.
            if self._bm:
                self._bm._engage.process(text, route.intent,
                                     person_name=self._bm._last_identity.name
                                     if self._bm._last_identity and
                                     self._bm._last_identity.is_known else None)

        except Exception as e:
            log.warning(f"[ChatAudioBridge] router error: {e}")
            self.tts_fn("Sorry, I didn't catch that.")


# ══════════════════════════════════════════════════════════════════════
# RobotChat — wires everything together
# ══════════════════════════════════════════════════════════════════════

class RobotChat:
    """
    Boots all subsystems and runs the robot in chat mode.

    Boot order (mirrors core/controller.py):
      1. IntentRouter + ChatAudioBridge
      2. MotionExecutor
      3. CameraStream
      4. FaceDetector
      5. FaceRecogniser
      6. StateMachine
      7. BehaviourManager  (receives bridge.tts_fn as tts_fn)
      8. Hook bridge into BM (INTERACT enter/exit callbacks)
      9. bridge.start_listening()
    """

    def __init__(self, simulate: bool = False, port: str = None):
        self.simulate = simulate
        self._port    = port
        self._bm: BehaviourManager = None
        self._bridge: ChatAudioBridge = None

        print(f"\n{C}{'═'*60}{W}")
        print(f"{C}  V2 Premium Robot — Chat Mode{W}")
        print(f"{C}  simulate={simulate}{W}")
        print(f"{C}{'═'*60}{W}\n")

    def start(self) -> None:
        """Boot all subsystems in order."""

        # 1. Intent router + chat bridge ──────────────────────────────
        log.info("[RobotChat] loading IntentRouter...")
        router = IntentRouter()

        from core.api_client import health_check
        health_check()
        

        self._bridge = ChatAudioBridge(
            intent_router = router,
            simulate      = self.simulate,
        )

        # 2. Motion ───────────────────────────────────────────────────
        log.info("[RobotChat] loading MotionExecutor...")
        motion = MotionExecutor(
            simulate = self.simulate,
            port     = self._port or getattr(config, "SERIAL_PORT", None),
        )

        router.set_thinking_fn(lambda: motion.play("thinking",blocking=False))

        # 3. Camera ───────────────────────────────────────────────────
        log.info("[RobotChat] opening camera...")
        camera = CameraStream.get_instance(
            sensor_id    = getattr(config, "CAMERA_ID",     0),
            width        = getattr(config, "CAMERA_WIDTH",  1280),
            height       = getattr(config, "CAMERA_HEIGHT", 720),
            fps          = getattr(config, "CAMERA_FPS",    30),
            flip_method  = getattr(config, "FLIP_METHOD",   0),
        )

        # 4. Face detector ────────────────────────────────────────────
        log.info("[RobotChat] loading FaceDetector (InsightFace)...")
        detector = FaceDetector(config)

        # 5. Face recogniser (shares InsightFace app — no double load) ─
        log.info("[RobotChat] loading FaceRecogniser...")
        recognizer = FaceRecogniser(config, face_detector=detector)

        # 6. State machine ────────────────────────────────────────────
        log.info("[RobotChat] initialising StateMachine...")
        sm = StateMachine(
            idle_timeout_sec = getattr(config, "IDLE_TIMEOUT_SEC", 300.0),
            scan_timeout_sec = getattr(config, "SCAN_TIMEOUT_SEC", 10.0),
        )

        # 7. BehaviourManager (tts_fn = bridge.tts_fn) ────────────────
        log.info("[RobotChat] initialising BehaviourManager...")
        self._bm = BehaviourManager(
            motion           = motion,
            camera           = camera,
            detector         = detector,
            recognizer       = recognizer,
            state_machine    = sm,
            simulate         = self.simulate,
            idle_timeout_sec = getattr(config, "IDLE_TIMEOUT_SEC", 300.0),
            tts_fn           = self._bridge.tts_fn,   # ← chat TTS
        )

        # 8. Wire bridge ──────────────────────────────────────────────
        self._bridge.set_behaviour_manager(self._bm)
        self._hook_interact_state(sm)

        # 9. Start listening ──────────────────────────────────────────
        self._bridge.start_listening()

        # 10. Start behaviour loop ────────────────────────────────────
        log.info("[RobotChat] starting behaviour loop...")
        self._bm.start()

        self._print_status(recognizer)
        self._print_help()

    def _hook_interact_state(self, sm: StateMachine) -> None:
        """
        Register extra on_enter/on_exit hooks on INTERACT so the bridge
        knows when to activate the chat prompt.
        These are chained AFTER BehaviourManager's own INTERACT hook.
        """
        original_enter = sm._on_enter.get(State.INTERACT)
        original_exit  = sm._on_exit.get(State.INTERACT)

        def _on_interact_enter(prev):
            if original_enter:
                original_enter(prev)
            self._bridge.set_active(True)

        def _on_interact_exit(nxt):
            if original_exit:
                original_exit(nxt)
            self._bridge.set_active(False)
            print(f"\n{Y}[INTERACT ended — watching for next face]{W}")

        sm.on_enter(State.INTERACT, _on_interact_enter)
        sm.on_exit( State.INTERACT, _on_interact_exit)

    def run_forever(self) -> None:
        """Block until the user quits or the robot errors out."""
        try:
            while not self._bridge._stop_evt.is_set():
                self._print_live_status()
                time.sleep(5.0)
        except KeyboardInterrupt:
            print(f"\n{Y}[Ctrl-C] Shutting down...{W}")
        finally:
            self.stop()

    def stop(self) -> None:
        log.info("[RobotChat] shutting down...")
        if self._bridge:
            self._bridge.stop()
        if self._bm:
            self._bm.stop()
        print(f"\n{C}[RobotChat] stopped cleanly.{W}")

    # ── Status helpers ────────────────────────────────────────────────

    def _print_status(self, recognizer: FaceRecogniser) -> None:
        known = recognizer.known_people
        count = recognizer.encoding_count
        print(f"\n{G}{'─'*60}{W}")
        print(f"{G}  Robot ready.{W}")
        print(f"  Known people : {G}{known}{W}  ({count} encoding(s))")
        print(f"  Faces folder : {config.FACES_DIR}")
        print(f"  Simulate     : {self.simulate}")
        print(f"{G}{'─'*60}{W}")
        print(f"\n{Y}  Waiting for a face...{W}\n")
        print(f"  States: IDLE → (face detected) → SCAN → DETECT → RECOGNIZE → GREET → INTERACT")
        print(f"  In INTERACT: type your message and press Enter.")
        print(f"  Type 'quit' at any time to exit.\n")

    def _print_live_status(self) -> None:
        if self._bm:
            sm     = self._bm.sm
            fps    = self._bm._fps.mode
            state  = sm.state.name
            idle_s = sm.idle_seconds
            score  = self._bm._engage.engagement_score
            print(f"{B}[STATUS]{W} state={state:<10} fps_mode={fps:<8} "
                  f"idle={idle_s:.0f}s  engage_score={score}")

    @staticmethod
    def _print_help() -> None:
        print(f"\n{M}{'─'*60}{W}")
        print(f"{M}  Chat mode commands:{W}")
        print(f"    <any text>  → send utterance to IntentRouter")
        print(f"    quit / exit → shut down cleanly")
        print(f"    Ctrl-C      → immediate shutdown")
        print(f"{M}{'─'*60}{W}\n")


# ══════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════

def _parse_args():
    p = argparse.ArgumentParser(
        description="V2 Premium Robot — Chat Mode (no audio required)"
    )
    p.add_argument(
        "--simulate", action="store_true",
        help="Run without real camera or servos (laptop / dev mode)",
    )
    p.add_argument(
        "--port", type=str, default=None,
        help="Override serial port for ESP32 (e.g. /dev/ttyACM0)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args   = _parse_args()
    robot  = RobotChat(simulate=args.simulate, port=args.port)

    try:
        robot.start()
        robot.run_forever()
    except Exception as e:
        log.critical(f"[main_chat] fatal: {e}", exc_info=True)
        robot.stop()
        sys.exit(1)