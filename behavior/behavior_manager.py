"""
behavior/behavior_manager.py
"""

import threading
import time
from collections import deque
from typing import Callable, Dict, Optional

from utils.logger        import get_logger
from utils.timer         import CountdownTimer
from core.state_manager  import StateMachine, State
from vision.camera       import CameraStream
from vision.face_detect  import FaceDetector
from vision.face_recognition import FaceRecogniser, RecognitionResult
from motion.motion_executor  import MotionExecutor
from brain.engage        import EngageManager
import config

log = get_logger(__name__)

_STABLE_FACE_FRAMES    = 5
_LOST_FACE_FRAMES      = 8
_DETECT_HOLD_SEC       = 0.8
_GREET_HOLD_SEC        = config.GREET_HOLD_SEC
_SILENCE_TICK_INTERVAL = 1.0
_INTERACT_HARD_TIMEOUT = 60.0


class FPSController:
    _INTERVALS: Dict[str, float] = {
        "doze":   1.0,
        "idle":   0.10,
        "active": 0.033,
    }

    def __init__(self, initial_mode: str = "idle"):
        self._interval = self._INTERVALS[initial_mode]
        self._mode     = initial_mode
        self._lock     = threading.Lock()

    def set_mode(self, mode: str) -> None:
        with self._lock:
            if mode not in self._INTERVALS:
                log.warning(f"[FPSController] unknown mode '{mode}' — ignored")
                return
            if mode != self._mode:
                self._mode     = mode
                self._interval = self._INTERVALS[mode]
                log.debug(f"[FPSController] → {mode}  ({1/self._interval:.0f} fps)")

    def throttle(self, stop_event: threading.Event) -> None:
        with self._lock:
            interval = self._interval
        stop_event.wait(interval)

    @property
    def mode(self) -> str:
        return self._mode


class GreetingManager:
    def __init__(
        self,
        tts_fn:       Callable[[str], None],
        engage:       EngageManager,
        cooldown_sec: float = getattr(config, "GREET_COOLDOWN_SEC", 30.0),
        absence_sec:  float = getattr(config, "GREET_ABSENCE_SEC",  5.0),
    ):
        self._tts         = tts_fn
        self._engage      = engage
        self._cooldown    = cooldown_sec
        self._absence     = absence_sec

        self._last_greeted: Dict[str, float] = {}
        self._last_seen:    Dict[str, float] = {}
        self._queue: deque = deque()
        self._lock  = threading.Lock()

        log.info(
            f"[GreetingManager] init — cooldown={cooldown_sec:.0f}s "
            f"absence_reset={absence_sec:.0f}s"
        )

    def process_frame_faces(self, faces, recognizer: FaceRecogniser, frame) -> None:
        now = time.monotonic()
        for face in faces:
            result = recognizer.identify(face)
            if not result.is_known:
                continue
            name = result.name
            self._update_seen(name, now)
            if self._should_greet(name, now):
                self._enqueue(name)

    def greet_identity(
        self,
        identity: Optional[RecognitionResult],
        motion:   MotionExecutor,
        sm:       StateMachine,
    ) -> None:
        if identity and identity.is_known:
            name = identity.name
            now  = time.monotonic()

            if not self._should_greet(name, now):
                log.info(f"[GreetingManager] {name!r} on cooldown — skip to INTERACT")
                sm.to_interact("cooldown-skip-greet")
                return

            self._record_greeted(name, now)
            memory   = self._engage.record_visit(name)
            greeting = self._build_greeting(name, memory)
            gesture  = "namaskar"

            def _play():
                motion.play(gesture, blocking=True)
                if greeting:
                    self._tts(greeting)
                time.sleep(_GREET_HOLD_SEC)
                sm.to_interact("greet-done")

        else:
            log.info("[GreetingManager] greeting unknown visitor")

            def _play():
                motion.play("greet", blocking=True)
                time.sleep(_GREET_HOLD_SEC)
                sm.to_interact("greet-done")

        threading.Thread(target=_play, daemon=True, name="GreetThread").start()

    def drain_queue(self, motion: MotionExecutor) -> None:
        with self._lock:
            if not self._queue:
                return
            name, gesture, text = self._queue.popleft()

        log.info(f"[GreetingManager] drain_queue → greeting {name!r}")
        motion.play(gesture, blocking=False)
        if text:
            self._tts(text)

    def _update_seen(self, name: str, now: float) -> None:
        with self._lock:
            self._last_seen[name] = now

    def _should_greet(self, name: str, now: float) -> bool:
        with self._lock:
            last_seen    = self._last_seen.get(name, 0.0)
            last_greeted = self._last_greeted.get(name, 0.0)
            absent_for   = now - last_seen
            since_greeted = now - last_greeted
            if last_greeted > 0 and absent_for >= self._absence:
                return True
            return since_greeted >= self._cooldown

    def _record_greeted(self, name: str, now: float) -> None:
        with self._lock:
            self._last_greeted[name] = now
            self._last_seen[name]    = now

    def _enqueue(self, name: str) -> None:
        with self._lock:
            if any(item[0] == name for item in self._queue):
                return
        now    = time.monotonic()
        self._record_greeted(name, now)
        memory  = self._engage.record_visit(name)
        text    = self._build_greeting(name, memory)
        gesture = "namaskar"
        with self._lock:
            self._queue.append((name, gesture, text))
            log.debug(f"[GreetingManager] queued greeting for {name!r} "
                      f"(queue depth={len(self._queue)})")

    def _build_greeting(self, name: str, memory: dict) -> str:
        try:
            from brain.personality import PersonalityManager
            return PersonalityManager().memory_greeting(
                name        = name,
                last_topic  = memory.get("last_topic", ""),
                visit_count = memory.get("visit_count", 1),
            )
        except Exception as e:
            log.warning(f"[GreetingManager] personality error: {e}")
            return f"Hello {name}!"

    def reset(self) -> None:
        with self._lock:
            self._last_greeted.clear()
            self._last_seen.clear()
            self._queue.clear()

    def __repr__(self) -> str:
        with self._lock:
            return (f"GreetingManager(known={list(self._last_greeted.keys())}, "
                    f"queue={list(self._queue)})")


class BehaviourManager:
    def __init__(
        self,
        motion:           MotionExecutor,
        camera:           CameraStream,
        detector:         FaceDetector,
        recognizer:       FaceRecogniser,
        state_machine:    StateMachine,
        simulate:         bool  = True,
        idle_timeout_sec: float = 300.0,
        tts_fn=None,
    ):
        self.motion     = motion
        self.camera     = camera
        self.detector   = detector
        self.recognizer = recognizer
        self.sm         = state_machine
        self.simulate   = simulate
        self._tts       = tts_fn or self._default_tts

        self._stop_evt  = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._face_seen_count = 0
        self._face_lost_count = 0
        self._last_identity: Optional[RecognitionResult] = None
        self._detect_start: Optional[float] = None

        self._engage = EngageManager()
        self._last_silence_tick: float = 0.0

        self._interact_timer = CountdownTimer(
            duration  = _INTERACT_HARD_TIMEOUT,
            on_expire = self._on_interact_hard_timeout,
            name      = "interact-hard-timeout",
        )

        self._fps = FPSController(initial_mode="idle")

        self._greeter = GreetingManager(
            tts_fn      = self._tts,
            engage      = self._engage,
            cooldown_sec = getattr(config, "GREET_COOLDOWN_SEC", 30.0),
            absence_sec  = getattr(config, "GREET_ABSENCE_SEC",  5.0),
        )

        self._register_hooks()
        log.info("[BehaviourManager] initialised")

    @staticmethod
    def _default_tts(text: str) -> None:
        print(f"[ROBOT SPEAKS] {text}")

    def start(self) -> None:
        self.sm.start()
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="BehaviourLoop"
        )
        self._thread.start()
        log.info("[BehaviourManager] behaviour loop started")

    def stop(self) -> None:
        if self._stop_evt.is_set():
            return
        log.info("[BehaviourManager] stopping...")
        self._stop_evt.set()
        self.sm.stop()
        self._interact_timer.cancel()
        if self._thread:
            self._thread.join(timeout=5.0)
        self.motion.shutdown()
        self.camera.release()
        log.info("[BehaviourManager] stopped")

    def _loop(self) -> None:
        log.info("[BehaviourManager] loop running")
        while not self._stop_evt.is_set():
            state = self.sm.state
            frame = self.camera.get_frame()

            if   state == State.DOZE:      self._tick_doze(frame)
            elif state == State.IDLE:      self._tick_idle(frame)
            elif state == State.SCAN:      self._tick_scan(frame)
            elif state == State.DETECT:    self._tick_detect(frame)
            elif state == State.RECOGNIZE: self._tick_recognize(frame)
            elif state == State.GREET:     pass
            elif state == State.INTERACT:  self._tick_interact()
            elif state == State.WAKE:      pass
            elif state == State.ERROR:     self._stop_evt.wait(2.0)

            self._fps.throttle(self._stop_evt)

    def _tick_idle(self, frame) -> None:
        if frame is None:
            return
        faces = self.detector.detect(frame)
        if faces:
            self.sm.face_activity()
            self._face_seen_count += 1
            if self._face_seen_count >= _STABLE_FACE_FRAMES:
                self._face_seen_count = 0
                self.sm.to_scan("face-motion-in-idle")
        else:
            self._face_seen_count = 0

    def _tick_scan(self, frame) -> None:
        if frame is None:
            return
        faces = self.detector.detect(frame)

        if faces:
            self._greeter.process_frame_faces(faces, self.recognizer, frame)

        if faces:
            self.sm.face_activity()
            primary = faces[0]
            if primary.is_large_enough:
                self._face_seen_count += 1
                if self._face_seen_count >= _STABLE_FACE_FRAMES:
                    self._face_seen_count = 0
                    self._face_lost_count = 0
                    self.sm.to_detect("stable-face")
            else:
                self._face_seen_count = max(0, self._face_seen_count - 1)
        else:
            self._face_lost_count += 1
            self._face_seen_count = 0

    def _tick_detect(self, frame) -> None:
        if frame is None:
            return
        faces = self.detector.detect(frame)
        if not faces:
            self._face_lost_count += 1
            if self._face_lost_count >= _LOST_FACE_FRAMES:
                log.info("[BehaviourManager] face lost in DETECT → SCAN")
                self._face_lost_count = 0
                self._detect_start = None
                self.sm.to_scan("face-lost")
            return

        self.sm.face_activity()
        self._face_lost_count = 0
        primary = faces[0]

        if self._detect_start is None:
            self._detect_start = time.monotonic()

        if time.monotonic() - self._detect_start >= _DETECT_HOLD_SEC:
            self._detect_start = None
            # Call identify() directly on the FaceBox — no crop needed,
            # the normed_embedding is already attached by FaceDetector.
            result = self.recognizer.identify(primary)
            self._last_identity = result
            log.info(f"[BehaviourManager] recognition result: {result}")
            self.sm.to_greet(f"recognized-as-{result.name}")

    def _tick_recognize(self, frame) -> None:
        # Recognition is now synchronous in _tick_detect via identify().
        # RECOGNIZE state is retained for compatibility but is a no-op.
        pass

    def _tick_interact(self) -> None:
        now = time.monotonic()

        self._greeter.drain_queue(self.motion)

        if now - self._last_silence_tick < _SILENCE_TICK_INTERVAL:
            return
        self._last_silence_tick = now

        action = self._engage.on_silence_tick()

        if action.exit_interact:
            log.info("[BehaviourManager] EngageManager → exit INTERACT")
            self.sm.to_idle("engage-silence-exit")
            return

        if action.speak:
            self._tts(action.speak)

        if action.gesture:
            self.motion.play(action.gesture, blocking=False)

    def _tick_doze(self, frame) -> None:
        if frame is None:
            return
        faces = self.detector.detect(frame)
        if faces:
            log.info("[BehaviourManager] face detected in DOZE → WAKE")
            self.sm.to_wake("face-in-doze")

    def on_user_utterance(self, text: str, intent: str) -> None:
        person_name = (
            self._last_identity.name
            if self._last_identity and self._last_identity.is_known
            else None
        )

        result = self._engage.process(text, intent, person_name=person_name)

        log.debug(
            f"[BehaviourManager] utterance — shallow={result.is_shallow} "
            f"score={result.engagement_score}"
        )

        if result.should_inject_topic:
            self.motion.play("thinking", blocking=False)
            time.sleep(0.5)
            self._tts(result.topic_text)
        elif result.should_follow_up:
            self._tts(result.follow_up_text)

        if result.engagement_score >= 7 and not result.is_shallow:
            self.motion.play("explain", blocking=False)
        elif result.engagement_score <= 3:
            self.motion.play("thinking", blocking=False)

    def _register_hooks(self) -> None:
        self.sm.on_enter(State.IDLE,     self._on_enter_idle)
        self.sm.on_enter(State.SCAN,     self._on_enter_scan)
        self.sm.on_enter(State.GREET,    self._on_enter_greet)
        self.sm.on_enter(State.INTERACT, self._on_enter_interact)
        self.sm.on_enter(State.DOZE,     self._on_enter_doze)
        self.sm.on_enter(State.WAKE,     self._on_enter_wake)
        self.sm.on_enter(State.ERROR,    self._on_enter_error)

    def _on_enter_idle(self, prev: State) -> None:
        self._face_seen_count = 0
        self._face_lost_count = 0
        self._fps.set_mode("idle")
        self.motion.play(config.IDLE_GESTURE, blocking=False)

    def _on_enter_scan(self, prev: State) -> None:
        self._face_seen_count = 0
        self._face_lost_count = 0
        self._fps.set_mode("active")
        self.motion.play("greet", blocking=False)

    def _on_enter_greet(self, prev: State) -> None:
        self._greeter.greet_identity(
            identity = self._last_identity,
            motion   = self.motion,
            sm       = self.sm,
        )

    def _on_enter_interact(self, prev: State) -> None:
        person_name = (
            self._last_identity.name
            if self._last_identity and self._last_identity.is_known
            else None
        )
        self._engage.set_person(person_name)
        self._engage.reset_session()
        self._last_silence_tick = time.monotonic()
        self._interact_timer.start()
        self._fps.set_mode("active")
        log.info(
            f"[BehaviourManager] INTERACT start — person={person_name!r} "
            f"hard-cap={_INTERACT_HARD_TIMEOUT:.0f}s"
        )

    def _on_enter_doze(self, prev: State) -> None:
        log.info("[BehaviourManager] entering DOZE")
        self.motion.stop_current()
        self._fps.set_mode("doze")
        self.camera.set_doze(True)
        if not self.simulate:
            self._send_esp32_sleep()

    def _on_enter_wake(self, prev: State) -> None:
        log.info("[BehaviourManager] WAKE — restoring")
        self._fps.set_mode("active")
        self.camera.set_doze(False)
        if not self.simulate:
            self._send_esp32_wake()

        def _wake_then_scan():
            self.motion.play("greet", blocking=True)
            self.sm.to_scan("wake-complete")

        threading.Thread(target=_wake_then_scan,
                         daemon=True, name="WakeThread").start()

    def _on_enter_error(self, prev: State) -> None:
        log.error("[BehaviourManager] ERROR — homing arms")
        try:
            self.motion.shutdown()
        except Exception:
            pass

    def _on_interact_hard_timeout(self) -> None:
        log.info("[BehaviourManager] INTERACT hard timeout → IDLE")
        self.sm.to_idle("interact-hard-timeout")

    def _send_esp32_sleep(self) -> None:
        try:
            sc = self.motion._controller
            if hasattr(sc, '_send'):
                sc._send({"sleep": True})
                log.info("[BehaviourManager] ESP32 sleep sent")
        except Exception as e:
            log.warning(f"[BehaviourManager] ESP32 sleep failed: {e}")

    def _send_esp32_wake(self) -> None:
        try:
            sc = self.motion._controller
            if hasattr(sc, '_send'):
                sc._send({"wake": True})
                log.info("[BehaviourManager] ESP32 wake sent")
        except Exception as e:
            log.warning(f"[BehaviourManager] ESP32 wake failed: {e}")

    def __repr__(self):
        return (f"BehaviourManager(state={self.sm.state.name}, "
                f"simulate={self.simulate}, "
                f"score={self._engage.engagement_score})")

# """
# behavior/behavior_manager.py
# ============================
# The BehaviourManager is the brain of the V2 Premium Robot.

# It runs a continuous loop that:
#   1. Reads a frame from the camera
#   2. Detects faces (FaceDetector)
#   3. Drives the state machine (StateMachine)
#   4. Triggers the right gesture via MotionExecutor
#   5. Manages DOZE mode (camera → low FPS, ESP32 sleep command)
#   6. Drives conversation engagement via EngageManager

# State → behaviour mapping:
#   IDLE      → play ideal (idle float) gesture, watch camera
#   SCAN      → play explain gesture, look for stable face
#   DETECT    → hold current pose, confirm face is real
#   RECOGNIZE → run DeepFace recognition
#   GREET     → play greet / namaskar + personalised memory greeting
#   INTERACT  → engagement loop (shallow ack detection, topic injection, silence)
#   DOZE      → stop idle gesture, send ESP32 sleep, camera → 1 fps
#   WAKE      → play wake-up gesture, restore normal FPS
#   ERROR     → home arms, log error

# Integration notes (v2 — GreetingManager + FPSController):
#   GreetingManager  — lives inside this file (as answered Q3).
#                      Replaces recognizer.is_on_cooldown() / record_greeting().
#                      Handles: per-person cooldown, absence reset, group greeting
#                      queue, personalised greeting text via PersonalityManager.
#                      Receives tts_fn injected from outside (Q1: option 1+3).

#   FPSController    — lives inside this file.
#                      Replaces self._stop_evt.wait(0.033) in the main loop.
#                      Completely separate from DOZE (Q2): DOZE controls ESP32 +
#                      camera.enter_doze(); FPSController only controls how long
#                      the vision loop sleeps between frames.
#                      DOZE FPS = 1, IDLE FPS = 10, active FPS = 30.
# """

# import threading
# import time
# from collections import deque
# from typing import Callable, Dict, Optional

# from utils.logger        import get_logger
# from utils.timer         import CountdownTimer
# from core.state_manager  import StateMachine, State
# from vision.camera       import CameraStream
# from vision.face_detect  import FaceDetector
# from vision.face_recognition import FaceRecogniser, RecognitionResult
# from motion.motion_executor  import MotionExecutor
# from brain.engage        import EngageManager
# import config

# log = get_logger(__name__)

# # ── Tuning constants ──────────────────────────────────────────────────
# _STABLE_FACE_FRAMES    = 5
# _LOST_FACE_FRAMES      = 8
# _DETECT_HOLD_SEC       = 0.8
# _GREET_HOLD_SEC        = config.GREET_HOLD_SEC
# _SILENCE_TICK_INTERVAL = 1.0
# _INTERACT_HARD_TIMEOUT = 60.0


# # ══════════════════════════════════════════════════════════════════════
# # FPSController
# # Controls vision-loop sleep interval only.
# # Completely independent of DOZE (which manages ESP32 + camera hardware).
# # ══════════════════════════════════════════════════════════════════════

# class FPSController:
#     """
#     Controls how long the vision loop sleeps between frames.

#     Three modes (set by BehaviourManager as state changes):
#       'doze'   →  1 fps  (camera still polls, but rarely)
#       'idle'   → 10 fps  (watching for faces, low CPU)
#       'active' → 30 fps  (SCAN / DETECT / RECOGNIZE / GREET / INTERACT)

#     Usage
#     -----
#         fps = FPSController()
#         fps.set_mode('active')
#         ...
#         fps.throttle()   # call at bottom of every loop iteration
#     """

#     _INTERVALS: Dict[str, float] = {
#         "doze":   1.0,          # 1 fps
#         "idle":   0.10,         # 10 fps
#         "active": 0.033,        # ~30 fps
#     }

#     def __init__(self, initial_mode: str = "idle"):
#         self._interval = self._INTERVALS[initial_mode]
#         self._mode     = initial_mode
#         self._lock     = threading.Lock()

#     def set_mode(self, mode: str) -> None:
#         """Switch fps mode. mode ∈ {'doze', 'idle', 'active'}"""
#         with self._lock:
#             if mode not in self._INTERVALS:
#                 log.warning(f"[FPSController] unknown mode '{mode}' — ignored")
#                 return
#             if mode != self._mode:
#                 self._mode     = mode
#                 self._interval = self._INTERVALS[mode]
#                 log.debug(f"[FPSController] → {mode}  ({1/self._interval:.0f} fps)")

#     def throttle(self, stop_event: threading.Event) -> None:
#         """
#         Block for the current frame interval.
#         Respects stop_event so the loop exits promptly on shutdown.
#         """
#         with self._lock:
#             interval = self._interval
#         stop_event.wait(interval)

#     @property
#     def mode(self) -> str:
#         return self._mode


# # ══════════════════════════════════════════════════════════════════════
# # GreetingManager
# # Replaces recognizer.is_on_cooldown() / record_greeting().
# # Handles: per-person cooldown, absence reset, group queue, TTS.
# # ══════════════════════════════════════════════════════════════════════

# class GreetingManager:
#     """
#     Manages all greeting logic for the robot.

#     Responsibilities
#     ----------------
#     1. Per-person cooldown     — don't re-greet within GREET_COOLDOWN_SEC
#     2. Absence reset           — if person leaves for ABSENCE_RESET_SEC,
#                                  treat them as new on return (re-greet)
#     3. Group greeting queue    — when multiple faces appear simultaneously,
#                                  greet each in turn (FIFO, non-blocking)
#     4. Personalised text       — delegates to PersonalityManager.memory_greeting()
#     5. TTS execution           — calls the injected tts_fn

#     The FaceRecogniser is NOT consulted for cooldown/absence here —
#     GreetingManager owns that state entirely.

#     Parameters
#     ----------
#     tts_fn      : callable(str)->None
#         Injected TTS function. Receives the greeting string.
#     engage      : EngageManager
#         Needed to record_visit() and retrieve memory for personalised greetings.
#     cooldown_sec  : float  (default from config or 30s)
#     absence_sec   : float  (default 5s — if absent this long, reset cooldown)
#     """

#     def __init__(
#         self,
#         tts_fn:       Callable[[str], None],
#         engage:       EngageManager,
#         cooldown_sec: float = getattr(config, "GREET_COOLDOWN_SEC", 30.0),
#         absence_sec:  float = getattr(config, "GREET_ABSENCE_SEC",  5.0),
#     ):
#         self._tts         = tts_fn
#         self._engage      = engage
#         self._cooldown    = cooldown_sec
#         self._absence     = absence_sec

#         # name → timestamp of last greeting
#         self._last_greeted: Dict[str, float] = {}
#         # name → timestamp of last time seen in frame
#         self._last_seen:    Dict[str, float] = {}

#         # FIFO queue of (name, gesture, greeting_text) pending execution
#         self._queue: deque = deque()
#         self._lock  = threading.Lock()

#         log.info(
#             f"[GreetingManager] init — cooldown={cooldown_sec:.0f}s "
#             f"absence_reset={absence_sec:.0f}s"
#         )

#     # ── Called from _tick_scan with ALL detected faces ────────────────

#     def process_frame_faces(
#         self,
#         faces,
#         recognizer: FaceRecogniser,
#         frame,
#     ) -> None:
#         """
#         Process all faces detected in a single frame.

#         For each face:
#           - Run identification via recognizer.identify(face)
#           - Update last_seen timestamp
#           - If known and cooldown/absence conditions met → enqueue greeting

#         Called from _tick_scan (not _on_enter_greet) so that multi-face
#         scenarios are handled before the state machine transitions.

#         Parameters
#         ----------
#         faces      : list[FaceBox]   from FaceDetector.detect()
#         recognizer : FaceRecogniser
#         frame      : np.ndarray      current BGR frame (for crop if needed)
#         """
#         now = time.monotonic()
#         for face in faces:
#             result = recognizer.identify(face)
#             if not result.is_known:
#                 continue

#             name = result.name
#             self._update_seen(name, now)

#             if self._should_greet(name, now):
#                 self._enqueue(name)

#     # ── Called from _on_enter_greet (single identity, existing flow) ──

#     def greet_identity(
#         self,
#         identity: Optional[RecognitionResult],
#         motion:   MotionExecutor,
#         sm:       StateMachine,
#     ) -> None:
#         """
#         Execute greeting for a single recognised identity.
#         This is the hook called from _on_enter_greet —
#         it replaces the old recognizer.is_on_cooldown() / record_greeting() calls.

#         If identity is known:
#           - Check cooldown/absence via GreetingManager
#           - If on cooldown → skip to INTERACT directly
#           - Otherwise → play namaskar + speak personalised greeting + go INTERACT

#         If identity is unknown:
#           - Play greet gesture + go INTERACT (no TTS)

#         Runs in its own thread (same pattern as original GreetThread).
#         """
#         if identity and identity.is_known:
#             name = identity.name
#             now  = time.monotonic()

#             if not self._should_greet(name, now):
#                 log.info(f"[GreetingManager] {name!r} on cooldown — skip to INTERACT")
#                 sm.to_interact("cooldown-skip-greet")
#                 return

#             # Mark greeted immediately so concurrent calls don't double-greet
#             self._record_greeted(name, now)
#             memory   = self._engage.record_visit(name)
#             greeting = self._build_greeting(name, memory)
#             gesture  = "namaskar"

#             def _play():
#                 motion.play(gesture, blocking=True)
#                 if greeting:
#                     self._tts(greeting)
#                 time.sleep(_GREET_HOLD_SEC)
#                 sm.to_interact("greet-done")

#         else:
#             log.info("[GreetingManager] greeting unknown visitor")

#             def _play():
#                 motion.play("greet", blocking=True)
#                 time.sleep(_GREET_HOLD_SEC)
#                 sm.to_interact("greet-done")

#         threading.Thread(target=_play, daemon=True, name="GreetThread").start()

#     # ── Queue drain (optional — call from _tick_interact or a bg thread) ─

#     def drain_queue(self, motion: MotionExecutor) -> None:
#         """
#         Speak any queued group greetings that haven't fired yet.
#         Call from _tick_interact so pending greetings play once
#         the robot enters conversation mode after a group arrival.
#         """
#         with self._lock:
#             if not self._queue:
#                 return
#             name, gesture, text = self._queue.popleft()

#         log.info(f"[GreetingManager] drain_queue → greeting {name!r}")
#         motion.play(gesture, blocking=False)
#         if text:
#             self._tts(text)

#     # ── Internal helpers ──────────────────────────────────────────────

#     def _update_seen(self, name: str, now: float) -> None:
#         with self._lock:
#             self._last_seen[name] = now

#     def _should_greet(self, name: str, now: float) -> bool:
#         """
#         Returns True if this person should be greeted.
#         Two conditions either of which triggers a greeting:
#           1. Absent long enough (left and returned)   → absence reset
#           2. Enough time since last greeting           → cooldown expired
#         """
#         with self._lock:
#             last_seen    = self._last_seen.get(name, 0.0)
#             last_greeted = self._last_greeted.get(name, 0.0)

#             absent_for   = now - last_seen      # how long since we last saw them
#             since_greeted = now - last_greeted   # how long since we greeted them

#             # Absence reset: if they were gone long enough, treat as new arrival
#             if last_greeted > 0 and absent_for >= self._absence:
#                 return True

#             # Normal cooldown: never greeted, or cooldown expired
#             return since_greeted >= self._cooldown

#     def _record_greeted(self, name: str, now: float) -> None:
#         with self._lock:
#             self._last_greeted[name] = now
#             self._last_seen[name]    = now

#     def _enqueue(self, name: str) -> None:
#         """
#         Enqueue a greeting for name if not already queued.
#         Builds the greeting text immediately so memory is captured now.
#         """
#         with self._lock:
#             # Don't double-queue same person
#             if any(item[0] == name for item in self._queue):
#                 return

#         now    = time.monotonic()
#         self._record_greeted(name, now)
#         memory  = self._engage.record_visit(name)
#         text    = self._build_greeting(name, memory)
#         gesture = "namaskar"

#         with self._lock:
#             self._queue.append((name, gesture, text))
#             log.debug(f"[GreetingManager] queued greeting for {name!r} "
#                       f"(queue depth={len(self._queue)})")

#     def _build_greeting(self, name: str, memory: dict) -> str:
#         try:
#             from brain.personality import PersonalityManager
#             return PersonalityManager().memory_greeting(
#                 name        = name,
#                 last_topic  = memory.get("last_topic", ""),
#                 visit_count = memory.get("visit_count", 1),
#             )
#         except Exception as e:
#             log.warning(f"[GreetingManager] personality error: {e}")
#             return f"Hello {name}!"

#     def reset(self) -> None:
#         """Clear all state — useful on test reset or robot restart."""
#         with self._lock:
#             self._last_greeted.clear()
#             self._last_seen.clear()
#             self._queue.clear()

#     def __repr__(self) -> str:
#         with self._lock:
#             return (f"GreetingManager(known={list(self._last_greeted.keys())}, "
#                     f"queue={list(self._queue)})")


# # ══════════════════════════════════════════════════════════════════════
# # BehaviourManager
# # ══════════════════════════════════════════════════════════════════════

# class BehaviourManager:
#     """
#     Parameters
#     ----------
#     motion           : MotionExecutor
#     camera           : CameraStream
#     detector         : FaceDetector
#     recognizer       : FaceRecogniser
#     state_machine    : StateMachine
#     simulate         : bool
#     idle_timeout_sec : float
#     tts_fn           : callable(str)->None  optional TTS. Defaults to print.
#     """

#     def __init__(
#         self,
#         motion:           MotionExecutor,
#         camera:           CameraStream,
#         detector:         FaceDetector,
#         recognizer:       FaceRecogniser,
#         state_machine:    StateMachine,
#         simulate:         bool  = True,
#         idle_timeout_sec: float = 300.0,
#         tts_fn=None,
#     ):
#         self.motion     = motion
#         self.camera     = camera
#         self.detector   = detector
#         self.recognizer = recognizer
#         self.sm         = state_machine
#         self.simulate   = simulate
#         self._tts       = tts_fn or self._default_tts

#         self._stop_evt  = threading.Event()
#         self._thread: Optional[threading.Thread] = None

#         self._face_seen_count = 0
#         self._face_lost_count = 0
#         self._last_identity: Optional[RecognitionResult] = None
#         self._detect_start: Optional[float] = None

#         # Conversation engagement manager
#         self._engage = EngageManager()
#         self._last_silence_tick: float = 0.0

#         # Hard timeout for INTERACT
#         self._interact_timer = CountdownTimer(
#             duration  = _INTERACT_HARD_TIMEOUT,
#             on_expire = self._on_interact_hard_timeout,
#             name      = "interact-hard-timeout",
#         )

#         # ── NEW: FPSController — replaces self._stop_evt.wait(0.033) ──
#         self._fps = FPSController(initial_mode="idle")

#         # ── NEW: GreetingManager — replaces recognizer cooldown calls ─
#         self._greeter = GreetingManager(
#             tts_fn      = self._tts,
#             engage      = self._engage,
#             cooldown_sec = getattr(config, "GREET_COOLDOWN_SEC", 30.0),
#             absence_sec  = getattr(config, "GREET_ABSENCE_SEC",  5.0),
#         )

#         self._register_hooks()
#         log.info("[BehaviourManager] initialised")

#     # ── TTS stub ──────────────────────────────────────────────────────

#     @staticmethod
#     def _default_tts(text: str) -> None:
#         print(f"[ROBOT SPEAKS] {text}")

#     # ── Lifecycle ─────────────────────────────────────────────────────

#     def start(self) -> None:
#         self.sm.start()
#         self._stop_evt.clear()
#         self._thread = threading.Thread(
#             target=self._loop, daemon=True, name="BehaviourLoop"
#         )
#         self._thread.start()
#         log.info("[BehaviourManager] behaviour loop started")

#     def stop(self) -> None:
#         if self._stop_evt.is_set():
#             return   # already stopped — prevent double-release
#         log.info("[BehaviourManager] stopping...")
#         self._stop_evt.set()
#         self.sm.stop()
#         self._interact_timer.cancel()
#         if self._thread:
#             self._thread.join(timeout=5.0)
#         self.motion.shutdown()
#         self.camera.release()
#         log.info("[BehaviourManager] stopped")

#     # ── Main loop ─────────────────────────────────────────────────────

#     def _loop(self) -> None:
#         log.info("[BehaviourManager] loop running")
#         while not self._stop_evt.is_set():
#             state = self.sm.state
#             frame = self.camera.get_frame()

#             if   state == State.DOZE:      self._tick_doze(frame)
#             elif state == State.IDLE:      self._tick_idle(frame)
#             elif state == State.SCAN:      self._tick_scan(frame)
#             elif state == State.DETECT:    self._tick_detect(frame)
#             elif state == State.RECOGNIZE: self._tick_recognize(frame)
#             elif state == State.GREET:     pass   # hook-driven
#             elif state == State.INTERACT:  self._tick_interact()
#             elif state == State.WAKE:      pass   # hook-driven
#             elif state == State.ERROR:     self._stop_evt.wait(2.0)

#             # ── FPSController throttle (replaces fixed wait(0.033)) ───
#             self._fps.throttle(self._stop_evt)

#     # ── Per-state ticks ───────────────────────────────────────────────

#     def _tick_idle(self, frame) -> None:
#         if frame is None:
#             return
#         faces = self.detector.detect(frame)
#         if faces:
#             self.sm.face_activity()
#             self._face_seen_count += 1
#             if self._face_seen_count >= _STABLE_FACE_FRAMES:
#                 self._face_seen_count = 0
#                 self.sm.to_scan("face-motion-in-idle")
#         else:
#             self._face_seen_count = 0

#     def _tick_scan(self, frame) -> None:
#         """
#         SCAN tick — extended to pass ALL faces to GreetingManager.

#         Original logic (primary face stability check) is unchanged.
#         GreetingManager.process_frame_faces() runs in parallel on the
#         full face list so group arrivals are tracked from the first frame
#         they appear, before the state machine transitions to GREET.
#         """
#         if frame is None:
#             return
#         faces = self.detector.detect(frame)

#         # ── NEW: feed all faces to GreetingManager for presence tracking ──
#         if faces:
#             self._greeter.process_frame_faces(faces, self.recognizer, frame)

#         # ── Original primary-face stability logic (unchanged) ─────────
#         if faces:
#             self.sm.face_activity()
#             primary = faces[0]
#             if primary.is_large_enough:
#                 self._face_seen_count += 1
#                 if self._face_seen_count >= _STABLE_FACE_FRAMES:
#                     self._face_seen_count = 0
#                     self._face_lost_count = 0
#                     self.sm.to_detect("stable-face")
#             else:
#                 self._face_seen_count = max(0, self._face_seen_count - 1)
#         else:
#             self._face_lost_count += 1
#             self._face_seen_count = 0

#     def _tick_detect(self, frame) -> None:
#         if frame is None:
#             return
#         faces = self.detector.detect(frame)
#         if not faces:
#             self._face_lost_count += 1
#             if self._face_lost_count >= _LOST_FACE_FRAMES:
#                 log.info("[BehaviourManager] face lost in DETECT → SCAN")
#                 self._face_lost_count = 0
#                 self._detect_start = None
#                 self.sm.to_scan("face-lost")
#             return

#         self.sm.face_activity()
#         self._face_lost_count = 0
#         primary = faces[0]

#         if self._detect_start is None:
#             self._detect_start = time.monotonic()

#         if time.monotonic() - self._detect_start >= _DETECT_HOLD_SEC:
#             self._detect_start = None
#             crop = primary.crop(frame)
#             self.recognizer.recognize_async(crop)
#             self.sm.to_recognize("face-confirmed")

#     def _tick_recognize(self, frame) -> None:
#         if self.recognizer.result_ready():
#             result = self.recognizer.get_result()
#             self._last_identity = result
#             log.info(f"[BehaviourManager] recognition result: {result}")
#             self.sm.to_greet(f"recognized-as-{result.name}")

#     def _tick_interact(self) -> None:
#         """
#         INTERACT tick — runs every 33ms (controlled by FPSController 'active').
#         Silence handling delegated to EngageManager once per second.
#         Also drains any pending group greetings from GreetingManager queue.
#         """
#         now = time.monotonic()

#         # ── NEW: drain queued group greetings ─────────────────────────
#         self._greeter.drain_queue(self.motion)

#         # ── Original silence logic (unchanged) ────────────────────────
#         if now - self._last_silence_tick < _SILENCE_TICK_INTERVAL:
#             return
#         self._last_silence_tick = now

#         action = self._engage.on_silence_tick()

#         if action.exit_interact:
#             log.info("[BehaviourManager] EngageManager → exit INTERACT")
#             self.sm.to_idle("engage-silence-exit")
#             return

#         if action.speak:
#             self._tts(action.speak)

#         if action.gesture:
#             self.motion.play(action.gesture, blocking=False)

#     def _tick_doze(self, frame) -> None:
#         if frame is None:
#             return
#         faces = self.detector.detect(frame)
#         if faces:
#             log.info("[BehaviourManager] face detected in DOZE → WAKE")
#             self.sm.to_wake("face-in-doze")

#     # ── Public: wire STT output here ──────────────────────────────────

#     def on_user_utterance(self, text: str, intent: str) -> None:
#         person_name = (
#             self._last_identity.name
#             if self._last_identity and self._last_identity.is_known
#             else None
#         )

#         result = self._engage.process(text, intent, person_name=person_name)

#         log.debug(
#             f"[BehaviourManager] utterance — shallow={result.is_shallow} "
#             f"score={result.engagement_score}"
#         )

#         if result.should_inject_topic:
#             self.motion.play("thinking", blocking=False)
#             time.sleep(0.5)
#             self._tts(result.topic_text)
#         elif result.should_follow_up:
#             self._tts(result.follow_up_text)

#         if result.engagement_score >= 7 and not result.is_shallow:
#             self.motion.play("explain", blocking=False)
#         elif result.engagement_score <= 3:
#             self.motion.play("thinking", blocking=False)

#     # ── State machine hooks ────────────────────────────────────────────

#     def _register_hooks(self) -> None:
#         self.sm.on_enter(State.IDLE,     self._on_enter_idle)
#         self.sm.on_enter(State.SCAN,     self._on_enter_scan)
#         self.sm.on_enter(State.GREET,    self._on_enter_greet)
#         self.sm.on_enter(State.INTERACT, self._on_enter_interact)
#         self.sm.on_enter(State.DOZE,     self._on_enter_doze)
#         self.sm.on_enter(State.WAKE,     self._on_enter_wake)
#         self.sm.on_enter(State.ERROR,    self._on_enter_error)

#     def _on_enter_idle(self, prev: State) -> None:
#         self._face_seen_count = 0
#         self._face_lost_count = 0
#         # ── NEW: switch to idle FPS ────────────────────────────────────
#         self._fps.set_mode("idle")
#         self.motion.play(config.IDLE_GESTURE, blocking=False)

#     def _on_enter_scan(self, prev: State) -> None:
#         self._face_seen_count = 0
#         self._face_lost_count = 0
#         # ── NEW: switch to active FPS ──────────────────────────────────
#         self._fps.set_mode("active")
#         self.motion.play("greet", blocking=False)

#     def _on_enter_greet(self, prev: State) -> None:
#         """
#         Replaced: no longer calls recognizer.is_on_cooldown() or
#         recognizer.record_greeting() directly.
#         Delegates entirely to GreetingManager.greet_identity() which
#         owns cooldown/absence state and TTS execution.
#         """
#         # ── NEW: delegate to GreetingManager ──────────────────────────
#         self._greeter.greet_identity(
#             identity = self._last_identity,
#             motion   = self.motion,
#             sm       = self.sm,
#         )

#     def _on_enter_interact(self, prev: State) -> None:
#         person_name = (
#             self._last_identity.name
#             if self._last_identity and self._last_identity.is_known
#             else None
#         )
#         self._engage.set_person(person_name)
#         self._engage.reset_session()
#         self._last_silence_tick = time.monotonic()
#         self._interact_timer.start()
#         # ── NEW: active FPS during conversation ────────────────────────
#         self._fps.set_mode("active")
#         log.info(
#             f"[BehaviourManager] INTERACT start — person={person_name!r} "
#             f"hard-cap={_INTERACT_HARD_TIMEOUT:.0f}s"
#         )
#         # TODO: start Whisper STT listener here

#     def _on_enter_doze(self, prev: State) -> None:
#         log.info("[BehaviourManager] entering DOZE")
#         self.motion.stop_current()
#         # ── NEW: switch to doze FPS (1 fps vision loop) ───────────────
#         # Separate from camera.set_doze() which controls hardware FPS
#         self._fps.set_mode("doze")
#         self.camera.set_doze(True)
#         if not self.simulate:
#             self._send_esp32_sleep()

#     def _on_enter_wake(self, prev: State) -> None:
#         log.info("[BehaviourManager] WAKE — restoring")
#         # ── NEW: restore active FPS immediately on wake ───────────────
#         self._fps.set_mode("active")
#         self.camera.set_doze(False)
#         if not self.simulate:
#             self._send_esp32_wake()

#         def _wake_then_scan():
#             self.motion.play("greet", blocking=True)
#             self.sm.to_scan("wake-complete")

#         threading.Thread(target=_wake_then_scan,
#                          daemon=True, name="WakeThread").start()

#     def _on_enter_error(self, prev: State) -> None:
#         log.error("[BehaviourManager] ERROR — homing arms")
#         try:
#             self.motion.shutdown()
#         except Exception:
#             pass

#     # ── Timer callbacks ───────────────────────────────────────────────

#     def _on_interact_hard_timeout(self) -> None:
#         log.info("[BehaviourManager] INTERACT hard timeout → IDLE")
#         self.sm.to_idle("interact-hard-timeout")

#     # ── Helpers ───────────────────────────────────────────────────────

#     def _send_esp32_sleep(self) -> None:
#         try:
#             sc = self.motion._controller
#             if hasattr(sc, '_send'):
#                 sc._send({"sleep": True})
#                 log.info("[BehaviourManager] ESP32 sleep sent")
#         except Exception as e:
#             log.warning(f"[BehaviourManager] ESP32 sleep failed: {e}")

#     def _send_esp32_wake(self) -> None:
#         try:
#             sc = self.motion._controller
#             if hasattr(sc, '_send'):
#                 sc._send({"wake": True})
#                 log.info("[BehaviourManager] ESP32 wake sent")
#         except Exception as e:
#             log.warning(f"[BehaviourManager] ESP32 wake failed: {e}")

#     def __repr__(self):
#         return (f"BehaviourManager(state={self.sm.state.name}, "
#                 f"simulate={self.simulate}, "
#                 f"score={self._engage.engagement_score})")


# """
# behavior/behavior_manager.py
# ============================
# The BehaviourManager is the brain of the V2 Premium Robot.

# It runs a continuous loop that:
#   1. Reads a frame from the camera
#   2. Detects faces (FaceDetector)
#   3. Drives the state machine (StateMachine)
#   4. Triggers the right gesture via MotionExecutor
#   5. Manages DOZE mode (camera → low FPS, ESP32 sleep command)
#   6. Drives conversation engagement via EngageManager

# State → behaviour mapping:
#   IDLE      → play ideal (idle float) gesture, watch camera
#   SCAN      → play explain gesture, look for stable face
#   DETECT    → hold current pose, confirm face is real
#   RECOGNIZE → run DeepFace recognition
#   GREET     → play greet / namaskar + personalised memory greeting
#   INTERACT  → engagement loop (shallow ack detection, topic injection, silence)
#   DOZE      → stop idle gesture, send ESP32 sleep, camera → 1 fps
#   WAKE      → play wake-up gesture, restore normal FPS
#   ERROR     → home arms, log error

# Integration notes (v2 — GreetingManager + FPSController):
#   GreetingManager  — lives inside this file (as answered Q3).
#                      Replaces recognizer.is_on_cooldown() / record_greeting().
#                      Handles: per-person cooldown, absence reset, group greeting
#                      queue, personalised greeting text via PersonalityManager.
#                      Receives tts_fn injected from outside (Q1: option 1+3).

#   FPSController    — lives inside this file.
#                      Replaces self._stop_evt.wait(0.033) in the main loop.
#                      Completely separate from DOZE (Q2): DOZE controls ESP32 +
#                      camera.enter_doze(); FPSController only controls how long
#                      the vision loop sleeps between frames.
#                      DOZE FPS = 1, IDLE FPS = 10, active FPS = 30.
# """

# import threading
# import time
# from collections import deque
# from typing import Callable, Dict, Optional

# from utils.logger        import get_logger
# from utils.timer         import CountdownTimer
# from core.state_manager  import StateMachine, State
# from vision.camera       import CameraStream
# from vision.face_detect  import FaceDetector
# from vision.face_recognition import FaceRecogniser, RecognitionResult
# from motion.motion_executor  import MotionExecutor
# from brain.engage        import EngageManager
# import config

# log = get_logger(__name__)

# # ── Tuning constants ──────────────────────────────────────────────────
# _STABLE_FACE_FRAMES    = 5
# _LOST_FACE_FRAMES      = 8
# _DETECT_HOLD_SEC       = 0.8
# _GREET_HOLD_SEC        = config.GREET_HOLD_SEC
# _SILENCE_TICK_INTERVAL = 1.0
# _INTERACT_HARD_TIMEOUT = 60.0


# # ══════════════════════════════════════════════════════════════════════
# # FPSController
# # Controls vision-loop sleep interval only.
# # Completely independent of DOZE (which manages ESP32 + camera hardware).
# # ══════════════════════════════════════════════════════════════════════

# class FPSController:
#     """
#     Controls how long the vision loop sleeps between frames.

#     Three modes (set by BehaviourManager as state changes):
#       'doze'   →  1 fps  (camera still polls, but rarely)
#       'idle'   → 10 fps  (watching for faces, low CPU)
#       'active' → 30 fps  (SCAN / DETECT / RECOGNIZE / GREET / INTERACT)

#     Usage
#     -----
#         fps = FPSController()
#         fps.set_mode('active')
#         ...
#         fps.throttle()   # call at bottom of every loop iteration
#     """

#     _INTERVALS: Dict[str, float] = {
#         "doze":   1.0,          # 1 fps
#         "idle":   0.10,         # 10 fps
#         "active": 0.033,        # ~30 fps
#     }

#     def __init__(self, initial_mode: str = "idle"):
#         self._interval = self._INTERVALS[initial_mode]
#         self._mode     = initial_mode
#         self._lock     = threading.Lock()

#     def set_mode(self, mode: str) -> None:
#         """Switch fps mode. mode ∈ {'doze', 'idle', 'active'}"""
#         with self._lock:
#             if mode not in self._INTERVALS:
#                 log.warning(f"[FPSController] unknown mode '{mode}' — ignored")
#                 return
#             if mode != self._mode:
#                 self._mode     = mode
#                 self._interval = self._INTERVALS[mode]
#                 log.debug(f"[FPSController] → {mode}  ({1/self._interval:.0f} fps)")

#     def throttle(self, stop_event: threading.Event) -> None:
#         """
#         Block for the current frame interval.
#         Respects stop_event so the loop exits promptly on shutdown.
#         """
#         with self._lock:
#             interval = self._interval
#         stop_event.wait(interval)

#     @property
#     def mode(self) -> str:
#         return self._mode


# # ══════════════════════════════════════════════════════════════════════
# # GreetingManager
# # Replaces recognizer.is_on_cooldown() / record_greeting().
# # Handles: per-person cooldown, absence reset, group queue, TTS.
# # ══════════════════════════════════════════════════════════════════════

# class GreetingManager:
#     """
#     Manages all greeting logic for the robot.

#     Responsibilities
#     ----------------
#     1. Per-person cooldown     — don't re-greet within GREET_COOLDOWN_SEC
#     2. Absence reset           — if person leaves for ABSENCE_RESET_SEC,
#                                  treat them as new on return (re-greet)
#     3. Group greeting queue    — when multiple faces appear simultaneously,
#                                  greet each in turn (FIFO, non-blocking)
#     4. Personalised text       — delegates to PersonalityManager.memory_greeting()
#     5. TTS execution           — calls the injected tts_fn

#     The FaceRecogniser is NOT consulted for cooldown/absence here —
#     GreetingManager owns that state entirely.

#     Parameters
#     ----------
#     tts_fn      : callable(str)->None
#         Injected TTS function. Receives the greeting string.
#     engage      : EngageManager
#         Needed to record_visit() and retrieve memory for personalised greetings.
#     cooldown_sec  : float  (default from config or 30s)
#     absence_sec   : float  (default 5s — if absent this long, reset cooldown)
#     """

#     def __init__(
#         self,
#         tts_fn:       Callable[[str], None],
#         engage:       EngageManager,
#         cooldown_sec: float = getattr(config, "GREET_COOLDOWN_SEC", 30.0),
#         absence_sec:  float = getattr(config, "GREET_ABSENCE_SEC",  5.0),
#     ):
#         self._tts         = tts_fn
#         self._engage      = engage
#         self._cooldown    = cooldown_sec
#         self._absence     = absence_sec

#         # name → timestamp of last greeting
#         self._last_greeted: Dict[str, float] = {}
#         # name → timestamp of last time seen in frame
#         self._last_seen:    Dict[str, float] = {}

#         # FIFO queue of (name, gesture, greeting_text) pending execution
#         self._queue: deque = deque()
#         self._lock  = threading.Lock()

#         log.info(
#             f"[GreetingManager] init — cooldown={cooldown_sec:.0f}s "
#             f"absence_reset={absence_sec:.0f}s"
#         )

#     # ── Called from _tick_scan with ALL detected faces ────────────────

#     def process_frame_faces(
#         self,
#         faces,
#         recognizer: FaceRecogniser,
#         frame,
#     ) -> None:
#         """
#         Process all faces detected in a single frame.

#         For each face:
#           - Run identification via recognizer.identify(face)
#           - Update last_seen timestamp
#           - If known and cooldown/absence conditions met → enqueue greeting

#         Called from _tick_scan (not _on_enter_greet) so that multi-face
#         scenarios are handled before the state machine transitions.

#         Parameters
#         ----------
#         faces      : list[FaceBox]   from FaceDetector.detect()
#         recognizer : FaceRecogniser
#         frame      : np.ndarray      current BGR frame (for crop if needed)
#         """
#         now = time.monotonic()
#         for face in faces:
#             result = recognizer.identify(face)
#             if not result.is_known:
#                 continue

#             name = result.name
#             self._update_seen(name, now)

#             if self._should_greet(name, now):
#                 self._enqueue(name)

#     # ── Called from _on_enter_greet (single identity, existing flow) ──

#     def greet_identity(
#         self,
#         identity: Optional[RecognitionResult],
#         motion:   MotionExecutor,
#         sm:       StateMachine,
#     ) -> None:
#         """
#         Execute greeting for a single recognised identity.
#         This is the hook called from _on_enter_greet —
#         it replaces the old recognizer.is_on_cooldown() / record_greeting() calls.

#         If identity is known:
#           - Check cooldown/absence via GreetingManager
#           - If on cooldown → skip to INTERACT directly
#           - Otherwise → play namaskar + speak personalised greeting + go INTERACT

#         If identity is unknown:
#           - Play greet gesture + go INTERACT (no TTS)

#         Runs in its own thread (same pattern as original GreetThread).
#         """
#         if identity and identity.is_known:
#             name = identity.name
#             now  = time.monotonic()

#             if not self._should_greet(name, now):
#                 log.info(f"[GreetingManager] {name!r} on cooldown — skip to INTERACT")
#                 sm.to_interact("cooldown-skip-greet")
#                 return

#             # Mark greeted immediately so concurrent calls don't double-greet
#             self._record_greeted(name, now)
#             memory   = self._engage.record_visit(name)
#             greeting = self._build_greeting(name, memory)
#             gesture  = "namaskar"

#             def _play():
#                 motion.play(gesture, blocking=True)
#                 if greeting:
#                     self._tts(greeting)
#                 time.sleep(_GREET_HOLD_SEC)
#                 sm.to_interact("greet-done")

#         else:
#             log.info("[GreetingManager] greeting unknown visitor")

#             def _play():
#                 motion.play("greet", blocking=True)
#                 time.sleep(_GREET_HOLD_SEC)
#                 sm.to_interact("greet-done")

#         threading.Thread(target=_play, daemon=True, name="GreetThread").start()

#     # ── Queue drain (optional — call from _tick_interact or a bg thread) ─

#     def drain_queue(self, motion: MotionExecutor) -> None:
#         """
#         Speak any queued group greetings that haven't fired yet.
#         Call from _tick_interact so pending greetings play once
#         the robot enters conversation mode after a group arrival.
#         """
#         with self._lock:
#             if not self._queue:
#                 return
#             name, gesture, text = self._queue.popleft()

#         log.info(f"[GreetingManager] drain_queue → greeting {name!r}")
#         motion.play(gesture, blocking=False)
#         if text:
#             self._tts(text)

#     # ── Internal helpers ──────────────────────────────────────────────

#     def _update_seen(self, name: str, now: float) -> None:
#         with self._lock:
#             self._last_seen[name] = now

#     def _should_greet(self, name: str, now: float) -> bool:
#         """
#         Returns True if this person should be greeted.
#         Two conditions either of which triggers a greeting:
#           1. Absent long enough (left and returned)   → absence reset
#           2. Enough time since last greeting           → cooldown expired
#         """
#         with self._lock:
#             last_seen    = self._last_seen.get(name, 0.0)
#             last_greeted = self._last_greeted.get(name, 0.0)

#             absent_for   = now - last_seen      # how long since we last saw them
#             since_greeted = now - last_greeted   # how long since we greeted them

#             # Absence reset: if they were gone long enough, treat as new arrival
#             if last_greeted > 0 and absent_for >= self._absence:
#                 return True

#             # Normal cooldown: never greeted, or cooldown expired
#             return since_greeted >= self._cooldown

#     def _record_greeted(self, name: str, now: float) -> None:
#         with self._lock:
#             self._last_greeted[name] = now
#             self._last_seen[name]    = now

#     def _enqueue(self, name: str) -> None:
#         """
#         Enqueue a greeting for name if not already queued.
#         Builds the greeting text immediately so memory is captured now.
#         """
#         with self._lock:
#             # Don't double-queue same person
#             if any(item[0] == name for item in self._queue):
#                 return

#         now    = time.monotonic()
#         self._record_greeted(name, now)
#         memory  = self._engage.record_visit(name)
#         text    = self._build_greeting(name, memory)
#         gesture = "namaskar"

#         with self._lock:
#             self._queue.append((name, gesture, text))
#             log.debug(f"[GreetingManager] queued greeting for {name!r} "
#                       f"(queue depth={len(self._queue)})")

#     def _build_greeting(self, name: str, memory: dict) -> str:
#         try:
#             from brain.personality import PersonalityManager
#             return PersonalityManager().memory_greeting(
#                 name        = name,
#                 last_topic  = memory.get("last_topic", ""),
#                 visit_count = memory.get("visit_count", 1),
#             )
#         except Exception as e:
#             log.warning(f"[GreetingManager] personality error: {e}")
#             return f"Hello {name}!"

#     def reset(self) -> None:
#         """Clear all state — useful on test reset or robot restart."""
#         with self._lock:
#             self._last_greeted.clear()
#             self._last_seen.clear()
#             self._queue.clear()

#     def __repr__(self) -> str:
#         with self._lock:
#             return (f"GreetingManager(known={list(self._last_greeted.keys())}, "
#                     f"queue={list(self._queue)})")





