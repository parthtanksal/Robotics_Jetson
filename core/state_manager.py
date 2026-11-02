"""
core/state_manager.py
=====================
Finite State Machine for the V2 Premium Robot.

States:
  IDLE       — robot is on, idle gesture playing, watching for faces
  SCAN       — face motion detected, camera actively scanning
  DETECT     — face found in frame, confirming it's real / stable
  RECOGNIZE  — running DeepFace recognition
  GREET      — play greeting gesture + TTS (known/unknown)
  INTERACT   — conversation loop active
  DOZE       — low-power mode after IDLE_TIMEOUT with no activity
               ESP32 sleeps, camera still polls at low FPS, idle gesture stops
  WAKE       — transitioning from DOZE back to IDLE
  ERROR      — non-recoverable subsystem failure

Transitions:
  IDLE      --[face motion detected]-->        SCAN
  IDLE      --[idle timer expires]-->           DOZE
  SCAN      --[stable face in frame]-->         DETECT
  SCAN      --[scan timeout]-->                 IDLE
  DETECT    --[face confirmed]-->               RECOGNIZE
  DETECT    --[face lost]-->                    SCAN
  RECOGNIZE --[identity result]-->              GREET
  RECOGNIZE --[recognition timeout]-->          GREET (as unknown)
  GREET     --[greeting done]-->                INTERACT
  INTERACT  --[conversation ends]-->            IDLE
  INTERACT  --[person leaves]-->                IDLE
  DOZE      --[face detected in doze poll]-->   WAKE
  WAKE      --[wake sequence done]-->           SCAN
  ANY       --[critical error]-->               ERROR
"""

import threading
import time
from enum import Enum, auto
from typing import Callable, Dict, Optional

from utils.logger import get_logger
from utils.timer  import WatchdogTimer, CountdownTimer

log = get_logger(__name__)


# ── State enum ───────────────────────────────────────────────────────

class State(Enum):
    IDLE      = auto()
    SCAN      = auto()
    DETECT    = auto()
    RECOGNIZE = auto()
    GREET     = auto()
    INTERACT  = auto()
    DOZE      = auto()
    WAKE      = auto()
    ERROR     = auto()


# ── Valid transitions (guard table) ──────────────────────────────────

_ALLOWED: Dict[State, set] = {
    State.IDLE:      {State.SCAN, State.DOZE, State.ERROR, State.INTERACT},
    State.SCAN:      {State.IDLE, State.DETECT, State.ERROR},
    State.DETECT:    {State.SCAN, State.RECOGNIZE, State.GREET ,State.ERROR},
    State.RECOGNIZE: {State.GREET, State.ERROR},
    State.GREET:     {State.INTERACT, State.IDLE, State.ERROR},
    State.INTERACT:  {State.IDLE, State.ERROR},
    State.DOZE:      {State.WAKE, State.ERROR},
    State.WAKE:      {State.SCAN, State.IDLE, State.ERROR},
    State.ERROR:     {State.IDLE},   # manual reset only
}


# ── State machine ────────────────────────────────────────────────────

class StateMachine:
    """
    Thread-safe state machine with enter/exit hooks and timers.

    Parameters
    ----------
    idle_timeout_sec : float
        Seconds of no face activity before IDLE → DOZE.
        Default 300 s (5 min). Set via config.
    scan_timeout_sec : float
        Seconds in SCAN with no stable face before → IDLE.
    on_enter : dict[State, Callable]
        Callbacks called when entering each state.
        Signature: callback(previous_state: State) -> None
    on_exit : dict[State, Callable]
        Callbacks called when leaving each state.
        Signature: callback(next_state: State) -> None
    """

    def __init__(
        self,
        idle_timeout_sec: float = 300.0,
        scan_timeout_sec: float = 10.0,
    ):
        self._state    = State.IDLE
        self._previous = State.IDLE
        self._lock     = threading.RLock()

        self._on_enter: Dict[State, Callable] = {}
        self._on_exit:  Dict[State, Callable] = {}

        self._idle_timeout  = idle_timeout_sec
        self._scan_timeout  = scan_timeout_sec

        # Watchdog: pet it whenever a face is detected.
        # If not petted for idle_timeout_sec → trigger DOZE.
        self._idle_watchdog = WatchdogTimer(
            timeout    = idle_timeout_sec,
            on_timeout = self._on_idle_timeout,
            name       = "idle-watchdog",
        )

        # Scan timeout: if SCAN runs too long without a stable face → IDLE
        self._scan_timer = CountdownTimer(
            duration   = scan_timeout_sec,
            on_expire  = self._on_scan_timeout,
            name       = "scan-timeout",
        )

        # Track state entry time
        self._state_entered_at: float = time.monotonic()

        # Stats
        self._transition_count: int = 0

        log.info(
            f"[StateMachine] initialised — idle_timeout={idle_timeout_sec:.0f}s "
            f"scan_timeout={scan_timeout_sec:.0f}s"
        )

    # ── Hook registration ────────────────────────────────────────────

    def on_enter(self, state: State, callback: Callable) -> None:
        """Register a callback to fire when entering `state`."""
        self._on_enter[state] = callback

    def on_exit(self, state: State, callback: Callable) -> None:
        """Register a callback to fire when leaving `state`."""
        self._on_exit[state] = callback

    # ── Core transition ──────────────────────────────────────────────

    def transition(self, new_state: State, reason: str = "") -> bool:
        """
        Request a transition to `new_state`.

        Returns True if the transition was accepted, False if rejected
        (invalid transition from current state).
        """
        with self._lock:
            current = self._state
            allowed = _ALLOWED.get(current, set())

            if new_state not in allowed:
                log.warning(
                    f"[StateMachine] REJECTED {current.name} → {new_state.name}"
                    + (f" ({reason})" if reason else "")
                )
                return False

            # Exit current
            exit_cb = self._on_exit.get(current)
            if exit_cb:
                try:
                    exit_cb(new_state)
                except Exception as e:
                    log.error(f"[StateMachine] on_exit({current.name}) error: {e}")

            self._previous = current
            self._state    = new_state
            self._state_entered_at = time.monotonic()
            self._transition_count += 1

            log.info(
                f"[StateMachine] {current.name} → {new_state.name}"
                + (f"  [{reason}]" if reason else "")
            )

            # Manage internal timers on state entry
            self._manage_timers(new_state)

            # Enter new
            enter_cb = self._on_enter.get(new_state)
            if enter_cb:
                try:
                    enter_cb(current)
                except Exception as e:
                    log.error(f"[StateMachine] on_enter({new_state.name}) error: {e}")

            return True

    # ── Convenience transition helpers ───────────────────────────────

    def to_idle(self,    reason=""):  return self.transition(State.IDLE,      reason)
    def to_scan(self,    reason=""):  return self.transition(State.SCAN,      reason)
    def to_detect(self,  reason=""):  return self.transition(State.DETECT,    reason)
    def to_recognize(self,reason=""): return self.transition(State.RECOGNIZE, reason)
    def to_greet(self,   reason=""):  return self.transition(State.GREET,     reason)
    def to_interact(self,reason=""):  return self.transition(State.INTERACT,  reason)
    def to_doze(self,    reason=""):  return self.transition(State.DOZE,      reason)
    def to_wake(self,    reason=""):  return self.transition(State.WAKE,      reason)
    def to_error(self,   reason=""):  return self.transition(State.ERROR,     reason)

    # ── Activity signal ──────────────────────────────────────────────

    def face_activity(self) -> None:
        """
        Signal that a face was detected this frame.
        Pets the idle watchdog — prevents DOZE trigger.
        Call this from the vision loop every time a face is present.
        """
        self._idle_watchdog.pet()

    # ── Properties ───────────────────────────────────────────────────

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    @property
    def previous(self) -> State:
        with self._lock:
            return self._previous

    @property
    def in_state(self) -> str:
        return self._state.name

    @property
    def time_in_state(self) -> float:
        return time.monotonic() - self._state_entered_at

    @property
    def is_dozing(self) -> bool:
        return self._state == State.DOZE

    @property
    def is_active(self) -> bool:
        """True if robot is actively interacting (not IDLE/DOZE/WAKE)."""
        return self._state in {State.DETECT, State.RECOGNIZE,
                               State.GREET, State.INTERACT}

    @property
    def idle_seconds(self) -> float:
        """Seconds since last face activity."""
        return self._idle_watchdog.idle_seconds

    def status(self) -> dict:
        return {
            "state":             self._state.name,
            "previous":          self._previous.name,
            "time_in_state_sec": round(self.time_in_state, 1),
            "idle_seconds":      round(self.idle_seconds, 1),
            "idle_timeout_sec":  self._idle_timeout,
            "transitions":       self._transition_count,
        }

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self) -> None:
        """Start timers. Call after registering all hooks."""
        self._idle_watchdog.start()
        log.info("[StateMachine] started — watchdog running")

    def stop(self) -> None:
        """Stop all timers cleanly."""
        self._idle_watchdog.stop()
        self._scan_timer.cancel()
        log.info("[StateMachine] stopped")

    # ── Internal timer management ────────────────────────────────────

    def _manage_timers(self, new_state: State) -> None:
        """Start/stop timers based on new state."""
        if new_state == State.SCAN:
            self._scan_timer.start()
        else:
            self._scan_timer.cancel()

        # In DOZE, the idle watchdog is paused — no need to pet it.
        # We restart it on WAKE so it correctly times the next idle period.
        if new_state == State.DOZE:
            self._idle_watchdog.stop()
        elif new_state == State.WAKE or new_state == State.IDLE:
            if not self._idle_watchdog._running:
                self._idle_watchdog.start()

    # ── Timer callbacks (fire from background threads) ───────────────

    def _on_idle_timeout(self) -> None:
        """Called by watchdog when robot has been idle too long."""
        with self._lock:
            if self._state == State.IDLE:
                log.info(
                    f"[StateMachine] idle watchdog fired after "
                    f"{self._idle_timeout:.0f}s — entering DOZE"
                )
                # Fire transition without holding lock (transition re-acquires)
        # Must call outside lock to avoid deadlock with transition()
        self.transition(State.DOZE, "idle-timeout")

    def _on_scan_timeout(self) -> None:
        """Called when SCAN times out without a stable face."""
        with self._lock:
            if self._state == State.SCAN:
                pass
        self.transition(State.IDLE, "scan-timeout")