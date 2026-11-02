"""
utils/timer.py
==============
Precision timers used by the state machine and behaviour manager.

Classes:
  CountdownTimer  — fires a callback or sets a flag after N seconds
  WatchdogTimer   — resets on activity; fires if idle too long
  StopWatch       — lap/split timing for perf measurement
"""

import time
import threading
from typing import Callable, Optional
from utils.logger import get_logger

log = get_logger(__name__)


class CountdownTimer:
    """
    Non-blocking countdown. After `duration` seconds, `on_expire` is
    called (in a background thread) and `expired` becomes True.

    Usage:
        t = CountdownTimer(duration=300.0, on_expire=go_doze)
        t.start()
        ...
        t.cancel()          # cancel before expiry
        t.restart()         # reset the clock
        if t.expired: ...
        print(t.remaining)  # seconds left
    """

    def __init__(self, duration: float, on_expire: Optional[Callable] = None,
                 name: str = "countdown"):
        self.duration   = duration
        self.on_expire  = on_expire
        self.name       = name
        self.expired    = False

        self._start_time: Optional[float] = None
        self._timer: Optional[threading.Timer] = None
        self._lock  = threading.Lock()

    # ── Public API ───────────────────────────────────────────────────

    def start(self) -> None:
        """Start the countdown from now."""
        with self._lock:
            self._cancel_inner()
            self._start_time = time.monotonic()
            self.expired     = False
            self._timer = threading.Timer(self.duration, self._fire)
            self._timer.daemon = True
            self._timer.name   = f"Timer-{self.name}"
            self._timer.start()
            log.debug(f"[{self.name}] started — {self.duration:.1f}s")

    def restart(self) -> None:
        """Restart the countdown (same as start)."""
        self.start()

    def cancel(self) -> None:
        """Cancel — no callback will fire."""
        with self._lock:
            self._cancel_inner()
        log.debug(f"[{self.name}] cancelled")

    def reset(self) -> None:
        """Alias for restart — keeps API consistent with WatchdogTimer."""
        self.restart()

    @property
    def remaining(self) -> float:
        """Seconds remaining (0.0 if expired or not started)."""
        if self._start_time is None or self.expired:
            return 0.0
        r = self.duration - (time.monotonic() - self._start_time)
        return max(0.0, r)

    @property
    def running(self) -> bool:
        return self._timer is not None and self._timer.is_alive()

    # ── Internal ─────────────────────────────────────────────────────

    def _cancel_inner(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _fire(self):
        with self._lock:
            self.expired = True
            self._timer  = None
        log.info(f"[{self.name}] expired after {self.duration:.1f}s")
        if self.on_expire:
            try:
                self.on_expire()
            except Exception as e:
                log.error(f"[{self.name}] on_expire callback error: {e}")


class WatchdogTimer:
    """
    Fires `on_timeout` if not petted (reset) within `timeout` seconds.
    Used to detect inactivity — e.g. no face seen → enter DOZE.

    Usage:
        wd = WatchdogTimer(timeout=300.0, on_timeout=enter_doze,
                           name="idle-watchdog")
        wd.start()
        ...
        wd.pet()   # call this every time a face is detected
        wd.stop()
    """

    def __init__(self, timeout: float, on_timeout: Callable,
                 name: str = "watchdog"):
        self.timeout    = timeout
        self.on_timeout = on_timeout
        self.name       = name

        self._last_pet: float = time.monotonic()
        self._running   = False
        self._lock      = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_evt  = threading.Event()

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running  = True
            self._last_pet = time.monotonic()
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._loop, daemon=True, name=f"WD-{self.name}"
            )
            self._thread.start()
        log.debug(f"[{self.name}] watchdog started — timeout {self.timeout:.1f}s")

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        log.debug(f"[{self.name}] watchdog stopped")

    def pet(self) -> None:
        """Reset the inactivity clock — call on every detected activity."""
        with self._lock:
            self._last_pet = time.monotonic()

    @property
    def idle_seconds(self) -> float:
        with self._lock:
            return time.monotonic() - self._last_pet

    def _loop(self):
        check_interval = min(1.0, self.timeout / 10)
        while not self._stop_evt.wait(check_interval):
            with self._lock:
                idle = time.monotonic() - self._last_pet
                running = self._running
            if not running:
                break
            if idle >= self.timeout:
                log.info(
                    f"[{self.name}] timeout — idle for {idle:.1f}s "
                    f"(limit {self.timeout:.1f}s)"
                )
                try:
                    self.on_timeout()
                except Exception as e:
                    log.error(f"[{self.name}] on_timeout error: {e}")
                # After firing, pet ourselves so we don't fire continuously.
                # The state machine must call stop() or pet() to manage re-arm.
                with self._lock:
                    self._last_pet = time.monotonic()


class StopWatch:
    """
    Simple lap/split stopwatch for performance measurement.

    Usage:
        sw = StopWatch()
        sw.start()
        ... do work ...
        print(sw.lap("vision"))   # prints + returns elapsed
        ... more work ...
        sw.report()               # prints all laps
    """

    def __init__(self):
        self._start: Optional[float] = None
        self._laps: list = []

    def start(self) -> "StopWatch":
        self._start = time.perf_counter()
        self._laps  = []
        return self

    def lap(self, label: str = "") -> float:
        if self._start is None:
            return 0.0
        elapsed = time.perf_counter() - self._start
        self._laps.append((label, elapsed))
        log.debug(f"[StopWatch] {label}: {elapsed*1000:.1f}ms")
        return elapsed

    def report(self) -> None:
        log.info("[StopWatch] Lap report:")
        prev = 0.0
        for label, t in self._laps:
            log.info(f"  {label:<24} total={t*1000:7.1f}ms  split={( t-prev)*1000:7.1f}ms")
            prev = t