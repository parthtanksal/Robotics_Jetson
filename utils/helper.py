"""
utils/helper.py
===============
Small shared utilities used across the robot codebase.
No heavy dependencies — importable anywhere without side effects.
"""

import os
import json
import time
import threading
from typing import Any, Callable, Optional


# ── JSON helpers ─────────────────────────────────────────────────────

def load_json(path: str, default: Any = None) -> Any:
    """Load JSON from file. Returns `default` if missing or corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path: str, data: Any, indent: int = 2) -> bool:
    """Atomically save data as JSON. Returns True on success."""
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


# ── Timing helpers ───────────────────────────────────────────────────

def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value between lo and hi."""
    return max(lo, min(hi, value))


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b at fraction t."""
    return a + (b - a) * clamp(t, 0.0, 1.0)


def elapsed_since(start: float) -> float:
    """Seconds elapsed since a time.monotonic() snapshot."""
    return time.monotonic() - start


def seconds_to_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS string."""
    s = int(seconds)
    h, remainder = divmod(s, 3600)
    m, sec = divmod(remainder, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


# ── Threading helpers ────────────────────────────────────────────────

class RepeatingTimer:
    """
    Call `func` every `interval` seconds in a background thread.

    Usage:
        t = RepeatingTimer(interval=1.0, func=my_callback)
        t.start()
        ...
        t.stop()
    """

    def __init__(self, interval: float, func: Callable, *args, **kwargs):
        self.interval = interval
        self.func     = func
        self.args     = args
        self.kwargs   = kwargs
        self._stop    = threading.Event()
        self._thread  = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.interval):
            try:
                self.func(*self.args, **self.kwargs)
            except Exception as e:
                print(f"[RepeatingTimer] Error in {self.func.__name__}: {e}")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


class Debouncer:
    """
    Ensure a function is not called more than once per `delay` seconds.
    Thread-safe.

    Usage:
        db = Debouncer(delay=2.0)
        if db.ready():
            do_thing()
    """

    def __init__(self, delay: float):
        self.delay     = delay
        self._last     = 0.0
        self._lock     = threading.Lock()

    def ready(self) -> bool:
        """Returns True and resets the timer if enough time has passed."""
        now = time.monotonic()
        with self._lock:
            if now - self._last >= self.delay:
                self._last = now
                return True
        return False

    def reset(self):
        with self._lock:
            self._last = 0.0


# ── System helpers ───────────────────────────────────────────────────

def is_jetson() -> bool:
    """True if running on a Jetson board."""
    try:
        with open("/proc/device-tree/model", "r") as f:
            return "jetson" in f.read().lower()
    except Exception:
        return False


def has_display() -> bool:
    """True if a graphical display is available."""
    import sys
    if sys.platform == "linux":
        return bool(
            os.environ.get("DISPLAY") or
            os.environ.get("WAYLAND_DISPLAY")
        )
    return True


def safe_import(module: str) -> Optional[Any]:
    """
    Try to import a module, return None if unavailable.
    Useful for optional hardware dependencies.

    Example:
        cv2 = safe_import("cv2")
        if cv2 is None:
            log.warning("OpenCV not installed")
    """
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError:
        return None