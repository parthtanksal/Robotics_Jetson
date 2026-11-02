"""
behavior/plugins/explain.py
===========================
Explain behavior plugin.

Triggered when intent_router returns intent="explain".
Coordinates: explain gesture (both arms sweep) + TTS explanation.

Difference from greeting:
  - No pause before speaking — explanation starts immediately
    while arms are already mid-gesture for a natural feel.
  - After TTS finishes, transitions arm to "ideal" idle float
    so arms don't snap to neutral while person is still watching.

Called by behavior_manager, never directly.
"""

from __future__ import annotations
import threading
from typing import TYPE_CHECKING, Optional

from utils.logger import get_logger

if TYPE_CHECKING:
    from brain.intent_router import RouteResult

logger = get_logger(__name__)


def execute(result: "RouteResult", motion=None, tts=None,
            name: Optional[str] = None) -> None:
    """
    Execute the explain behavior.

    Parameters
    ----------
    result : RouteResult from intent_router
    motion : MotionExecutor or None
    tts    : TTS object or None
    name   : recognized person's name (unused here, kept for uniform signature)
    """
    gesture  = result.gesture or "explain"
    response = result.response
    pause    = result.pause_before   # typically 0.0 for explain

    logger.info("[explain] gesture=%s  speech='%s'",
                gesture,
                response[:60] + "..." if len(response) > 60 else response)

    # ── Start gesture immediately, non-blocking ───────────────────────
    if motion:
        try:
            motion.stop()
            motion.play(gesture, blocking=False)
        except Exception as e:
            logger.warning("[explain] motion error: %s", e)

    # ── Speak in parallel thread ──────────────────────────────────────
    def _speak():
        if pause > 0:
            threading.Event().wait(pause)

        if tts:
            try:
                tts.speak(response)
            except Exception as e:
                logger.warning("[explain] tts error: %s", e)
        else:
            logger.info("[explain][TTS stub] '%s'", response)

        # After TTS finishes → transition arms to idle float
        # so they don't snap to neutral while person is still present
        if motion:
            try:
                motion.play("ideal", blocking=False)
            except Exception as e:
                logger.warning("[explain] idle transition error: %s", e)

    threading.Thread(
        target=_speak,
        daemon=True,
        name="explain-tts"
    ).start()