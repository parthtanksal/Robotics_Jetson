"""
behavior/plugins/greeting.py
============================
Greeting behavior plugin.

Triggered when intent_router returns intent="greeting".
Coordinates: gesture (greet or namaskar) + TTS response.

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
    Execute the greeting behavior.

    Parameters
    ----------
    result : RouteResult from intent_router
    motion : MotionExecutor or None
    tts    : TTS object or None
    name   : recognized person's name, if any
    """
    gesture  = result.gesture or "greet"
    response = result.response
    pause    = result.pause_before

    logger.info(f"[greeting] gesture={gesture}  speech='{response}'")

    # Play gesture (non-blocking so TTS can overlap)
    if motion:
        try:
            motion.stop()
            motion.play(gesture, blocking=False)
        except Exception as e:
            logger.warning(f"[greeting] motion error: {e}")

    # Pause then speak
    def _speak():
        if pause > 0:
            threading.Event().wait(pause)
        if tts:
            try:
                tts.speak(response)
            except Exception as e:
                logger.warning(f"[greeting] tts error: {e}")
        else:
            logger.info(f"[greeting][TTS stub] '{response}'")

    threading.Thread(target=_speak, daemon=True, name="greet-tts").start()