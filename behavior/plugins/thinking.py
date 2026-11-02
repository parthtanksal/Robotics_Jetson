"""
behavior/plugins/thinking.py
============================
Thinking behavior plugin.

Triggered when intent_router returns intent="thinking" —
i.e. the robot is processing something that takes a moment,
or wants to signal it is considering the question.

Key difference from explain / greeting:
  - Thinking gesture plays FIRST and is held during a deliberate
    pause (result.pause_before, typically 1.5–2.5s) to visually
    signal "I am processing".
  - TTS speaks AFTER the pause — the sequence is:
      1. Arms move to thinking pose
      2. Pause (robot "considers")
      3. Robot speaks the answer
      4. Arms transition to explain gesture while speaking
      5. Arms settle to ideal idle after speech

This makes the robot feel like it genuinely thought before answering,
rather than responding instantly.

Called by behavior_manager, never directly.
"""

from __future__ import annotations
import threading
from typing import TYPE_CHECKING, Optional

from utils.logger import get_logger

if TYPE_CHECKING:
    from brain.intent_router import RouteResult

logger = get_logger(__name__)

# Default pause if RouteResult doesn't specify one
_DEFAULT_THINK_PAUSE = 1.8   # seconds


def execute(result: "RouteResult", motion=None, tts=None,
            name: Optional[str] = None) -> None:
    """
    Execute the thinking behavior.

    Parameters
    ----------
    result : RouteResult from intent_router
    motion : MotionExecutor or None
    tts    : TTS object or None
    name   : recognized person's name (unused, kept for uniform signature)
    """
    gesture  = result.gesture or "thinking"
    response = result.response
    pause    = result.pause_before if result.pause_before > 0 \
               else _DEFAULT_THINK_PAUSE

    logger.info("[thinking] gesture=%s  pause=%.1fs  speech='%s'",
                gesture, pause,
                response[:60] + "..." if len(response) > 60 else response)

    # ── Step 1: Start thinking gesture immediately (non-blocking) ─────
    if motion:
        try:
            motion.stop()
            motion.play(gesture, blocking=False)
        except Exception as e:
            logger.warning("[thinking] motion error: %s", e)

    # ── Step 2: Wait → speak → transition in background thread ────────
    def _think_then_speak():
        # Hold the thinking pose visibly before speaking
        pause_event = threading.Event()
        pause_event.wait(timeout=pause)

        logger.debug("[thinking] pause complete — speaking now")

        # Transition to explain gesture while speaking
        # (arms open up as if sharing the answer)
        if motion:
            try:
                motion.play("explain", blocking=False)
            except Exception as e:
                logger.warning("[thinking] explain transition error: %s", e)

        # Speak the response
        if tts:
            try:
                tts.speak(response)
            except Exception as e:
                logger.warning("[thinking] tts error: %s", e)
        else:
            logger.info("[thinking][TTS stub] '%s'", response)

        # After speaking → settle to idle float
        if motion:
            try:
                motion.play("ideal", blocking=False)
            except Exception as e:
                logger.warning("[thinking] idle transition error: %s", e)

    threading.Thread(
        target=_think_then_speak,
        daemon=True,
        name="thinking-tts"
    ).start()