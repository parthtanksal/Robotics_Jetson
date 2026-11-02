"""
behavior/plugins/fallback.py
============================
Fallback behavior plugin.

Triggered when intent_router returns intent="fallback" —
meaning the robot did not understand the input, confidence
was too low, STT failed, or no intent matched.

Key differences from other plugins:
  - Extra defensive — assumes motion and tts may both be None.
  - Does NOT play a strong gesture — uses "shrug" if motion is
    available, otherwise stays on "ideal" to avoid looking broken.
  - Speaks a brief, friendly "I didn't catch that" response.
  - Logs the raw user input (if available in result) so failures
    can be reviewed in the error log for improvement.
  - After response, returns arms to "ideal" — does NOT transition
    to INTERACT, lets state_manager decide next step.

Called by behavior_manager, never directly.
"""

from __future__ import annotations
import threading
from typing import TYPE_CHECKING, Optional

from utils.logger import get_logger

if TYPE_CHECKING:
    from brain.intent_router import RouteResult

logger = get_logger(__name__)

# Fallback responses cycled through to avoid sounding repetitive
_FALLBACK_RESPONSES = [
    "Sorry, I didn't quite catch that. Could you say it again?",
    "I'm not sure I understood. Could you repeat that?",
    "Hmm, I didn't get that. Can you try again?",
    "My apologies — could you rephrase that for me?",
]

_response_index = 0   # cycles through _FALLBACK_RESPONSES


def execute(result: "RouteResult", motion=None, tts=None,
            name: Optional[str] = None) -> None:
    """
    Execute the fallback behavior.

    Parameters
    ----------
    result : RouteResult from intent_router
    motion : MotionExecutor or None
    tts    : TTS object or None
    name   : recognized person's name (unused here)
    """
    global _response_index

    # Use RouteResult response if provided, otherwise cycle defaults
    if result.response and result.response.strip():
        response = result.response
    else:
        response = _FALLBACK_RESPONSES[
            _response_index % len(_FALLBACK_RESPONSES)
        ]
        _response_index += 1

    gesture = result.gesture or "shrug"
    pause   = result.pause_before   # typically 0 for fallback

    # Log the raw input that caused the fallback so we can improve later
    raw_input = getattr(result, "raw_input", None)
    if raw_input:
        logger.warning("[fallback] unhandled input: '%s'", raw_input)
    else:
        logger.warning("[fallback] triggered — no matching intent")

    logger.info("[fallback] gesture=%s  speech='%s'", gesture, response)

    # ── Gesture — shrug signals "I don't know" naturally ─────────────
    if motion:
        try:
            motion.stop()
            motion.play(gesture, blocking=False)
        except Exception as e:
            # Fallback should never crash — log and continue
            logger.warning("[fallback] motion error (continuing): %s", e)

    # ── Speak in background thread ────────────────────────────────────
    def _speak():
        if pause > 0:
            threading.Event().wait(pause)

        if tts:
            try:
                tts.speak(response)
            except Exception as e:
                logger.warning("[fallback] tts error (continuing): %s", e)
        else:
            logger.info("[fallback][TTS stub] '%s'", response)

        # Return to idle float — do not use a strong gesture after fallback
        if motion:
            try:
                motion.play("ideal", blocking=False)
            except Exception as e:
                logger.warning("[fallback] idle transition error: %s", e)

    threading.Thread(
        target=_speak,
        daemon=True,
        name="fallback-tts"
    ).start()