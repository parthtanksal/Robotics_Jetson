"""
emotion/emotion_manager.py
==========================
Detects the correct emotion from an intent label or raw text,
then returns the full expression package for that emotion.

Flow
----
  intent_router  →  EmotionManager.from_intent(intent)
                    EmotionManager.from_text(text)
                 →  ExpressionPackage
                 →  BehaviorManager (gesture + TTS style + LED)

The emotion manager never executes gestures or speaks —
it only DECIDES and RETURNS. Execution is always in behavior/.

Usage
-----
    from emotion.emotion_manager import EmotionManager

    em = EmotionManager()

    # From intent label (preferred — faster)
    pkg = em.from_intent("greeting")
    # → {"gesture": "greet", "servo_speed": 0.9, "led": "green", ...}

    # From raw text (fallback)
    pkg = em.from_text("Can you explain black holes?")

    print(em.current_emotion)   # "thinking"
    print(pkg["gesture"])       # "thinking"
    print(pkg["pause_before"])  # 0.5
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from emotion.emotion_rules import (
    DEFAULT_EMOTION,
    INTENT_EMOTION,
    KEYWORD_RULES,
)
from emotion.expression_map import ExpressionPackage, get_expression
from utils.logger import get_logger

logger = get_logger(__name__)


class EmotionManager:
    """
    Stateful emotion detector.
    Remembers the last emotion so callers can check current_emotion.
    """

    def __init__(self):
        self._emotion: str = DEFAULT_EMOTION
        logger.info("EmotionManager initialized")

    # ── Public API ────────────────────────────────────────────────────

    @property
    def current_emotion(self) -> str:
        return self._emotion

    def from_intent(self, intent: str,
                    text: Optional[str] = None) -> ExpressionPackage:
        """
        Resolve emotion from a classified intent label.
        Falls back to text-based matching if intent is not in the map.

        Parameters
        ----------
        intent : str
            Intent label from intent_router
            e.g. "greeting", "explain", "joke", "unknown"
        text : str, optional
            Original user text — used as fallback if intent has no mapping.

        Returns
        -------
        ExpressionPackage dict with gesture, servo_speed, led, tts_style,
        pause_before, pause_after.
        """
        if intent in INTENT_EMOTION:
            emotion = INTENT_EMOTION[intent]
        elif text:
            emotion = self._keyword_match(text)
        else:
            emotion = DEFAULT_EMOTION

        return self._resolve(emotion)

    def from_text(self, text: str) -> ExpressionPackage:
        """
        Resolve emotion purely from raw text via keyword matching.
        Use when intent is not available.
        """
        emotion = self._keyword_match(text)
        return self._resolve(emotion)

    def set_emotion(self, emotion: str) -> ExpressionPackage:
        """
        Manually override the current emotion.
        Useful for system-triggered states (low battery → sad).
        """
        return self._resolve(emotion)

    def reset(self):
        """Return to neutral emotion."""
        self._emotion = DEFAULT_EMOTION

    # ── Internal ──────────────────────────────────────────────────────

    def _keyword_match(self, text: str) -> str:
        """
        Check text against KEYWORD_RULES in order.
        First match wins. Returns DEFAULT_EMOTION if nothing matches.
        """
        normalized = text.lower().strip()
        for keyword, emotion in KEYWORD_RULES:
            if keyword in normalized:
                return emotion
        return DEFAULT_EMOTION

    def _resolve(self, emotion: str) -> ExpressionPackage:
        """Store emotion, fetch expression package, log."""
        self._emotion = emotion
        pkg = get_expression(emotion)
        logger.debug(
            f"Emotion: {emotion:10}  "
            f"gesture={pkg['gesture']}  "
            f"led={pkg['led']}  "
            f"style={pkg['tts_style']}"
        )
        return pkg