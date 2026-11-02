"""
emotion/expression_map.py
=========================
Maps emotion labels → physical expression packages.

Each emotion maps to:
  gesture       : gesture name to play (must exist in motion/gesture/*.yaml)
                  None = no gesture change
  servo_speed   : multiplier applied to gesture speed_multiplier
                  0.5 = half speed (calm), 1.0 = normal, 1.3 = energetic
  led           : LED color name (used by leds/ module when added)
  tts_style     : hint passed to TTS for speaking style
                  "normal" | "slow" | "fast" | "soft" | "excited"
  pause_before  : seconds to pause before speaking (timing matters!)
  pause_after   : seconds to pause after speaking

Design rule: gestures must already exist in motion/gesture/.
If a gesture is listed here but the YAML is missing,
EmotionManager will fall back to None (no movement) gracefully.

Current gestures available
--------------------------
  greet, namaskar, explain, thinking, ideal (looping idle)
"""

from typing import Dict, Any, Optional


# ── Expression package type ───────────────────────────────────────────

ExpressionPackage = Dict[str, Any]


# ── Emotion → expression map ──────────────────────────────────────────

EXPRESSION_MAP: Dict[str, ExpressionPackage] = {

    "happy": {
        "gesture":      "greet",
        "servo_speed":  0.9,
        "led":          "green",
        "tts_style":    "normal",
        "pause_before": 0.2,
        "pause_after":  0.3,
    },

    "playful": {
        "gesture":      "greet",       # wave — energetic
        "servo_speed":  1.2,
        "led":          "cyan",
        "tts_style":    "fast",
        "pause_before": 0.1,
        "pause_after":  0.4,
    },

    "thinking": {
        "gesture":      "thinking",
        "servo_speed":  0.6,           # slow and deliberate
        "led":          "blue",
        "tts_style":    "slow",
        "pause_before": 0.5,           # pause feels like actual thought
        "pause_after":  0.2,
    },

    "curious": {
        "gesture":      "thinking",    # same contemplative pose
        "servo_speed":  0.8,
        "led":          "cyan",
        "tts_style":    "normal",
        "pause_before": 0.3,
        "pause_after":  0.2,
    },

    "confused": {
        "gesture":      None,          # hold current pose
        "servo_speed":  0.7,
        "led":          "yellow",
        "tts_style":    "slow",
        "pause_before": 0.4,
        "pause_after":  0.3,
    },

    "sad": {
        "gesture":      None,
        "servo_speed":  0.4,
        "led":          "blue",
        "tts_style":    "soft",
        "pause_before": 0.5,
        "pause_after":  0.5,
    },

    "excited": {
        "gesture":      "namaskar",    # both arms raise — celebration
        "servo_speed":  1.3,
        "led":          "white",
        "tts_style":    "excited",
        "pause_before": 0.1,
        "pause_after":  0.4,
    },

    "alert": {
        "gesture":      None,          # freeze — safety first
        "servo_speed":  1.0,
        "led":          "red",
        "tts_style":    "fast",
        "pause_before": 0.0,
        "pause_after":  0.1,
    },

    "proud": {
        "gesture":      "namaskar",
        "servo_speed":  0.85,
        "led":          "green",
        "tts_style":    "normal",
        "pause_before": 0.3,
        "pause_after":  0.4,
    },

    "sleepy": {
        "gesture":      "ideal",       # gentle idle float loop
        "servo_speed":  0.5,
        "led":          "dim_blue",
        "tts_style":    "soft",
        "pause_before": 0.6,
        "pause_after":  0.6,
    },

    "neutral": {
        "gesture":      None,
        "servo_speed":  1.0,
        "led":          "white",
        "tts_style":    "normal",
        "pause_before": 0.2,
        "pause_after":  0.2,
    },
}


def get_expression(emotion: str) -> ExpressionPackage:
    """
    Return the expression package for an emotion.
    Falls back to 'neutral' if emotion is not in the map.
    """
    return EXPRESSION_MAP.get(emotion, EXPRESSION_MAP["neutral"])


def all_emotions() -> list:
    return list(EXPRESSION_MAP.keys())