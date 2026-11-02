"""
emotion/emotion_rules.py
========================
Maps intent keywords → emotion labels.

Rules are checked in order from most-specific to least-specific.
The FIRST match wins.

Adding a new emotion:
  1. Add keyword → emotion entry in KEYWORD_RULES
  2. Add the emotion to EMOTION_GESTURES in expression_map.py
  3. Add the emotion to EmotionState in emotion_manager.py

Emotions used in this system
-----------------------------
happy     — greetings, success, positive events
playful   — jokes, humor, banter
thinking  — processing, complex questions, reasoning
curious   — questions, face recognition, new input
confused  — unknown input, parsing failure
sad       — low battery, offline, error states
excited   — achievements, celebrations
alert     — danger, system warnings, urgent events
proud     — task completed successfully
sleepy    — long idle, low-power mode
neutral   — default / fallback
"""

from typing import Dict, List, Tuple

# ── Keyword → emotion ─────────────────────────────────────────────────
# Each entry: (keyword_substring, emotion)
# Checked against normalized (lowercase, stripped) input.

KEYWORD_RULES: List[Tuple[str, str]] = [

    # ── Greetings ──────────────────────────────────────────────────
    ("hello",          "happy"),
    ("hi ",            "happy"),
    ("hey",            "happy"),
    ("good morning",   "happy"),
    ("good afternoon", "happy"),
    ("good evening",   "happy"),
    ("welcome",        "happy"),
    ("namaste",        "happy"),
    ("namaskar",       "happy"),

    # ── Jokes / humor ──────────────────────────────────────────────
    ("joke",           "playful"),
    ("funny",          "playful"),
    ("laugh",          "playful"),
    ("humor",          "playful"),
    ("tell me something",  "playful"),
    ("make me smile",  "playful"),
    ("fun fact",       "playful"),

    # ── Thinking / reasoning ───────────────────────────────────────
    ("explain",        "thinking"),
    ("why",            "thinking"),
    ("how does",       "thinking"),
    ("what is",        "thinking"),
    ("tell me about",  "thinking"),
    ("describe",       "thinking"),
    ("analyze",        "thinking"),
    ("summarize",      "thinking"),
    ("think",          "thinking"),
    ("processing",     "thinking"),

    # ── Questions / curiosity ──────────────────────────────────────
    ("who are you",    "curious"),
    ("what can you",   "curious"),
    ("do you know",    "curious"),
    ("can you",        "curious"),
    ("?",              "curious"),

    # ── Celebration / achievement ──────────────────────────────────
    ("celebrate",      "excited"),
    ("great job",      "excited"),
    ("well done",      "excited"),
    ("congratulations","excited"),
    ("amazing",        "excited"),
    ("awesome",        "excited"),
    ("fantastic",      "excited"),

    # ── System status ──────────────────────────────────────────────
    ("battery",        "sad"),
    ("low power",      "sad"),
    ("offline",        "sad"),
    ("no internet",    "sad"),
    ("disconnected",   "sad"),

    # ── Errors / confusion ─────────────────────────────────────────
    ("error",          "confused"),
    ("failed",         "confused"),
    ("i don't understand", "confused"),
    ("not sure",       "confused"),
    ("unknown",        "confused"),
    ("repeat",         "confused"),
    ("what did you say","confused"),

    # ── Alerts ────────────────────────────────────────────────────
    ("warning",        "alert"),
    ("danger",         "alert"),
    ("stop",           "alert"),
    ("emergency",      "alert"),
    ("caution",        "alert"),

    # ── Idle / sleepy ─────────────────────────────────────────────
    ("sleep",          "sleepy"),
    ("rest",           "sleepy"),
    ("standby",        "sleepy"),
    ("idle",           "sleepy"),

    # ── Task completed ────────────────────────────────────────────
    ("done",           "proud"),
    ("finished",       "proud"),
    ("completed",      "proud"),
    ("task complete",  "proud"),
]


# ── Intent → emotion override ─────────────────────────────────────────
# For when intent_router already classified the intent.
# This takes priority over keyword matching.

INTENT_EMOTION: Dict[str, str] = {
    "greeting":       "happy",
    "farewell":       "happy",
    "joke":           "playful",
    "explain":        "thinking",
    "question":       "curious",
    "command":        "neutral",
    "celebration":    "excited",
    "system_status":  "sad",
    "error":          "confused",
    "unknown":        "confused",
    "offline":        "sad",
    "compliment":     "proud",
    "idle":           "sleepy",
}


# ── Default emotion when nothing matches ──────────────────────────────
DEFAULT_EMOTION = "neutral"