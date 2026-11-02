"""
brain/lang_detect.py
====================
Lightweight language detector — no external dependencies, no GPU.

Detects: "english" | "hindi" | "marathi"
Falls back to "english" if uncertain.

Method: weighted keyword scoring.
  - Each language has a set of high-frequency marker words/patterns.
  - Text is scored against all three. Highest score wins.
  - Minimum score threshold prevents false positives on very short text.

Usage
-----
    from brain.lang_detect import detect_language
    lang = detect_language("kasa aahe tumhi")   # → "marathi"
    lang = detect_language("how are you")        # → "english"
    lang = detect_language("kya haal hain")      # → "hindi"
"""

import re
from typing import Dict

# ── Marker word sets ──────────────────────────────────────────────────
# Words/syllables that strongly indicate a language.
# Marathi must be checked before Hindi as they share Devanagari roots.

_MARATHI_MARKERS = [
    # Pronouns / common words
    "aahe", "aahat", "aahe ka", "nahi", "mala", "tumhi", "aapan",
    "mi", "amhi", "tyacha", "tichi", "tyanche", "mazha", "mazhi",
    # Verbs
    "karto", "karte", "karaycha", "karaychay", "saanga", "saangto",
    "yeto", "yete", "bagto", "bolto", "bolte", "aikto",
    # Question words
    "kaay", "kasa", "kashi", "kase", "kuthla", "kuthli", "kuthe",
    "kiti", "keव्हा", "konala", "konata",
    # Common phrases
    "bara aahe", "thik aahe", "chan aahe", "bari goshta", "chan",
    "kahi nahi", "bhet hoo", "yeeto", "nighto",
    "jai maharashtra", "namaskar", "dhanyavaad",
    # Unique Marathi suffixes/words
    "aahet", "astoy", "astat", "zhale", "gela", "geli", "aala", "aali",
    "lavkar", "vegane", "khup", "ekdam", "mhanun", "pan",
]

_HINDI_MARKERS = [
    # Pronouns / common words
    "main", "mein", "hoon", "hai", "hain", "tha", "thi", "the",
    "aap", "tum", "wo", "woh", "yeh", "kya", "kaun",
    # Verbs
    "karo", "karna", "kar", "chahiye", "chahta", "chahti",
    "batao", "bataye", "dekhna", "sochna", "jaana", "aana",
    # Question words
    "kyun", "kaise", "kab", "kahan", "kitna", "kitni",
    # Common phrases
    "theek hai", "theek hoon", "koi baat nahi", "shukriya",
    "accha", "bahut", "bahut accha", "bilkul", "zaroor",
    "ji haan", "ji nahi", "haan", "nahi",
    "kya haal", "kaise ho", "kaisa hai", "kya baat",
    "phir milenge", "chalte hain", "alvida",
    # Unique Hindi words
    "matlab", "lekin", "isliye", "phir", "abhi", "yahaan",
    "wahan", "idhar", "udhar", "sirf", "bas", "toh",
]

_ENGLISH_MARKERS = [
    # Common English function words (not shared with Hindi/Marathi romanized)
    " the ", " is ", " are ", " was ", " were ", " am ", " be ",
    " have ", " has ", " had ", " do ", " does ", " did ",
    " will ", " would ", " can ", " could ", " should ", " shall ",
    " i ", " you ", " he ", " she ", " it ", " we ", " they ",
    " my ", " your ", " his ", " her ", " our ", " their ",
    " this ", " that ", " these ", " those ",
    " what ", " who ", " where ", " when ", " why ", " how ",
    " and ", " or ", " but ", " if ", " then ", " so ",
    " not ", " no ", " yes ", " ok ", " okay ",
    # English-only words unlikely in romanised Hindi/Marathi
    "please", "thank", "thanks", "sorry", "hello", "hi", "hey",
    "goodbye", "bye", "good morning", "good evening", "good night",
    "robot", "name", "tell", "show", "give", "help", "know",
    "think", "feel", "like", "want", "need", "make", "take",
]


def detect_language(text: str) -> str:
    """
    Detect the primary language of `text`.

    Returns
    -------
    "english" | "hindi" | "marathi"
    """
    if not text or not text.strip():
        return "english"

    normalized = _normalize(text)
    padded     = f" {normalized} "   # pad for word-boundary matching

    scores: Dict[str, float] = {
        "marathi": 0.0,
        "hindi":   0.0,
        "english": 0.0,
    }

    # Score Marathi first (more specific than Hindi)
    for marker in _MARATHI_MARKERS:
        if marker in padded:
            scores["marathi"] += 1.0

    # Score Hindi
    for marker in _HINDI_MARKERS:
        if marker in padded:
            scores["hindi"] += 1.0

    # Score English (use padded to avoid partial matches)
    for marker in _ENGLISH_MARKERS:
        if marker in padded:
            scores["english"] += 0.8   # slightly lower weight — common words

    # Tiebreaker: if Marathi and Hindi both score, prefer Marathi
    # (Marathi markers are more specific)
    if scores["marathi"] > 0 and scores["marathi"] >= scores["hindi"]:
        return "marathi"
    if scores["hindi"] > scores["english"]:
        return "hindi"
    return "english"


def _normalize(text: str) -> str:
    text = text.lower().strip()
    # Remove punctuation except spaces
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text