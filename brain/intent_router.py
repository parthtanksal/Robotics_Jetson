"""
brain/intent_router.py
======================
Central intent routing for the V2 Premium Robot.

Pipeline for every user utterance:
  1. Detect language           (lang_detect.detect_language)
  2. Try predefined match      (predefined.PredefinedResponder.match)
     — returns (intent, response) instantly, no GPU
  3. Dynamic personality       if predefined matched but response is None
  4. Offline LLM (Ollama)      if no predefined match
     — fires motion.play("thinking") BEFORE blocking call so robot
       visually thinks while waiting for GPU response
  5. Online search fallback    if Ollama unavailable/fails + network reachable
     — DuckDuckGo Instant Answer API (no key required)
  6. Hardcoded fallback        if everything else fails

source values: "predefined" | "personality" | "llm" | "online" | "fallback"
"""

import datetime
import random
import socket
import re
from dataclasses import dataclass
from typing import Callable, Optional

import requests

from utils.logger      import get_logger
from brain.predefined  import PredefinedResponder
from brain.personality import PersonalityManager
from brain.lang_detect import detect_language
from core.api_client   import ask_llm, get_status, _FALLBACK as _LLM_FALLBACKS

log = get_logger(__name__)

_predefined  = PredefinedResponder()
_personality = PersonalityManager()

_ONLINE_TIMEOUT = 4.0
_DDG_URL        = "https://api.duckduckgo.com/"

# Short conversational inputs that are meaningless to search or LLM-query.
# These are caught here so they never escape to tier 4/5.
_SHALLOW_WORDS = {
    # English negatives / affirmatives / fillers
    "no", "nope", "nah", "not really", "not sure", "maybe", "perhaps",
    "yes", "yea", "yep", "yeah", "sure", "of course", "definitely",
    "i dont know", "i don't know", "idk", "no idea", "not sure",
    "nothing", "nothing much", "just browsing", "just looking",
    "never mind", "nevermind", "forget it", "leave it",
    # Hindi
    "nahi", "nahi ji", "haan ji", "bilkul nahi", "pata nahi",
    "shayad", "lagta nahi",
    # Marathi
    "nahi", "nako", "hoy", "hoy na", "mahit nahi", "kahi nahi",
}


# ── Result ────────────────────────────────────────────────────────────

@dataclass
class RouteResult:
    intent:       str
    response:     str
    source:       str
    lang:         str
    emotion:      str = "neutral"
    gesture_hint: str = ""

    def __repr__(self):
        return (f"RouteResult(intent={self.intent!r}, source={self.source!r}, "
                f"lang={self.lang!r}, emotion={self.emotion!r}, "
                f"gesture={self.gesture_hint!r})")


# ── Intent meta ───────────────────────────────────────────────────────

_INTENT_META = {
    "greeting":         ("happy",     "greet"),
    "farewell":         ("warm",      "greet"),
    "identity":         ("confident", "explain"),
    "capability":       ("confident", "explain"),
    "emotion_query":    ("curious",   "thinking"),
    "status_self":      ("happy",     ""),
    "compliment":       ("happy",     "namaskar"),
    "apology":          ("calm",      ""),
    "joke":             ("playful",   "explain"),
    "fun_fact":         ("curious",   "explain"),
    "gesture_wave":     ("happy",     "greet"),
    "gesture_namaskar": ("warm",      "namaskar"),
    "gesture_explain":  ("confident", "explain"),
    "gesture_think":    ("curious",   "thinking"),
    "time_query":       ("neutral",   ""),
    "date_query":       ("neutral",   ""),
    "weather_query":    ("neutral",   "explain"),
    "sleep":            ("calm",      ""),
    "wake":             ("happy",     ""),
    "college_query":    ("confident", "explain"),
    "placement_query":  ("confident", "explain"),
    "shallow_ack":      ("curious",   "thinking"),
    "unknown":          ("curious",   "thinking"),
    "fallback":         ("calm",      "thinking"),
}


# ── Router ────────────────────────────────────────────────────────────

class IntentRouter:
    """
    Routes user text through a tiered response pipeline.

    Parameters
    ----------
    personality_mode : str
    thinking_fn      : optional callable() — called with no args right before
                       any blocking LLM/online call so the robot can play its
                       "thinking" gesture while waiting. Injected by
                       BehaviourManager via set_thinking_fn().
    """

    def __init__(self, personality_mode: str = "friendly"):
        self._pre         = _predefined
        self._pers        = PersonalityManager(mode=personality_mode)
        self._thinking_fn: Optional[Callable[[], None]] = None

    def set_thinking_fn(self, fn: Callable[[], None]) -> None:
        """
        Inject a callback that fires before any blocking LLM/online call.
        BehaviourManager calls this after init:
            router.set_thinking_fn(lambda: motion.play("thinking", blocking=False))
        """
        self._thinking_fn = fn

    def _start_thinking(self) -> None:
        if self._thinking_fn:
            try:
                self._thinking_fn()
            except Exception as e:
                log.debug("thinking_fn error (non-fatal): %s", e)

    # ── Main entry point ──────────────────────────────────────────────

    def route(self, text: str,
              person_name: Optional[str] = None) -> RouteResult:
        if not text or not text.strip():
            return self._fallback("empty", "english")

        # ── 1. Language detection ─────────────────────────────────────
        lang = detect_language(text)
        log.info(f"Routing: {text!r}  [lang={lang}]")

        # ── 2. Shallow word guard (before predefined) ─────────────────
        # Single-word / filler inputs that have no meaningful LLM answer.
        # Route them straight to shallow_ack personality response instead
        # of leaking to tier 4/5 where DDG returns unrelated Wikipedia text.
        normalized = _normalize(text)
        if normalized in _SHALLOW_WORDS:
            response = self._pers.get_shallow_ack_followup()
            log.info(
                f"  intent='shallow_ack' source='personality' "
                f"lang={lang!r} [shallow-guard]"
            )
            return RouteResult(
                intent       = "shallow_ack",
                response     = response,
                source       = "personality",
                lang         = lang,
                emotion      = "curious",
                gesture_hint = "thinking",
            )

        # ── 3. Predefined match ───────────────────────────────────────
        match = self._pre.match(text, lang=lang)

        if match:
            intent, response = match

            # ── 3b. Dynamic personality (response is None) ────────────
            if response is None:
                response = self._dynamic(intent, lang, person_name)
                source   = "personality"
            else:
                source = "predefined"

            emotion, gesture = _INTENT_META.get(intent, ("neutral", ""))
            log.info(
                f"  intent={intent!r} source={source!r} "
                f"lang={lang!r} emotion={emotion!r} gesture={gesture!r}"
            )
            return RouteResult(
                intent       = intent,
                response     = response,
                source       = source,
                lang         = lang,
                emotion      = emotion,
                gesture_hint = gesture,
            )

        # ── 4 → 6. No match: LLM → online → fallback ─────────────────
        return self._tiered_fallback(text, lang)

    # ── Tiered fallback ───────────────────────────────────────────────

    def _tiered_fallback(self, text: str, lang: str) -> RouteResult:
        """
        Tier 4: Ollama LLM  (plays thinking gesture before blocking call)
        Tier 5: DuckDuckGo online search  (plays thinking gesture)
        Tier 6: Hardcoded fallback
        """

        # ── Tier 4: Ollama ────────────────────────────────────────────
        if get_status()["available"]:
            log.info(f"  LLM available — querying Ollama (lang={lang!r})")
            self._start_thinking()          # ← gesture fires NOW, before GPU wait
            response = ask_llm(text, lang=lang)

            if response and not self._is_llm_fallback(response):
                log.info(
                    f"  intent=unknown source=llm lang={lang!r} "
                    f"response={response[:60]!r}…"
                )
                return RouteResult(
                    intent       = "unknown",
                    response     = response,
                    source       = "llm",
                    lang         = lang,
                    emotion      = "curious",
                    gesture_hint = "thinking",
                )
            log.info("  Ollama returned fallback/empty — trying online")

        else:
            log.info(f"  LLM unavailable — trying online (lang={lang!r})")

        # ── Tier 5: Online ────────────────────────────────────────────
        if _network_available():
            log.info(f"  Network available — querying DDG (lang={lang!r})")
            self._start_thinking()          # ← gesture fires before HTTP wait
            online_answer = self._online_search(text, lang)
            if online_answer:
                log.info(
                    f"  intent=unknown source=online lang={lang!r} "
                    f"response={online_answer[:60]!r}…"
                )
                return RouteResult(
                    intent       = "unknown",
                    response     = online_answer,
                    source       = "online",
                    lang         = lang,
                    emotion      = "curious",
                    gesture_hint = "explain",
                )
            log.info("  Online search returned no usable answer — using fallback")
        else:
            log.info("  No network — skipping online search")

        # ── Tier 6: Hardcoded fallback ────────────────────────────────
        return self._fallback(text, lang)

    # ── Online search ─────────────────────────────────────────────────

    def _online_search(self, query: str, lang: str) -> Optional[str]:
        """
        DuckDuckGo Instant Answer API — no key, no rate-limit for light use.
        Returns a clean speakable string or None if nothing useful found.
        Only called after _network_available() confirms connectivity.
        """
        # Skip searches that are conversational — DDG will return garbage
        if len(query.split()) <= 2:
            log.debug("DDG skipped — query too short: %r", query)
            return None

        try:
            params = {
                "q":             query,
                "format":        "json",
                "no_html":       1,
                "skip_disambig": 1,
            }
            resp = requests.get(
                _DDG_URL, params=params, timeout=_ONLINE_TIMEOUT
            )
            resp.raise_for_status()
            data = resp.json()

            for key in ("Answer", "AbstractText", "Definition"):
                text = data.get(key, "").strip()
                if text and len(text) > 20:
                    clean = _clean_text(text)
                    # Cap length so TTS doesn't speak a whole Wikipedia article
                    if len(clean) > 300:
                        clean = clean[:clean.rfind(" ", 0, 300)] + "…"
                    return _prefix_for_lang(clean, lang)

            log.debug("DDG returned no usable instant answer for: %r", query)
            return None

        except requests.exceptions.Timeout:
            log.warning("Online search timed out for: %r", query)
            return None
        except requests.exceptions.ConnectionError:
            log.warning("Online search connection error for: %r", query)
            return None
        except Exception as exc:
            log.warning("Online search error: %s", exc)
            return None

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _is_llm_fallback(response: str) -> bool:
        """Detect if ask_llm() silently returned its own fallback string."""
        return response in _LLM_FALLBACKS.values()

    def _dynamic(self, intent: str, lang: str,
                 person_name: Optional[str]) -> str:
        p = self._pers

        if intent == "greeting":
            return p.get_greeting(name=person_name)
        if intent == "farewell":
            return p.get_farewell()
        if intent == "joke":
            return p.get_joke()
        if intent == "compliment":
            return p.compliment_response()
        if intent == "shallow_ack":
            return p.get_shallow_ack_followup()

        if intent == "time_query":
            now = datetime.datetime.now().strftime("%I:%M %p")
            return {
                "hindi":   f"Abhi {now} baje hain.",
                "marathi": f"Ata {now} vajle aahet.",
            }.get(lang, f"The current time is {now}.")

        if intent == "date_query":
            today = datetime.datetime.now().strftime("%A, %d %B %Y")
            return {
                "hindi":   f"Aaj {today} hai.",
                "marathi": f"Aaj {today} aahe.",
            }.get(lang, f"Today is {today}.")

        if intent == "weather_query":
            return {
                "hindi":   "Mujhe internet nahi hai abhi — weather check nahi kar sakta.",
                "marathi": "Mala internet nahi aahe aata — weather check karta yeil na.",
            }.get(lang, p.get_offline_response())

        return p.get_thinking_response()

    def _fallback(self, text: str, lang: str) -> RouteResult:
        responses = {
            "english": [
                "I am not sure I understood that. Could you say it differently?",
                "Hmm, that one is outside my current knowledge. Try asking me something else!",
                "I did not quite catch that. Could you rephrase?",
            ],
            "hindi": [
                "Samjha nahi bilkul. Thoda alag se poochho?",
                "Yeh meri knowledge se bahar hai. Kuch aur poochho!",
                "Dobara poochho please, theek se samajh nahi aaya.",
            ],
            "marathi": [
                "Nit samajla nahi mala. Vegalya padhdhatiney vicharal ka?",
                "Ha mala mahit nahi. Vegala prashna vichar!",
                "Punha saanga please — samajla nahi.",
            ],
        }
        response = random.choice(responses.get(lang, responses["english"]))
        log.info(f"  intent=fallback lang={lang!r}")
        return RouteResult(
            intent       = "unknown",
            response     = response,
            source       = "fallback",
            lang         = lang,
            emotion      = "curious",
            gesture_hint = "thinking",
        )

    def set_personality(self, mode: str) -> None:
        self._pers.set_mode(mode)


# ── Module helpers ────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _network_available(host: str = "8.8.8.8", port: int = 53,
                        timeout: float = 1.5) -> bool:
    """Raw TCP socket to Google DNS — fast, no HTTP overhead."""
    try:
        socket.setdefaulttimeout(timeout)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
        return True
    except OSError:
        return False


def _clean_text(text: str) -> str:
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _prefix_for_lang(text: str, lang: str) -> str:
    prefixes = {
        "hindi":   "Mujhe online mila — ",
        "marathi": "Online sapat — ",
        "english": "Here's what I found: ",
    }
    return prefixes.get(lang, prefixes["english"]) + text


# ── Module-level convenience ──────────────────────────────────────────

_default_router = IntentRouter()

def route(text: str, person_name: Optional[str] = None) -> RouteResult:
    """Module-level shortcut: from brain.intent_router import route"""
    return _default_router.route(text, person_name=person_name)


# """
# brain/intent_router.py
# ======================
# Central intent routing for the V2 Premium Robot.

# Pipeline for every user utterance:
#   1. Detect language           (lang_detect.detect_language)
#   2. Try predefined match      (predefined.PredefinedResponder.match)
#      — returns (intent, response) instantly, no GPU
#   3. Dynamic personality       if predefined matched but response is None
#   4. Offline LLM (Ollama)      if no predefined match
#   5. Online search fallback    if Ollama unavailable/fails + network reachable
#      — DuckDuckGo Instant Answer API (no key required)
#   6. Hardcoded fallback        if everything else fails

# Returns:
#   RouteResult(intent, response, source, lang, emotion, gesture_hint)

# source values:
#   "predefined" | "personality" | "llm" | "online" | "fallback"
# """

# import datetime
# import random
# import socket
# import re
# from dataclasses import dataclass
# from typing import Optional

# import requests

# from utils.logger     import get_logger
# from brain.predefined import PredefinedResponder
# from brain.personality import PersonalityManager
# from brain.lang_detect import detect_language
# from core.api_client  import ask_llm, get_status, _FALLBACK as _LLM_FALLBACKS

# log = get_logger(__name__)

# _predefined  = PredefinedResponder()
# _personality = PersonalityManager()

# # How long to wait for the online search (seconds)
# _ONLINE_TIMEOUT = 4.0

# # DuckDuckGo Instant Answer API — no key, no rate-limit for light use
# _DDG_URL = "https://api.duckduckgo.com/"


# # ── Result ────────────────────────────────────────────────────────────

# @dataclass
# class RouteResult:
#     intent:       str
#     response:     str
#     source:       str
#     lang:         str
#     emotion:      str = "neutral"
#     gesture_hint: str = ""

#     def __repr__(self):
#         return (f"RouteResult(intent={self.intent!r}, source={self.source!r}, "
#                 f"lang={self.lang!r}, emotion={self.emotion!r}, "
#                 f"gesture={self.gesture_hint!r})")


# # ── Intent → emotion / gesture mapping ────────────────────────────────

# _INTENT_META = {
#     "greeting":         ("happy",     "greet"),
#     "farewell":         ("warm",      "greet"),
#     "identity":         ("confident", "explain"),
#     "capability":       ("confident", "explain"),
#     "emotion_query":    ("curious",   "thinking"),
#     "status_self":      ("happy",     ""),
#     "compliment":       ("happy",     "namaskar"),
#     "apology":          ("calm",      ""),
#     "joke":             ("playful",   "explain"),
#     "fun_fact":         ("curious",   "explain"),
#     "gesture_wave":     ("happy",     "greet"),
#     "gesture_namaskar": ("warm",      "namaskar"),
#     "gesture_explain":  ("confident", "explain"),
#     "gesture_think":    ("curious",   "thinking"),
#     "time_query":       ("neutral",   ""),
#     "date_query":       ("neutral",   ""),
#     "weather_query":    ("neutral",   "explain"),
#     "sleep":            ("calm",      ""),
#     "wake":             ("happy",     ""),
#     "college_query":    ("confident", "explain"),
#     "placement_query":  ("confident", "explain"),
#     "shallow_ack":      ("curious",   "thinking"),
#     "unknown":          ("curious",   "thinking"),
#     "fallback":         ("calm",      "thinking"),
# }


# # ── Router ────────────────────────────────────────────────────────────

# class IntentRouter:
#     """
#     Routes user text through a tiered response pipeline:
#       predefined → personality → ollama LLM → online search → hardcoded fallback
#     """

#     def __init__(self, personality_mode: str = "friendly"):
#         self._pre  = _predefined
#         self._pers = PersonalityManager(mode=personality_mode)

#     def route(self, text: str,
#               person_name: Optional[str] = None) -> RouteResult:
#         if not text or not text.strip():
#             return self._fallback("empty", "english")

#         # ── 1. Detect language ────────────────────────────────────────
#         lang = detect_language(text)
#         log.info(f"Routing: {text!r}  [lang={lang}]")

#         # ── 2. Predefined match ───────────────────────────────────────
#         match = self._pre.match(text, lang=lang)

#         if match:
#             intent, response = match

#             # ── 3. Dynamic personality responses ─────────────────────
#             if response is None:
#                 response = self._dynamic(intent, lang, person_name)
#                 source   = "personality"
#             else:
#                 source = "predefined"

#             emotion, gesture = _INTENT_META.get(intent, ("neutral", ""))
#             log.info(
#                 f"  intent={intent!r} source={source!r} "
#                 f"lang={lang!r} emotion={emotion!r} gesture={gesture!r}"
#             )
#             return RouteResult(
#                 intent       = intent,
#                 response     = response,
#                 source       = source,
#                 lang         = lang,
#                 emotion      = emotion,
#                 gesture_hint = gesture,
#             )

#         # ── 4 → 6. No predefined match: LLM → online → fallback ──────
#         return self._tiered_fallback(text, lang)

#     # ── Tier 4 + 5 + 6 ───────────────────────────────────────────────

#     def _tiered_fallback(self, text: str, lang: str) -> RouteResult:
#         """
#         Try each tier in order, return the first that gives a real answer.

#         Tier 4 — Offline Ollama LLM
#         Tier 5 — Online DuckDuckGo instant answer (network check first)
#         Tier 6 — Hardcoded multilingual fallback
#         """

#         # ── Tier 4: Ollama ────────────────────────────────────────────
#         if get_status()["available"]:
#             response = ask_llm(text, lang=lang)

#             # ask_llm() never raises but returns a _FALLBACK string on failure.
#             # Detect that so we don't return a "I'm having trouble…" as if it
#             # were a real answer.
#             if response and not self._is_llm_fallback(response):
#                 log.info(
#                     f"  intent=unknown source=llm lang={lang!r} "
#                     f"response={response[:60]!r}…"
#                 )
#                 return RouteResult(
#                     intent       = "unknown",
#                     response     = response,
#                     source       = "llm",
#                     lang         = lang,
#                     emotion      = "curious",
#                     gesture_hint = "thinking",
#                 )
#             log.info("  Ollama returned a fallback/empty — trying online")
#         else:
#             log.info(f"  LLM unavailable — trying online (lang={lang!r})")

#         # ── Tier 5: Online search ─────────────────────────────────────
#         if _network_available():
#             online_answer = self._online_search(text, lang)
#             if online_answer:
#                 log.info(
#                     f"  intent=unknown source=online lang={lang!r} "
#                     f"response={online_answer[:60]!r}…"
#                 )
#                 return RouteResult(
#                     intent       = "unknown",
#                     response     = online_answer,
#                     source       = "online",
#                     lang         = lang,
#                     emotion      = "curious",
#                     gesture_hint = "explain",
#                 )
#             log.info("  Online search returned no usable answer — using fallback")
#         else:
#             log.info("  No network — skipping online search")

#         # ── Tier 6: Hardcoded fallback ────────────────────────────────
#         return self._fallback(text, lang)

#     # ── Online search (DuckDuckGo Instant Answer) ─────────────────────

#     def _online_search(self, query: str, lang: str) -> Optional[str]:
#         """
#         Query the DuckDuckGo Instant Answer API.
#         Returns a clean speakable string, or None if nothing useful found.
#         No API key required. Works offline-first: only called after
#         _network_available() confirms connectivity.

#         The API returns an AbstractText (encyclopaedic summary) or an
#         Answer (direct fact). Both are useful; RelatedTopics are skipped
#         as they tend to be too fragmentary for TTS.
#         """
#         try:
#             params = {
#                 "q":              query,
#                 "format":         "json",
#                 "no_html":        1,
#                 "skip_disambig":  1,
#             }
#             resp = requests.get(
#                 _DDG_URL, params=params, timeout=_ONLINE_TIMEOUT
#             )
#             resp.raise_for_status()
#             data = resp.json()

#             # Priority: direct Answer > AbstractText > Definition
#             for key in ("Answer", "AbstractText", "Definition"):
#                 text = data.get(key, "").strip()
#                 if text and len(text) > 20:
#                     clean = _clean_text(text)
#                     return _prefix_for_lang(clean, lang)

#             log.debug("DDG returned no usable instant answer for: %r", query)
#             return None

#         except requests.exceptions.Timeout:
#             log.warning("Online search timed out for: %r", query)
#             return None
#         except requests.exceptions.ConnectionError:
#             log.warning("Online search connection error for: %r", query)
#             return None
#         except Exception as exc:
#             log.warning("Online search error: %s", exc)
#             return None

#     # ── Helpers ───────────────────────────────────────────────────────

#     @staticmethod
#     def _is_llm_fallback(response: str) -> bool:
#         """
#         Return True if ask_llm() silently returned one of its own fallback
#         strings instead of a real LLM response. We detect this by checking
#         against every string in _LLM_FALLBACKS so we don't surface
#         "I'm having trouble thinking…" as if it were a real answer.
#         """
#         return response in _LLM_FALLBACKS.values()

#     def _dynamic(self, intent: str, lang: str,
#                  person_name: Optional[str]) -> str:
#         p = self._pers

#         if intent == "greeting":
#             return p.get_greeting(name=person_name)

#         if intent == "farewell":
#             return p.get_farewell()

#         if intent == "joke":
#             return p.get_joke()

#         if intent == "compliment":
#             return p.compliment_response()

#         if intent == "shallow_ack":
#             return p.get_shallow_ack_followup()

#         if intent == "time_query":
#             now = datetime.datetime.now().strftime("%I:%M %p")
#             return {
#                 "hindi":   f"Abhi {now} baje hain.",
#                 "marathi": f"Ata {now} vajle aahet.",
#             }.get(lang, f"The current time is {now}.")

#         if intent == "date_query":
#             today = datetime.datetime.now().strftime("%A, %d %B %Y")
#             return {
#                 "hindi":   f"Aaj {today} hai.",
#                 "marathi": f"Aaj {today} aahe.",
#             }.get(lang, f"Today is {today}.")

#         if intent == "weather_query":
#             return {
#                 "hindi":   "Mujhe internet nahi hai abhi — weather check nahi kar sakta.",
#                 "marathi": "Mala internet nahi aahe aata — weather check karta yeil na.",
#             }.get(lang, p.get_offline_response())

#         return p.get_thinking_response()

#     def _fallback(self, text: str, lang: str) -> RouteResult:
#         responses = {
#             "english": [
#                 "I am not sure I understood that. Could you say it differently?",
#                 "Hmm, that one is outside my current knowledge. Try asking me something else!",
#                 "I did not quite catch that. Could you rephrase?",
#             ],
#             "hindi": [
#                 "Samjha nahi bilkul. Thoda alag se poochho?",
#                 "Yeh meri knowledge se bahar hai. Kuch aur poochho!",
#                 "Dobara poochho please, theek se samajh nahi aaya.",
#             ],
#             "marathi": [
#                 "Nit samajla nahi mala. Vegalya padhdhatiney vicharal ka?",
#                 "Ha mala mahit nahi. Vegala prashna vichar!",
#                 "Punha saanga please — samajla nahi.",
#             ],
#         }
#         response = random.choice(responses.get(lang, responses["english"]))
#         log.info(f"  intent=fallback lang={lang!r}")
#         return RouteResult(
#             intent       = "unknown",
#             response     = response,
#             source       = "fallback",
#             lang         = lang,
#             emotion      = "curious",
#             gesture_hint = "thinking",
#         )

#     def set_personality(self, mode: str) -> None:
#         self._pers.set_mode(mode)


# # ── Module-level helpers ──────────────────────────────────────────────

# def _network_available(host: str = "8.8.8.8", port: int = 53,
#                         timeout: float = 1.5) -> bool:
#     """
#     Fast non-blocking network check: try to open a TCP socket to Google DNS.
#     Returns True within ~1.5s if internet is reachable, False otherwise.
#     No HTTP request, no DNS lookup — just a raw socket connect.
#     """
#     try:
#         socket.setdefaulttimeout(timeout)
#         with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
#             s.connect((host, port))
#         return True
#     except OSError:
#         return False


# def _clean_text(text: str) -> str:
#     """Strip Wikipedia citation markers like [1], [2] and tidy whitespace."""
#     text = re.sub(r"\[\d+\]", "", text)
#     text = re.sub(r"\s+", " ", text)
#     return text.strip()


# def _prefix_for_lang(text: str, lang: str) -> str:
#     """
#     Prepend a short language-appropriate lead-in so the answer doesn't
#     sound like it came out of nowhere during a spoken interaction.
#     """
#     prefixes = {
#         "hindi":   "Mujhe online mila — ",
#         "marathi": "Online sapat — ",
#         "english": "Here's what I found online: ",
#     }
#     return prefixes.get(lang, prefixes["english"]) + text


# # ── Module-level convenience ──────────────────────────────────────────

# _default_router = IntentRouter()

# def route(text: str, person_name: Optional[str] = None) -> RouteResult:
#     """Module-level shortcut: from brain.intent_router import route"""
#     return _default_router.route(text, person_name=person_name)


# """
# brain/intent_router.py
# ======================
# Central intent routing for the V2 Premium Robot.

# Pipeline for every user utterance:
#   1. Detect language       (lang_detect.detect_language)
#   2. Try predefined match  (predefined.PredefinedResponder.match)
#      — returns (intent, response) instantly with no GPU
#   3. If predefined returns None response → call personality dynamically
#      (greeting, farewell, joke, compliment, shallow_ack, time, date)
#   4. If no predefined match → ask_llm() (Ollama, on-device GPU)
#      → if LLM available and answers  → source="llm"
#      → if LLM unavailable / offline  → source="fallback" (hardcoded)

# Language behaviour:
#   - detect_language() runs on every utterance
#   - detected lang is passed to predefined.match() which picks the
#     correct language-tagged response (EN / HI: / MR:)
#   - personality methods also receive lang and return the right phrase
#   - Response always mirrors the speaker's language
#   - ask_llm() receives lang so Ollama is instructed to reply in kind

# Returns:
#   RouteResult(intent, response, source, lang, emotion, gesture_hint)

# Gesture hints:
#   The router suggests a gesture but does NOT execute it.
#   BehaviourManager reads gesture_hint and calls MotionExecutor.
# """

# import datetime
# import random
# from dataclasses import dataclass, field
# from typing import Optional

# from utils.logger        import get_logger
# from brain.predefined    import PredefinedResponder
# from brain.personality   import PersonalityManager
# from brain.lang_detect   import detect_language
# from core.api_client     import ask_llm, get_status       # ← added get_status

# log = get_logger(__name__)

# _predefined  = PredefinedResponder()
# _personality = PersonalityManager()


# # ── Result ────────────────────────────────────────────────────────────

# @dataclass
# class RouteResult:
#     intent:       str
#     response:     str
#     source:       str            # "predefined" | "personality" | "llm" | "fallback"
#     lang:         str            # "english" | "hindi" | "marathi"
#     emotion:      str = "neutral"
#     gesture_hint: str = ""       # suggested gesture name ("greet", "think", etc.)

#     def __repr__(self):
#         return (f"RouteResult(intent={self.intent!r}, source={self.source!r}, "
#                 f"lang={self.lang!r}, emotion={self.emotion!r}, "
#                 f"gesture={self.gesture_hint!r})")


# # ── Intent → emotion / gesture mapping ────────────────────────────────

# _INTENT_META = {
#     "greeting":        ("happy",     "greet"),
#     "farewell":        ("warm",      "greet"),
#     "identity":        ("confident", "explain"),
#     "capability":      ("confident", "explain"),
#     "emotion_query":   ("curious",   "thinking"),
#     "status_self":     ("happy",     ""),
#     "compliment":      ("happy",     "namaskar"),
#     "apology":         ("calm",      ""),
#     "joke":            ("playful",   "explain"),
#     "fun_fact":        ("curious",   "explain"),
#     "gesture_wave":    ("happy",     "greet"),
#     "gesture_namaskar":("warm",      "namaskar"),
#     "gesture_explain": ("confident", "explain"),
#     "gesture_think":   ("curious",   "thinking"),
#     "time_query":      ("neutral",   ""),
#     "date_query":      ("neutral",   ""),
#     "weather_query":   ("neutral",   "explain"),
#     "sleep":           ("calm",      ""),
#     "wake":            ("happy",     ""),
#     "college_query":   ("confident", "explain"),
#     "placement_query": ("confident", "explain"),
#     "shallow_ack":     ("curious",   "thinking"),
#     "unknown":         ("curious",   "thinking"),
#     "fallback":        ("calm",      "thinking"),
# }


# # ── Router ────────────────────────────────────────────────────────────

# class IntentRouter:
#     """
#     Routes user text to the correct response and metadata.

#     Parameters
#     ----------
#     personality_mode : str
#         "friendly" | "formal" | "playful" | "assistant"
#     """

#     def __init__(self, personality_mode: str = "friendly"):
#         self._pre  = _predefined
#         self._pers = PersonalityManager(mode=personality_mode)

#     def route(self, text: str,
#               person_name: Optional[str] = None) -> RouteResult:
#         """
#         Route one user utterance to a response.

#         Parameters
#         ----------
#         text        : raw transcribed user input
#         person_name : known person name from face recognition (or None)

#         Returns
#         -------
#         RouteResult with all fields populated.
#         """
#         if not text or not text.strip():
#             return self._fallback("empty", "english")

#         # ── 1. Detect language ────────────────────────────────────────
#         lang = detect_language(text)
#         log.info(f"Routing: {text!r}  [lang={lang}]")

#         # ── 2. Predefined match (two-pass, language-aware) ────────────
#         match = self._pre.match(text, lang=lang)

#         if match:
#             intent, response = match

#             # ── 3. Dynamic responses (response is None) ───────────────
#             if response is None:
#                 response = self._dynamic(intent, lang, person_name)
#                 source   = "personality"
#             else:
#                 source = "predefined"

#             emotion, gesture = _INTENT_META.get(intent, ("neutral", ""))
#             log.info(
#                 f"  intent={intent!r} source={source!r} "
#                 f"lang={lang!r} emotion={emotion!r} gesture={gesture!r}"
#             )
#             return RouteResult(
#                 intent       = intent,
#                 response     = response,
#                 source       = source,
#                 lang         = lang,
#                 emotion      = emotion,
#                 gesture_hint = gesture,
#             )

#         # ── 4. No predefined match → LLM, then fallback ───────────────
#         return self._llm_or_fallback(text, lang)

#     # ── LLM step (step 4) ─────────────────────────────────────────────

#     def _llm_or_fallback(self, text: str, lang: str) -> RouteResult:
#         """
#         Try Ollama first. If it is available and returns a real answer,
#         package it as source="llm". If Ollama is offline or the feature
#         is disabled, fall back to the hardcoded multilingual responses.

#         This method never raises — ask_llm() guarantees a string return,
#         and get_status() is a pure dict read with no I/O.
#         """
#         llm_available = get_status()["available"]

#         if llm_available:
#             response = ask_llm(text, lang=lang)
#             log.info(
#                 f"  intent=unknown source=llm lang={lang!r} "
#                 f"response={response[:60]!r}…"
#             )
#             return RouteResult(
#                 intent       = "unknown",
#                 response     = response,
#                 source       = "llm",
#                 lang         = lang,
#                 emotion      = "curious",
#                 gesture_hint = "thinking",
#             )

#         # Ollama offline → hardcoded fallback so robot is never silent
#         log.info(f"  LLM unavailable — using hardcoded fallback (lang={lang!r})")
#         return self._fallback(text, lang)

#     # ── Dynamic response builder ──────────────────────────────────────

#     def _dynamic(self, intent: str, lang: str,
#                  person_name: Optional[str]) -> str:
#         """
#         Called when predefined matched an intent but response is None.
#         Routes to the right personality / utility method.
#         """
#         p = self._pers

#         if intent == "greeting":
#             base = p.get_greeting(name=person_name)
#             return base

#         if intent == "farewell":
#             return p.get_farewell()

#         if intent == "joke":
#             return p.get_joke()

#         if intent == "compliment":
#             return p.compliment_response()

#         if intent == "shallow_ack":
#             return p.get_shallow_ack_followup()

#         if intent == "time_query":
#             now = datetime.datetime.now().strftime("%I:%M %p")
#             return {
#                 "hindi":   f"Abhi {now} baje hain.",
#                 "marathi": f"Ata {now} vajle aahet.",
#             }.get(lang, f"The current time is {now}.")

#         if intent == "date_query":
#             today = datetime.datetime.now().strftime("%A, %d %B %Y")
#             return {
#                 "hindi":   f"Aaj {today} hai.",
#                 "marathi": f"Aaj {today} aahe.",
#             }.get(lang, f"Today is {today}.")

#         if intent == "weather_query":
#             return {
#                 "hindi":   p.get_offline_response().replace(
#                                "I am", "Mein hoon").replace(
#                                "Looks like", "Lagta hai"),
#                 "marathi": "Mala internet nahi aahe aata — weather check karta yeil na.",
#             }.get(lang, p.get_offline_response())

#         # Fallback for any other None-response intent
#         return p.get_thinking_response()

#     # ── Fallback (last resort — LLM offline or feature disabled) ─────

#     def _fallback(self, text: str, lang: str) -> RouteResult:
#         responses = {
#             "english": [
#                 "I am not sure I understood that. Could you say it differently?",
#                 "Hmm, that one is outside my current knowledge. Try asking me something else!",
#                 "I did not quite catch that. Could you rephrase?",
#             ],
#             "hindi": [
#                 "Samjha nahi bilkul. Thoda alag se poochho?",
#                 "Yeh meri knowledge se bahar hai. Kuch aur poochho!",
#                 "Dobara poochho please, theek se samajh nahi aaya.",
#             ],
#             "marathi": [
#                 "Nit samajla nahi mala. Vegalya padhdhatiney vicharal ka?",
#                 "Ha mala mahit nahi. Vegala prashna vichar!",
#                 "Punha saanga please — samajla nahi.",
#             ],
#         }
#         response = random.choice(responses.get(lang, responses["english"]))
#         log.info(f"  intent=fallback lang={lang!r}")
#         return RouteResult(
#             intent       = "unknown",
#             response     = response,
#             source       = "fallback",
#             lang         = lang,
#             emotion      = "curious",
#             gesture_hint = "thinking",
#         )

#     def set_personality(self, mode: str) -> None:
#         self._pers.set_mode(mode)


# # ── Module-level convenience function ─────────────────────────────────

# _default_router = IntentRouter()

# def route(text: str, person_name: Optional[str] = None) -> RouteResult:
#     """Module-level shortcut: from brain.intent_router import route"""
#     return _default_router.route(text, person_name=person_name)


# """
# brain/intent_router.py
# ======================
# Central intent routing for the V2 Premium Robot.

# Pipeline for every user utterance:
#   1. Detect language       (lang_detect.detect_language)
#   2. Try predefined match  (predefined.PredefinedResponder.match)
#      — returns (intent, response) instantly with no GPU
#   3. If predefined returns None response → call personality dynamically
#      (greeting, farewell, joke, compliment, shallow_ack, time, date)
#   4. If no predefined match → fallback / LLM stub

# Language behaviour:
#   - detect_language() runs on every utterance
#   - detected lang is passed to predefined.match() which picks the
#     correct language-tagged response (EN / HI: / MR:)
#   - personality methods also receive lang and return the right phrase
#   - Response always mirrors the speaker's language

# Returns:
#   RouteResult(intent, response, source, lang, emotion, gesture_hint)

# Gesture hints:
#   The router suggests a gesture but does NOT execute it.
#   BehaviourManager reads gesture_hint and calls MotionExecutor.
# """

# import datetime
# import random
# from dataclasses import dataclass, field
# from typing import Optional

# from utils.logger        import get_logger
# from brain.predefined    import PredefinedResponder
# from brain.personality   import PersonalityManager
# from brain.lang_detect   import detect_language
# from core.api_client     import ask_llm

# log = get_logger(__name__)

# _predefined = PredefinedResponder()
# _personality = PersonalityManager()


# # ── Result ────────────────────────────────────────────────────────────

# @dataclass
# class RouteResult:
#     intent:       str
#     response:     str
#     source:       str            # "predefined" | "personality" | "dynamic" | "fallback"
#     lang:         str            # "english" | "hindi" | "marathi"
#     emotion:      str = "neutral"
#     gesture_hint: str = ""       # suggested gesture name ("greet", "think", etc.)

#     def __repr__(self):
#         return (f"RouteResult(intent={self.intent!r}, source={self.source!r}, "
#                 f"lang={self.lang!r}, emotion={self.emotion!r}, "
#                 f"gesture={self.gesture_hint!r})")


# # ── Intent → emotion / gesture mapping ────────────────────────────────

# _INTENT_META = {
#     "greeting":        ("happy",     "greet"),
#     "farewell":        ("warm",      "greet"),
#     "identity":        ("confident", "explain"),
#     "capability":      ("confident", "explain"),
#     "emotion_query":   ("curious",   "thinking"),
#     "status_self":     ("happy",     ""),
#     "compliment":      ("happy",     "namaskar"),
#     "apology":         ("calm",      ""),
#     "joke":            ("playful",   "explain"),
#     "fun_fact":        ("curious",   "explain"),
#     "gesture_wave":    ("happy",     "greet"),
#     "gesture_namaskar":("warm",      "namaskar"),
#     "gesture_explain": ("confident", "explain"),
#     "gesture_think":   ("curious",   "thinking"),
#     "time_query":      ("neutral",   ""),
#     "date_query":      ("neutral",   ""),
#     "weather_query":   ("neutral",   "explain"),
#     "sleep":           ("calm",      ""),
#     "wake":            ("happy",     ""),
#     "college_query":   ("confident", "explain"),
#     "placement_query": ("confident", "explain"),
#     "shallow_ack":     ("curious",   "thinking"),
#     "unknown":         ("curious",   "thinking"),
#     "fallback":        ("calm",      "thinking"),
# }


# # ── Router ────────────────────────────────────────────────────────────

# class IntentRouter:
#     """
#     Routes user text to the correct response and metadata.

#     Parameters
#     ----------
#     personality_mode : str
#         "friendly" | "formal" | "playful" | "assistant"
#     """

#     def __init__(self, personality_mode: str = "friendly"):
#         self._pre  = _predefined
#         self._pers = PersonalityManager(mode=personality_mode)

#     def route(self, text: str,
#               person_name: Optional[str] = None) -> RouteResult:
#         """
#         Route one user utterance to a response.

#         Parameters
#         ----------
#         text        : raw transcribed user input
#         person_name : known person name from face recognition (or None)

#         Returns
#         -------
#         RouteResult with all fields populated.
#         """
#         if not text or not text.strip():
#             return self._fallback("empty", "english")

#         # ── 1. Detect language ────────────────────────────────────────
#         lang = detect_language(text)
#         log.info(f"Routing: {text!r}  [lang={lang}]")

#         # ── 2. Predefined match (two-pass, language-aware) ────────────
#         match = self._pre.match(text, lang=lang)

#         if match:
#             intent, response = match

#             # ── 3. Dynamic responses (response is None) ───────────────
#             if response is None:
#                 response = self._dynamic(intent, lang, person_name)
#                 source   = "personality"
#             else:
#                 source = "predefined"

#             emotion, gesture = _INTENT_META.get(intent, ("neutral", ""))
#             log.info(
#                 f"  intent={intent!r} source={source!r} "
#                 f"lang={lang!r} emotion={emotion!r} gesture={gesture!r}"
#             )
#             return RouteResult(
#                 intent       = intent,
#                 response     = response,
#                 source       = source,
#                 lang         = lang,
#                 emotion      = emotion,
#                 gesture_hint = gesture,
#             )

#         # ── 4. No match → fallback ────────────────────────────────────
#         return self._fallback(text, lang)

#     # ── Dynamic response builder ──────────────────────────────────────

#     def _dynamic(self, intent: str, lang: str,
#                  person_name: Optional[str]) -> str:
#         """
#         Called when predefined matched an intent but response is None.
#         Routes to the right personality / utility method.
#         """
#         p = self._pers

#         if intent == "greeting":
#             base = p.get_greeting(name=person_name)
#             return base

#         if intent == "farewell":
#             return p.get_farewell()

#         if intent == "joke":
#             return p.get_joke()

#         if intent == "compliment":
#             return p.compliment_response()

#         if intent == "shallow_ack":
#             return p.get_shallow_ack_followup()

#         if intent == "time_query":
#             now = datetime.datetime.now().strftime("%I:%M %p")
#             return {
#                 "hindi":   f"Abhi {now} baje hain.",
#                 "marathi": f"Ata {now} vajle aahet.",
#             }.get(lang, f"The current time is {now}.")

#         if intent == "date_query":
#             today = datetime.datetime.now().strftime("%A, %d %B %Y")
#             return {
#                 "hindi":   f"Aaj {today} hai.",
#                 "marathi": f"Aaj {today} aahe.",
#             }.get(lang, f"Today is {today}.")

#         if intent == "weather_query":
#             return {
#                 "hindi":   p.get_offline_response().replace(
#                                "I am", "Mein hoon").replace(
#                                "Looks like", "Lagta hai"),
#                 "marathi": "Mala internet nahi aahe aata — weather check karta yeil na.",
#             }.get(lang, p.get_offline_response())

#         # Fallback for any other None-response intent
#         return p.get_thinking_response()

#     # ── Fallback ──────────────────────────────────────────────────────

#     def _fallback(self, text: str, lang: str) -> RouteResult:
#         responses = {
#             "english": [
#                 "I am not sure I understood that. Could you say it differently?",
#                 "Hmm, that one is outside my current knowledge. Try asking me something else!",
#                 "I did not quite catch that. Could you rephrase?",
#             ],
#             "hindi": [
#                 "Samjha nahi bilkul. Thoda alag se poochho?",
#                 "Yeh meri knowledge se bahar hai. Kuch aur poochho!",
#                 "Dobara poochho please, theek se samajh nahi aaya.",
#             ],
#             "marathi": [
#                 "Nit samajla nahi mala. Vegalya padhdhatiney vicharal ka?",
#                 "Ha mala mahit nahi. Vegala prashna vichar!",
#                 "Punha saanga please — samajla nahi.",
#             ],
#         }
#         response = random.choice(responses.get(lang, responses["english"]))
#         log.info(f"  intent=fallback lang={lang!r}")
#         return RouteResult(
#             intent       = "unknown",
#             response     = response,
#             source       = "fallback",
#             lang         = lang,
#             emotion      = "curious",
#             gesture_hint = "thinking",
#         )

#     def set_personality(self, mode: str) -> None:
#         self._pers.set_mode(mode)


# # ── Module-level convenience function ─────────────────────────────────

# _default_router = IntentRouter()

# def route(text: str, person_name: Optional[str] = None) -> RouteResult:
#     """Module-level shortcut: from brain.intent_router import route"""
#     return _default_router.route(text, person_name=person_name)




