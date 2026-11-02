# =============================================================================
# core/api_client.py
# Ollama LLM client for the V2 Premium Greeter Robot.
#
# Responsibilities:
#   - Health-check Ollama at boot (is it running? is the model loaded?)
#   - ask_llm(prompt, lang, system_override) → str
#   - Cache responses so repeated questions don't hit the GPU
#   - Degrade gracefully on every failure — never raise to the caller
#   - Always return a speakable string, never None or an exception
#
# Call chain:
#   intent_router.py  (step 4 — no predefined match)
#       └─→ ask_llm(prompt, lang)
#               └─→ cache hit?  → return cached response
#               └─→ cache miss  → POST /api/generate to Ollama
#                       └─→ success  → cache + return response
#                       └─→ failure  → return _fallback_response(lang)
#
# This module never raises. All errors are logged and a fallback string
# is returned so the robot can always say something.
#
# Config keys used (config.py):
#   OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
#   OLLAMA_NUM_PREDICT, OLLAMA_TEMPERATURE, OLLAMA_SYSTEM_PROMPT
#   CACHE_FILE , FEATURE_LLM
# =============================================================================

import hashlib
import json
import os
import time
from typing import Optional

import requests

import config
from utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Language-aware system prompt injections
# The base system prompt lives in config.py (OLLAMA_SYSTEM_PROMPT).
# These additions are appended when a specific language is detected so the
# model is explicitly instructed to respond in the right language.
# ---------------------------------------------------------------------------

_LANG_INSTRUCTION = {
    "english": (
        "Respond in English only. Use short, basic words. "
        "Example: 'Hello! Welcome. How can I help you today?'"
    ),
    "hindi": (
        "CRITICAL: Write in basic HINDI using DEVANAGARI SCRIPT ONLY. "
        "Do NOT use English alphabets. Do NOT use heavy or complex words like 'प्रशंसा' or 'कार्यप्रणाली'. "
        "Use everyday spoken words like 'नमस्ते', 'स्वागत', 'मदद'. "
        "Example: 'नमस्ते! आपका स्वागत है। मैं आपकी क्या मदद कर सकता हूँ?'"
    ),
    "marathi": (
        "CRITICAL: Write in basic MARATHI using DEVANAGARI SCRIPT ONLY. "
        "Do NOT use English alphabets. Do NOT mix Hindi words like 'hoon', 'hai', or 'main'. "
        "Do NOT use complex or heavy words. Use daily conversational Marathi. "
        "Example: 'नमस्कार! तुमचे स्वागत आहे. मी तुम्हाला काय मदत करू?'"
    ),
}

# _LANG_INSTRUCTION = {
#     "english":  "Respond in English only.",
#     "hindi":    "Respond in Hindi (Devanagari script). Keep it simple and natural. do not use complex words keep it simple",
#     "marathi":  "Respond in Marathi (Devanagari script). Keep it simple and natural.  do not use complex words keep it simple , this is marathi do not mix hindi in it",
# }

# ---------------------------------------------------------------------------
# Offline / error fallback strings (mirrors personality.py get_offline_response)
# Used when Ollama is unreachable or returns garbage — robot must say something.
# ---------------------------------------------------------------------------
_FALLBACK = {
    "english": "I'm having trouble thinking right now. Could you please ask me again?",
    "hindi":   "मुझे अभी सोचने में थोड़ी परेशानी हो रही है। क्या आप फिर से पूछ सकते हैं?",
    "marathi": "मला आत्ता विचार करण्यात थोडी अडचण येत आहे. कृपया पुन्हा विचारा.",
}

# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------
_cache: dict[str, str] = {}          # in-memory response cache
_cache_loaded: bool = False          # whether disk cache has been read
_ollama_available: bool = False      # set by health_check() at boot
_last_health_check: float = 0.0      # timestamp of last health check
_HEALTH_RECHECK_INTERVAL = 30.0      # re-probe Ollama every 30s after failure


# =============================================================================
# Public API
# =============================================================================

def health_check() -> bool:
    """
    Verify Ollama is running and the configured model is available.

    Called by core/controller.py at boot. Also called lazily before
    each ask_llm() if Ollama was previously unavailable.

    Returns True if Ollama is reachable and model is loaded, False otherwise.
    Logs a clear, actionable message on failure.
    """
    global _ollama_available, _last_health_check

    try:
        # /api/tags lists all pulled models — lightweight, no GPU usage
        url = f"{config.OLLAMA_URL}/api/tags"
        resp = requests.get(url, timeout=3.0)
        resp.raise_for_status()

        data = resp.json()
        available_models = [m["name"] for m in data.get("models", [])]

        # Model name in Ollama can be "llama3.2:3b" or "llama3.2:3b-instruct-q4_K_M"
        # Match on the base name before the colon for flexibility
        base_model = config.OLLAMA_MODEL.split(":")[0]
        model_found = any(
            m.split(":")[0] == base_model for m in available_models
        )

        if not model_found:
            log.warning(
                "Ollama is running but model '%s' is not pulled. "
                "Run: ollama pull %s",
                config.OLLAMA_MODEL, config.OLLAMA_MODEL,
            )
            _ollama_available = False
        else:
            if not _ollama_available:
                log.info(
                    "Ollama is available. Model '%s' ready.",
                    config.OLLAMA_MODEL,
                )
            _ollama_available = True

    except requests.exceptions.ConnectionError:
        if _ollama_available:   # only log on transition, not every call
            log.error(
                "Cannot reach Ollama at %s. "
                "Is it running? Try: sudo systemctl start ollama",
                config.OLLAMA_URL,
            )
        _ollama_available = False

    except requests.exceptions.Timeout:
        log.warning("Ollama health check timed out at %s", config.OLLAMA_URL)
        _ollama_available = False

    except Exception as exc:
        log.error("Ollama health check failed: %s", exc)
        _ollama_available = False

    _last_health_check = time.monotonic()
    return _ollama_available


def ask_llm(
    prompt: str,
    lang: str = "english",
    system_override: Optional[str] = None,
    use_cache: bool = True,
) -> str:
    """
    Send a prompt to Ollama and return the response as a plain string.

    This is the only function intent_router.py needs to call.

    Args:
        prompt:          The user's utterance or question.
        lang:            Detected language — "english" | "hindi" | "marathi".
                         Controls which language instruction is appended to
                         the system prompt and which fallback string to use.
        system_override: If provided, replaces config.OLLAMA_SYSTEM_PROMPT
                         entirely. Useful for specialised sub-tasks.
        use_cache:       Check and populate the response cache. Disable for
                         dynamic queries (time, date, live data).

    Returns:
        A speakable string — always. Never None, never raises.
    """
    if not config.FEATURE_LLM:
        log.debug("FEATURE_LLM is disabled — returning fallback")
        return _fallback_response(lang)

    # -- Lazy re-probe Ollama if it was down --------------------------------
    global _ollama_available, _last_health_check
    elapsed = time.monotonic() - _last_health_check
    if not _ollama_available and elapsed > _HEALTH_RECHECK_INTERVAL:
        health_check()

    if not _ollama_available:
        log.warning("ask_llm called but Ollama is unavailable — using fallback")
        return _fallback_response(lang)

    # -- Cache lookup --------------------------------------------------------
    _load_cache_from_disk()
    cache_key = _make_cache_key(prompt, lang)
    if use_cache and cache_key in _cache:
        log.debug("Cache hit for prompt (lang=%s): %.40s…", lang, prompt)
        return _cache[cache_key]

    # -- Build system prompt -------------------------------------------------
    if system_override:
        system_prompt = system_override
    else:
        lang_instruction = _LANG_INSTRUCTION.get(lang, _LANG_INSTRUCTION["english"])
        system_prompt = f"{config.OLLAMA_SYSTEM_PROMPT}\n{lang_instruction}"

    # -- Call Ollama ---------------------------------------------------------
    payload = {
        "model":  config.OLLAMA_MODEL,
        "prompt": prompt,
        "system": system_prompt,
        "stream": False,
        "options": {
            "num_predict": config.OLLAMA_NUM_PREDICT,
            "temperature": config.OLLAMA_TEMPERATURE,
            "stop": ["\n\n", "Human:", "User:"],  # prevent run-on completions
        },
    }

    t_start = time.monotonic()
    try:
        url = f"{config.OLLAMA_URL}/api/generate"
        resp = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT)
        resp.raise_for_status()
        latency = time.monotonic() - t_start

        data = resp.json()
        response_text = data.get("response", "").strip()

        if not response_text:
            log.warning(
                "Ollama returned an empty response for prompt: %.60s…", prompt
            )
            return _fallback_response(lang)

        log.info(
            "LLM response in %.2fs (lang=%s, tokens=%s): %.60s…",
            latency,
            lang,
            data.get("eval_count", "?"),
            response_text,
        )

        # -- Cache the response ----------------------------------------------
        if use_cache:
            _cache[cache_key] = response_text
            _save_cache_to_disk()

        return response_text

    except requests.exceptions.Timeout:
        latency = time.monotonic() - t_start
        log.error(
            "Ollama request timed out after %.1fs (limit=%ds). "
            "Consider a smaller model or reducing OLLAMA_NUM_PREDICT.",
            latency, config.OLLAMA_TIMEOUT,
        )
        _ollama_available = False
        return _fallback_response(lang)

    except requests.exceptions.ConnectionError:
        log.error(
            "Lost connection to Ollama mid-request. "
            "Check: sudo systemctl status ollama"
        )
        _ollama_available = False
        return _fallback_response(lang)

    except requests.exceptions.HTTPError as exc:
        log.error("Ollama HTTP error %s for prompt: %.60s…", exc, prompt)
        return _fallback_response(lang)

    except (json.JSONDecodeError, KeyError) as exc:
        log.error("Ollama returned unparseable response: %s", exc)
        return _fallback_response(lang)

    except Exception as exc:
        log.error("Unexpected error in ask_llm: %s", exc, exc_info=True)
        return _fallback_response(lang)


def clear_cache() -> None:
    """
    Clear the in-memory and on-disk response cache.
    Call this from sync/update_handler.py after a knowledge update,
    or manually during development.
    """
    global _cache
    _cache = {}
    try:
        if os.path.exists(config.CACHE_FILE ):
            os.remove(config.CACHE_FILE )
            log.info("LLM response cache cleared")
    except OSError as exc:
        log.warning("Could not delete cache file: %s", exc)


def get_status() -> dict:
    """
    Return current client status as a dict.
    Used by core/controller.py for health reporting and debug logging.

    Returns:
        {
          "available": bool,
          "model": str,
          "url": str,
          "cache_entries": int,
          "last_health_check": float,
        }
    """
    return {
        "available":         _ollama_available,
        "model":             config.OLLAMA_MODEL,
        "url":               config.OLLAMA_URL,
        "cache_entries":     len(_cache),
        "last_health_check": _last_health_check,
    }


# =============================================================================
# Internal helpers — not part of the public API
# =============================================================================

def _fallback_response(lang: str) -> str:
    """
    Return a language-appropriate fallback string when Ollama is unavailable.
    Mirrors the behaviour of personality.py get_offline_response() so the
    robot always says something meaningful rather than staying silent.
    """
    return _FALLBACK.get(lang, _FALLBACK["english"])


def _make_cache_key(prompt: str, lang: str) -> str:
    """
    Create a stable, compact cache key from the prompt and language.
    Uses MD5 (not for security — just for a short fixed-length key).
    Lowercases and strips the prompt so minor variations still hit the cache.
    """
    normalised = f"{lang}:{prompt.lower().strip()}"
    return hashlib.md5(normalised.encode("utf-8")).hexdigest()


def _load_cache_from_disk() -> None:
    """
    Load the response cache from CACHE_FILE  into memory.
    Only runs once per process — subsequent calls are no-ops.
    Silently skips if the file doesn't exist yet.
    """
    global _cache, _cache_loaded
    if _cache_loaded:
        return
    _cache_loaded = True

    if not os.path.exists(config.CACHE_FILE ):
        log.debug("No cache file found at %s — starting fresh", config.CACHE_FILE )
        return

    try:
        with open(config.CACHE_FILE , "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            _cache = data
            log.debug("Loaded %d cached LLM responses from disk", len(_cache))
        else:
            log.warning("Cache file is malformed — ignoring")
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read cache file: %s — starting fresh", exc)


def _save_cache_to_disk() -> None:
    """
    Persist the in-memory cache to CACHE_FILE .
    Silently skips on write error — cache is not critical.
    """
    try:
        os.makedirs(os.path.dirname(config.CACHE_FILE ), exist_ok=True)
        with open(config.CACHE_FILE , "w", encoding="utf-8") as f:
            json.dump(_cache, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        log.warning("Could not write cache file: %s", exc)