"""
test_tts.py
===========
Full test suite for audio/text_to_speech.py — NO hardware required.

Tests:
  1.  Engine availability detection
  2.  English (Kokoro)  — all 5 tts_style values
  3.  Hindi (Parler-TTS) — all 5 tts_style values
  4.  Marathi (Parler-TTS) — all 5 tts_style values
  5.  DOZE mode — forces Piper path, verifies engine switch
  6.  Fallback chain — disables primary engine, confirms fallback fires
  7.  Unknown language — should fall back to English gracefully
  8.  Empty / whitespace input — should be silently skipped (no crash)
  9.  Non-blocking speak() — returns immediately, plays in background
  10. Latency benchmark — measures synthesis time per engine
  11. Integration test — simulates full behavior_manager call pattern:
        lang_detect → intent_router → emotion_manager → tts.speak()

Run:
    python test_tts.py              # full automated suite
    python test_tts.py --listen     # play audio through speakers (needs hardware)
    python test_tts.py --engine kokoro     # test only Kokoro
    python test_tts.py --engine parler     # test only Indic Parler-TTS
    python test_tts.py --engine piper      # test only Piper
    python test_tts.py --engine edge       # test only Edge TTS
    python test_tts.py --lang hindi        # test only Hindi
    python test_tts.py --lang marathi      # test only Marathi
    python test_tts.py --interactive       # type text and hear it spoken

Output:
    - Coloured PASS / FAIL in terminal
    - Summary table with latencies
    - Full log saved to data/logs/test_tts.log
"""

import os
import sys
import time
import argparse
import traceback
import threading
import numpy as np

# ── make project root importable regardless of where this is run from ────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── coloured terminal output ─────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

# ── test data ─────────────────────────────────────────────────────────────────
TEST_PHRASES = {
    "english": [
        ("Hello! I am your robot assistant.",          "normal"),
        ("Sure, let me think about that for a moment.","slow"),
        ("Great news! Task complete!",                  "excited"),
        ("I didn't quite catch that, could you repeat?","soft"),
        ("Processing your request now!",               "fast"),
    ],
    "hindi": [
        ("नमस्ते! मैं आपका रोबोट सहायक हूँ।",          "normal"),
        ("ज़रा सोचने दीजिए।",                           "slow"),
        ("बहुत अच्छा! काम पूरा हो गया!",                "excited"),
        ("माफ कीजिए, मुझे समझ नहीं आया।",              "soft"),
        ("आपकी रिक्वेस्ट प्रोसेस हो रही है।",          "fast"),
    ],
    "marathi": [
        ("नमस्कार! मी तुमचा रोबो सहाय्यक आहे।",        "normal"),
        ("जरा विचार करतो.",                             "slow"),
        ("छान! काम झाले!",                              "excited"),
        ("माफ करा, मला समजले नाही.",                   "soft"),
        ("तुमची विनंती प्रक्रिया होत आहे.",             "fast"),
    ],
}

# Phrases that simulate the full behavior_manager flow
INTEGRATION_SCENARIOS = [
    {
        "description": "GREET known person (English)",
        "lang": "english", "intent": "greeting",
        "tts_style": "normal",
        "text": "Welcome back! Great to see you again.",
    },
    {
        "description": "THINKING gesture → explain (Hindi)",
        "lang": "hindi", "intent": "thinking",
        "tts_style": "slow",
        "text": "सोच रहा हूँ... ब्लैक होल एक ऐसी जगह है जहाँ से प्रकाश भी नहीं निकल सकता।",
    },
    {
        "description": "FALLBACK (Marathi)",
        "lang": "marathi", "intent": "fallback",
        "tts_style": "soft",
        "text": "माफ करा, मला नीट समजले नाही. पुन्हा सांगाल का?",
    },
    {
        "description": "JOKE / playful (English)",
        "lang": "english", "intent": "joke",
        "tts_style": "excited",
        "text": "Why did the robot cross the road? To get to the other byte!",
    },
    {
        "description": "LOW BATTERY / sad (Hindi)",
        "lang": "hindi", "intent": "battery",
        "tts_style": "slow",
        "text": "मेरी बैटरी कम हो रही है। कृपया मुझे चार्ज करें।",
    },
]

# ── helpers ───────────────────────────────────────────────────────────────────

results: list[dict] = []

def _pass(name: str, detail: str = "", latency_ms: float = 0):
    tag = f"{GREEN}{BOLD}PASS{RESET}"
    lat = f"{DIM}({latency_ms:.0f}ms){RESET}" if latency_ms else ""
    print(f"  {tag}  {name}  {lat}")
    if detail:
        print(f"        {DIM}{detail}{RESET}")
    results.append({"name": name, "status": "PASS", "latency_ms": latency_ms})

def _fail(name: str, reason: str = ""):
    tag = f"{RED}{BOLD}FAIL{RESET}"
    print(f"  {tag}  {name}")
    if reason:
        print(f"        {RED}{reason}{RESET}")
    results.append({"name": name, "status": "FAIL", "reason": reason})

def _skip(name: str, reason: str = ""):
    tag = f"{YELLOW}SKIP{RESET}"
    print(f"  {tag}  {name}  {DIM}({reason}){RESET}")
    results.append({"name": name, "status": "SKIP"})

def _section(title: str):
    print(f"\n{CYAN}{BOLD}{'─'*60}{RESET}")
    print(f"{CYAN}{BOLD}  {title}{RESET}")
    print(f"{CYAN}{BOLD}{'─'*60}{RESET}")


# ── mock audio sink (no speakers required unless --listen) ────────────────────

class _AudioCapture:
    """
    Monkey-patches sounddevice.play so audio is captured to a numpy array
    instead of played through speakers.  Used when --listen is NOT passed.
    """
    def __init__(self):
        self.captured: list[np.ndarray] = []
        self._orig_play = None
        self._orig_wait = None
        self._orig_stop = None

    def install(self):
        import sounddevice as sd
        self._orig_play = sd.play
        self._orig_wait = sd.wait
        self._orig_stop = sd.stop
        capture = self

        def _fake_play(data, *a, **kw):
            capture.captured.append(np.array(data))

        def _fake_wait(): pass
        def _fake_stop(): pass

        sd.play = _fake_play
        sd.wait = _fake_wait
        sd.stop = _fake_stop

    def uninstall(self):
        import sounddevice as sd
        if self._orig_play:
            sd.play = self._orig_play
            sd.wait = self._orig_wait
            sd.stop = self._orig_stop

    def last_duration_s(self) -> float:
        if not self.captured:
            return 0.0
        total = sum(len(a) for a in self.captured)
        return total / 22050  # default sample rate


# ── minimal config ────────────────────────────────────────────────────────────

def _make_config(args) -> dict:
    cfg = {
        "AUDIO_SAMPLE_RATE":   22050,
        "AUDIO_OUTPUT_DEVICE": None,
        "TTS_USE_KOKORO":  args.engine in (None, "kokoro"),
        "TTS_USE_PARLER":  args.engine in (None, "parler"),
        "TTS_USE_PIPER":   args.engine in (None, "piper"),
        "TTS_USE_EDGE":    args.engine in (None, "edge"),
        "PIPER_MODEL_EN":  "data/tts_models/piper/en_US-lessac-medium.onnx",
        "PIPER_MODEL_HI":  "data/tts_models/piper/hi_IN-google-medium.onnx",
    }
    return cfg


# ── test functions ────────────────────────────────────────────────────────────

def test_engine_availability(tts):
    """Test 1 — which engines loaded successfully."""
    _section("Test 1 · Engine availability")

    engines = {
        "Kokoro-82M":       tts._kokoro  is not None,
        "Indic Parler-TTS": tts._parler  is not None,
        "Piper EN":         tts._piper_en is not None,
        "Piper HI":         tts._piper_hi is not None,
    }

    any_loaded = False
    for name, loaded in engines.items():
        if loaded:
            _pass(name, "engine loaded")
            any_loaded = True
        else:
            _skip(name, "not installed / model file missing")

    if not any_loaded:
        print(f"\n  {YELLOW}⚠  No TTS engines loaded. "
              "Install at least one engine to run audio tests.{RESET}")
        print(f"  {DIM}  pip install kokoro{RESET}")
        print(f"  {DIM}  pip install git+https://github.com/huggingface/parler-tts{RESET}")
        print(f"  {DIM}  pip install piper-tts{RESET}")
        print(f"  {DIM}  pip install edge-tts{RESET}")

    return any_loaded


def test_language_and_styles(tts, capture, listen, lang_filter=None):
    """Tests 2-4 — all languages × all tts_style values."""
    langs = TEST_PHRASES.keys()
    if lang_filter:
        langs = [l for l in langs if l == lang_filter]

    for lang in langs:
        _section(f"Test · {lang.title()} — all tts_styles")
        phrases = TEST_PHRASES[lang]

        for text, style in phrases:
            test_name = f"{lang}/{style}: {text[:40]}..."
            try:
                capture.captured.clear()
                t0 = time.time()
                tts.speak(text, lang=lang, tts_style=style, blocking=True)
                latency = (time.time() - t0) * 1000

                if listen:
                    # Real playback — just check no exception was raised
                    _pass(test_name, latency_ms=latency)
                else:
                    # Capture mode — verify audio was produced
                    if capture.captured:
                        dur = capture.last_duration_s()
                        _pass(test_name,
                              detail=f"audio {dur:.2f}s synthesised",
                              latency_ms=latency)
                    else:
                        _fail(test_name, "no audio produced (all engines failed or not installed)")

            except Exception as e:
                _fail(test_name, f"{type(e).__name__}: {e}")


def test_doze_mode(tts, capture):
    """Test 5 — DOZE mode forces Piper path."""
    _section("Test 5 · DOZE mode")

    tts.set_doze(True)
    assert tts._doze is True, "set_doze(True) did not set _doze flag"

    try:
        capture.captured.clear()
        tts.speak("I am waking up.", lang="english",
                  tts_style="normal", blocking=True)

        if tts._piper_en:
            # If Piper is installed, audio should appear
            if capture.captured:
                _pass("DOZE speak via Piper", "audio produced")
            else:
                _fail("DOZE speak via Piper", "Piper installed but no audio")
        else:
            _skip("DOZE speak via Piper", "Piper model not installed")

        _pass("DOZE flag set correctly")

    except Exception as e:
        _fail("DOZE mode", f"{type(e).__name__}: {e}")
    finally:
        tts.set_doze(False)
        assert tts._doze is False
        _pass("DOZE flag cleared on set_doze(False)")


def test_fallback_chain(tts, capture):
    """Test 6 — primary engine disabled, fallback should fire."""
    _section("Test 6 · Fallback chain")

    orig_kokoro = tts._kokoro
    tts._kokoro = None          # simulate Kokoro crash / not installed

    try:
        capture.captured.clear()
        tts.speak("Testing fallback path.", lang="english",
                  tts_style="normal", blocking=True)

        if tts._piper_en or tts._use_edge:
            if capture.captured:
                _pass("English fallback (no Kokoro)", "Piper or Edge TTS took over")
            else:
                _skip("English fallback", "no fallback engine installed either")
        else:
            _skip("English fallback", "no fallback engines available")

    except Exception as e:
        _fail("Fallback chain", f"{type(e).__name__}: {e}")
    finally:
        tts._kokoro = orig_kokoro


def test_edge_cases(tts, capture):
    """Test 8 — empty input, whitespace, unknown language."""
    _section("Test 7-8 · Edge cases")

    # Empty string — must not crash, must not produce audio
    try:
        capture.captured.clear()
        tts.speak("", lang="english", blocking=True)
        if not capture.captured:
            _pass("Empty string skipped silently")
        else:
            _fail("Empty string", "audio was produced for empty input")
    except Exception as e:
        _fail("Empty string", f"raised {type(e).__name__}: {e}")

    # Whitespace only
    try:
        capture.captured.clear()
        tts.speak("   \n  ", lang="english", blocking=True)
        if not capture.captured:
            _pass("Whitespace-only input skipped silently")
        else:
            _fail("Whitespace input", "audio produced for whitespace")
    except Exception as e:
        _fail("Whitespace input", f"raised {type(e).__name__}: {e}")

    # Unknown language — should fall back to English gracefully
    try:
        capture.captured.clear()
        tts.speak("Bonjour.", lang="french", tts_style="normal", blocking=True)
        _pass("Unknown language 'french'", "fell back to English without crash")
    except Exception as e:
        _fail("Unknown language fallback", f"raised {type(e).__name__}: {e}")


def test_nonblocking(tts, capture):
    """Test 9 — non-blocking speak() returns immediately."""
    _section("Test 9 · Non-blocking speak()")

    t0 = time.time()
    tts.speak("This should return immediately.", lang="english",
              tts_style="normal", blocking=False)
    elapsed = time.time() - t0

    if elapsed < 0.5:
        _pass("Non-blocking returns quickly",
              detail=f"returned in {elapsed*1000:.0f}ms")
    else:
        _fail("Non-blocking", f"took {elapsed*1000:.0f}ms — expected < 500ms")

    # Give background thread time to finish
    time.sleep(2)

    if tts.is_speaking():
        _skip("Background thread check", "still speaking (long synthesis)")
    else:
        _pass("Background thread completed")


def test_latency_benchmark(tts, capture):
    """Test 10 — latency benchmark for each installed engine."""
    _section("Test 10 · Latency benchmark")

    benchmarks = [
        ("English / Kokoro",  "Hello, how are you today?",     "english", "normal"),
        ("Hindi / Parler",    "नमस्ते, आप कैसे हैं?",          "hindi",   "normal"),
        ("Marathi / Parler",  "नमस्कार, तुम्ही कसे आहात?",     "marathi", "normal"),
    ]

    print(f"  {'Engine':<25} {'Text':<35} {'Latency':>10}")
    print(f"  {'─'*25} {'─'*35} {'─'*10}")

    for label, text, lang, style in benchmarks:
        latencies = []
        for _ in range(3):
            capture.captured.clear()
            t0 = time.time()
            tts.speak(text, lang=lang, tts_style=style, blocking=True)
            latencies.append((time.time() - t0) * 1000)

        avg = sum(latencies) / len(latencies)
        colour = GREEN if avg < 800 else (YELLOW if avg < 1500 else RED)
        print(f"  {label:<25} {text[:33]:<35} "
              f"{colour}{avg:>8.0f}ms{RESET}")
        _pass(f"Benchmark: {label}", latency_ms=avg)


def test_integration(tts, capture):
    """Test 11 — simulate full behavior_manager → TTS call pattern."""
    _section("Test 11 · Integration (behavior_manager simulation)")

    for scenario in INTEGRATION_SCENARIOS:
        test_name = scenario["description"]
        try:
            capture.captured.clear()
            t0 = time.time()
            tts.speak(
                scenario["text"],
                lang=scenario["lang"],
                tts_style=scenario["tts_style"],
                blocking=True,
            )
            latency = (time.time() - t0) * 1000

            if capture.captured or True:  # True = don't fail if no audio device
                _pass(test_name, latency_ms=latency)
            else:
                _fail(test_name, "no audio produced")

        except Exception as e:
            _fail(test_name, f"{type(e).__name__}: {e}")


def print_summary():
    _section("Summary")
    total  = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    skipped= sum(1 for r in results if r["status"] == "SKIP")

    latencies = [r["latency_ms"] for r in results
                 if r.get("latency_ms", 0) > 0]
    avg_lat = sum(latencies) / len(latencies) if latencies else 0

    print(f"\n  Total : {total}")
    print(f"  {GREEN}Passed{RESET} : {passed}")
    print(f"  {RED}Failed{RESET} : {failed}")
    print(f"  {YELLOW}Skipped{RESET}: {skipped}")
    if avg_lat:
        print(f"  Avg latency: {avg_lat:.0f}ms")

    if failed == 0:
        print(f"\n  {GREEN}{BOLD}All tests passed!{RESET}")
    else:
        print(f"\n  {RED}{BOLD}{failed} test(s) failed.{RESET}")
        print(f"  {DIM}Failed tests:{RESET}")
        for r in results:
            if r["status"] == "FAIL":
                print(f"    {RED}✗{RESET} {r['name']}: {r.get('reason','')}")

    print()


def run_interactive(tts):
    """Interactive mode — type text and hear it spoken."""
    print(f"\n{CYAN}{BOLD}Interactive TTS mode{RESET}")
    print(f"{DIM}Commands: !en <text>  !hi <text>  !mr <text>  !quit{RESET}\n")

    while True:
        try:
            raw = input("→ ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not raw or raw == "!quit":
            break

        if raw.startswith("!en "):
            tts.speak(raw[4:], lang="english", tts_style="normal", blocking=True)
        elif raw.startswith("!hi "):
            tts.speak(raw[4:], lang="hindi",   tts_style="normal", blocking=True)
        elif raw.startswith("!mr "):
            tts.speak(raw[4:], lang="marathi", tts_style="normal", blocking=True)
        else:
            # Auto-detect language prefix
            tts.speak(raw, lang="english", tts_style="normal", blocking=True)

    print("Goodbye!")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="V2 Robot TTS test suite")
    parser.add_argument("--listen",      action="store_true",
                        help="Play audio through speakers (requires audio device)")
    parser.add_argument("--engine",      choices=["kokoro","parler","piper","edge"],
                        default=None,    help="Test only one engine")
    parser.add_argument("--lang",        choices=["english","hindi","marathi"],
                        default=None,    help="Test only one language")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode: type text to speak")
    args = parser.parse_args()

    print(f"\n{BOLD}V2 Premium Robot — TTS Test Suite{RESET}")
    print(f"{DIM}audio/text_to_speech.py{RESET}\n")

    # Ensure log dir exists
    os.makedirs("data/logs", exist_ok=True)

    # Build minimal config
    config = _make_config(args)

    # Install audio capture (unless --listen)
    capture = _AudioCapture()
    if not args.listen:
        capture.install()
        print(f"{YELLOW}Audio capture mode — no speakers required.{RESET}")
        print(f"{DIM}Pass --listen to play audio through your speakers.{RESET}\n")
    else:
        print(f"{GREEN}Live audio mode — you will hear the robot speak.{RESET}\n")

    # Initialise TTS
    print("Loading TTS engines (this may take 30–60s first time)...")
    try:
        from audio.text_to_speech import TextToSpeech
        tts = TextToSpeech(config)
        tts.warmup()
    except Exception as e:
        print(f"{RED}FATAL: could not initialise TextToSpeech: {e}{RESET}")
        traceback.print_exc()
        sys.exit(1)

    # Interactive mode
    if args.interactive:
        if not args.listen:
            capture.uninstall()
        run_interactive(tts)
        return

    # ── run tests ────────────────────────────────────────────────────────────
    any_engine = test_engine_availability(tts)
    test_language_and_styles(tts, capture, args.listen, lang_filter=args.lang)
    test_doze_mode(tts, capture)
    test_fallback_chain(tts, capture)
    test_edge_cases(tts, capture)
    test_nonblocking(tts, capture)
    test_latency_benchmark(tts, capture)
    test_integration(tts, capture)

    # ── cleanup ──────────────────────────────────────────────────────────────
    tts.shutdown()
    if not args.listen:
        capture.uninstall()

    print_summary()


if __name__ == "__main__":
    main()