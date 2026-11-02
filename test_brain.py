"""
test_brain.py
=============
Windows-compatible terminal test for the V2 Robot brain layer.

Tests:
  brain/predefined.py       — keyword matching, two-pass, language-aware
  brain/personality.py      — phrase generation, mode switching, multilingual
  brain/lang_detect.py      — English / Hindi / Marathi detection
  brain/intent_router.py    — full routing pipeline
  brain/engage.py           — shallow ack, silence, topic injection
  utils/timer.py            — CountdownTimer, WatchdogTimer, StopWatch
  utils/helper.py           — clamp, lerp, elapsed_since, load/save json

NO hardware, NO Jetson, NO LLM, NO DeepFace needed.

Run:
    python test_brain.py           # automated test suite
    python test_brain.py --chat    # interactive chat (type to the robot)
"""

import os
import sys
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Colour helpers ────────────────────────────────────────────────────
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

_pass = 0
_fail = 0


def ok(label: str):
    global _pass
    _pass += 1
    print(f"  {GREEN}✓{RESET} {label}")


def fail(label: str, reason: str = ""):
    global _fail
    _fail += 1
    r = f"  {RED}({reason}){RESET}" if reason else ""
    print(f"  {RED}✗{RESET} {label}{r}")


def section(title: str):
    print(f"\n{CYAN}{'─' * 62}{RESET}")
    print(f"{CYAN}  {title}{RESET}")
    print(f"{CYAN}{'─' * 62}{RESET}")


# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

def test_helpers():
    section("utils/helper.py")

    from utils.helper import clamp, lerp, elapsed_since, load_json, save_json

    # clamp
    assert clamp(150, 0, 100) == 100;  ok("clamp(150, 0, 100) == 100")
    assert clamp(-5,  0, 100) == 0;    ok("clamp(-5,  0, 100) == 0")
    assert clamp(50,  0, 100) == 50;   ok("clamp(50,  0, 100) == 50")

    # lerp
    assert abs(lerp(0, 10, 0.5) - 5.0) < 1e-9; ok("lerp(0, 10, 0.5) == 5.0")
    assert lerp(0, 10, 0.0) == 0.0;  ok("lerp t=0 → a")
    assert lerp(0, 10, 1.0) == 10.0; ok("lerp t=1 → b")

    # elapsed_since
    snap = time.monotonic()
    time.sleep(0.05)
    e = elapsed_since(snap)
    if 0.02 <= e <= 0.20:
        ok(f"elapsed_since() ≈ 0.05s  (got {e:.3f}s)")
    else:
        fail("elapsed_since() out of range", f"got {e:.3f}s")

    # load_json / save_json round-trip
    tmp = os.path.join(tempfile.gettempdir(), "v2_robot_test_helper.json")
    data = {"robot": "V2", "version": 2}
    assert save_json(tmp, data);        ok("save_json() returned True")
    loaded = load_json(tmp)
    assert loaded == data;              ok("load_json() round-trip matches")
    missing = load_json("/nonexistent/path/file.json", default={"x": 1})
    assert missing == {"x": 1};        ok("load_json() returns default on missing file")


# ══════════════════════════════════════════════════════════════════════
# TIMERS
# ══════════════════════════════════════════════════════════════════════

def test_timers():
    section("utils/timer.py")

    from utils.timer import CountdownTimer, WatchdogTimer, StopWatch

    # ── CountdownTimer fires callback ─────────────────────────────────
    fired = []
    cd = CountdownTimer(duration=0.15,
                        on_expire=lambda: fired.append(1),
                        name="test-cd")
    cd.start()
    assert cd.running;          ok("CountdownTimer.running == True after start()")
    assert cd.remaining > 0;   ok("CountdownTimer.remaining > 0 immediately")
    time.sleep(0.35)
    if fired:
        ok("CountdownTimer fired on_expire callback")
    else:
        fail("CountdownTimer did not fire after duration")
    assert cd.expired;          ok("CountdownTimer.expired == True after firing")
    assert cd.remaining == 0.0; ok("CountdownTimer.remaining == 0.0 after expiry")

    # ── CountdownTimer cancel ─────────────────────────────────────────
    fired2 = []
    cd2 = CountdownTimer(duration=5.0,
                         on_expire=lambda: fired2.append(1),
                         name="test-cancel")
    cd2.start()
    cd2.cancel()
    time.sleep(0.05)
    if not fired2:
        ok("CountdownTimer.cancel() prevents callback")
    else:
        fail("CountdownTimer fired after cancel()")

    # ── WatchdogTimer fires on inactivity ─────────────────────────────
    wd_fired = []
    wd = WatchdogTimer(timeout=0.2,
                       on_timeout=lambda: wd_fired.append(1),
                       name="test-wd")
    wd.start()
    time.sleep(0.55)
    wd.stop()
    if wd_fired:
        ok(f"WatchdogTimer fired after inactivity (fired {len(wd_fired)}x)")
    else:
        fail("WatchdogTimer did not fire")

    # ── WatchdogTimer pet() resets clock ─────────────────────────────
    wd2_fired = []
    wd2 = WatchdogTimer(timeout=0.3,
                        on_timeout=lambda: wd2_fired.append(1),
                        name="test-wd-pet")
    wd2.start()
    for _ in range(5):
        time.sleep(0.1)
        wd2.pet()
    wd2.stop()
    if not wd2_fired:
        ok("WatchdogTimer.pet() successfully resets inactivity clock")
    else:
        fail("WatchdogTimer fired despite petting", f"fired {len(wd2_fired)}x")

    # ── StopWatch ─────────────────────────────────────────────────────
    sw = StopWatch()
    sw.start()
    time.sleep(0.05)
    t1 = sw.lap("step1")
    time.sleep(0.05)
    t2 = sw.lap("step2")
    if 0.02 <= t1 <= 0.20 and t2 > t1:
        ok(f"StopWatch laps correct  (t1={t1*1000:.0f}ms  t2={t2*1000:.0f}ms)")
    else:
        fail("StopWatch lap times unexpected", f"t1={t1:.3f}s t2={t2:.3f}s")


# ══════════════════════════════════════════════════════════════════════
# LANG DETECT
# ══════════════════════════════════════════════════════════════════════

def test_lang_detect():
    section("brain/lang_detect.py")

    from brain.lang_detect import detect_language

    cases = [
        # (text,                           expected_lang)
        ("hello how are you",              "english"),
        ("who are you",                    "english"),
        ("what is your name",              "english"),
        ("tell me a joke",                 "english"),
        ("kaise ho",                       "hindi"),
        ("tum kaun ho",                    "hindi"),
        ("kya haal hain",                  "hindi"),
        ("theek hai shukriya",             "hindi"),
        ("kasa aahe",                      "marathi"),
        ("tumhi kon aahat",                "marathi"),
        ("bara aahe",                      "marathi"),
        ("khup chan aahe mi",              "marathi"),
    ]

    for text, expected in cases:
        got = detect_language(text)
        if got == expected:
            ok(f"detect_language({text!r}) → '{got}'")
        else:
            fail(f"detect_language({text!r})", f"expected '{expected}' got '{got}'")


# ══════════════════════════════════════════════════════════════════════
# PERSONALITY
# ══════════════════════════════════════════════════════════════════════

def test_personality():
    section("brain/personality.py")

    from brain.personality import PersonalityManager

    p = PersonalityManager()

    # Generic greeting
    g = p.get_greeting()
    if isinstance(g, str) and len(g) > 5:
        ok(f"get_greeting() → '{g}'")
    else:
        fail("get_greeting() returned bad value", repr(g))

    # Named greeting
    g2 = p.get_greeting(name="Arjun")
    if "Arjun" in g2:
        ok(f"get_greeting(name='Arjun') → '{g2}'")
    else:
        fail("Named greeting missing name", g2)

    # Memory greeting — first visit
    mg1 = p.memory_greeting("Priya", last_topic="", visit_count=1)
    if isinstance(mg1, str) and len(mg1) > 5:
        ok(f"memory_greeting visit_count=1 → '{mg1}'")
    else:
        fail("memory_greeting visit_count=1 bad output", repr(mg1))

    # Memory greeting — returning with topic
    mg2 = p.memory_greeting("Rahul", last_topic="robotics project", visit_count=3)
    if "Rahul" in mg2:
        ok(f"memory_greeting returning visitor → '{mg2}'")
    else:
        fail("memory_greeting missing name for returning visitor", mg2)

    # Joke rotation (should not repeat first 3)
    jokes = [p.get_joke() for _ in range(3)]
    ok(f"get_joke() × 3 rotates: '{jokes[0][:30]}...'")

    # Battery response includes level
    battery = p.battery_response(72)
    if "72" in battery:
        ok(f"battery_response(72) → '{battery}'")
    else:
        fail("battery_response missing level number", battery)

    # Temperature response
    temp = p.temperature_response(65.0)
    if isinstance(temp, str) and "65" in temp:
        ok(f"temperature_response(65.0) → '{temp}'")
    else:
        fail("temperature_response bad output", repr(temp))

    # Offline
    offline = p.get_offline_response()
    ok(f"get_offline_response() → '{offline}'")

    # Compliment
    comp = p.compliment_response()
    ok(f"compliment_response() → '{comp}'")

    # Shallow ack follow-up
    followup = p.get_shallow_ack_followup()
    if isinstance(followup, str) and len(followup) > 5:
        ok(f"get_shallow_ack_followup() → '{followup}'")
    else:
        fail("get_shallow_ack_followup() bad output", repr(followup))

    # Mode switching
    for mode in ("playful", "formal", "assistant", "friendly"):
        p.set_mode(mode)
        g = p.get_greeting()
        ok(f"Mode={mode:<10} greeting → '{g}'")


# ══════════════════════════════════════════════════════════════════════
# PREDEFINED — two-pass matching + language-aware
# ══════════════════════════════════════════════════════════════════════

def test_predefined():
    section("brain/predefined.py — intent matching")

    from brain.predefined import PredefinedResponder

    pr = PredefinedResponder()

    # ── Intent correctness ────────────────────────────────────────────
    intent_cases = [
        # (text,                        expected_intent,    lang)
        ("who are you",                 "identity",         "english"),
        ("what is your name",           "identity",         "english"),
        ("hello",                       "greeting",         "english"),
        ("namaste",                     "greeting",         "english"),
        ("how are you",                 "status_self",      "english"),
        ("tell me a joke",              "joke",             "english"),
        ("what can you do",             "capability",       "english"),
        ("thank you",                   "compliment",       "english"),
        ("goodbye",                     "farewell",         "english"),
        ("wave your hand",              "gesture_wave",     "english"),
        ("do namaskar",                 "gesture_namaskar", "english"),
        ("go to sleep",                 "sleep",            "english"),
        ("what time is it",             "time_query",       "english"),
        ("fun fact",                    "fun_fact",         "english"),
        ("tum kaun ho",                 "identity",         "hindi"),
        ("kaise ho",                    "status_self",      "hindi"),
        ("dhanyawad",                   "compliment",       "hindi"),
        ("tumhi kon aahat",             "identity",         "marathi"),
        ("kasa aahe",                   "status_self",      "marathi"),
        ("ok",                          "shallow_ack",      "english"),
        ("theek hai",                   "shallow_ack",      "hindi"),
        ("bara aahe",                   "shallow_ack",      "marathi"),
    ]

    for text, expected_intent, lang in intent_cases:
        result = pr.match(text, lang=lang)
        if result and result[0] == expected_intent:
            resp_preview = str(result[1])[:35] if result[1] else "→ personality"
            ok(f"[{lang:<8}] '{text:<28}' → {result[0]:<20} '{resp_preview}'")
        else:
            got = result[0] if result else "None"
            fail(f"[{lang:<8}] '{text}'",
                 f"expected '{expected_intent}' got '{got}'")

    # ── Critical: identity must beat greeting ─────────────────────────
    section("brain/predefined.py — identity must NOT match as greeting")
    critical = [
        "who are you",
        "what are you",
        "what is your name",
        "tum kaun ho",
        "tumhi kon aahat",
    ]
    for phrase in critical:
        result = pr.match(phrase)
        if result and result[0] == "identity":
            ok(f"'{phrase}' correctly routes to identity (not greeting)")
        else:
            got = result[0] if result else "None"
            fail(f"'{phrase}' routed to '{got}' instead of identity")

    # ── Language response tagging ─────────────────────────────────────
    section("brain/predefined.py — language-tagged responses")

    lang_cases = [
        ("who are you", "english", ["I am V2", "My name is V2"]),
        ("who are you", "hindi",   ["Main hoon V2", "Mera naam V2"]),
        ("who are you", "marathi", ["Mi V2 aahe", "Mazha naav V2"]),
    ]
    for text, lang, expected_starts in lang_cases:
        result = pr.match(text, lang=lang)
        if result and result[1]:
            resp = result[1]
            matched = any(resp.startswith(s) for s in expected_starts)
            if matched:
                ok(f"[{lang:<8}] '{text}' → '{resp[:45]}'")
            else:
                fail(f"[{lang:<8}] '{text}' response not language-matched",
                     f"got: '{resp[:50]}'")
        else:
            fail(f"[{lang}] '{text}' returned None response unexpectedly")


# ══════════════════════════════════════════════════════════════════════
# ENGAGE MANAGER
# ══════════════════════════════════════════════════════════════════════

def test_engage():
    section("brain/engage.py — shallow ack & engagement score")

    from brain.engage import EngageManager

    em = EngageManager()
    em.reset_session()

    # Shallow ack detection
    result = em.process("ok", "shallow_ack")
    if result.is_shallow:
        ok(f"'ok' detected as shallow_ack  score={result.engagement_score}")
    else:
        fail("'ok' not detected as shallow")

    # Second shallow ack should trigger follow-up or topic
    result2 = em.process("yeah", "shallow_ack")
    if result2.should_follow_up or result2.should_inject_topic:
        ok(f"2nd shallow ack → follow_up={result2.should_follow_up} "
           f"topic={result2.should_inject_topic}")
    else:
        fail("2nd shallow ack did not trigger follow-up or topic")

    # Rich response resets streak and boosts score
    em.reset_session()
    em.process("ok", "shallow_ack")
    rich = em.process(
        "I am working on a drone project with GPS navigation", "capability"
    )
    if not rich.is_shallow and rich.engagement_score > 5:
        ok(f"Rich response boosts score → {rich.engagement_score}")
    else:
        fail("Rich response did not boost engagement score",
             f"score={rich.engagement_score} shallow={rich.is_shallow}")

    # Silence tick — no action before threshold
    em.reset_session()
    em.on_user_spoke()
    action = em.on_silence_tick()
    if not action.exit_interact and not action.speak:
        ok("Silence tick: no action before threshold")
    else:
        fail("Silence tick fired too early")

    # Person memory round-trip
    section("brain/engage.py — person memory")
    em2 = EngageManager()
    memory = em2.record_visit("TestPerson")
    if memory.get("visit_count", 0) >= 1:
        ok(f"record_visit('TestPerson') → visit_count={memory['visit_count']}")
    else:
        fail("record_visit did not increment visit_count")

    loaded = em2.load_person_memory("TestPerson")
    if loaded.get("visit_count", 0) >= 1:
        ok(f"load_person_memory() → visit_count={loaded['visit_count']}")
    else:
        fail("load_person_memory returned empty or wrong data")


# ══════════════════════════════════════════════════════════════════════
# INTENT ROUTER — full pipeline
# ══════════════════════════════════════════════════════════════════════

def test_intent_router():
    section("brain/intent_router.py — full routing pipeline")

    from brain.intent_router import IntentRouter

    router = IntentRouter(personality_mode="friendly")

    cases = [
        # (text,                         exp_source,    exp_intent,        exp_lang)
        ("hello",                        "personality", "greeting",        "english"),
        ("who are you",                  "predefined",  "identity",        "english"),
        ("how are you",                  "predefined",  "status_self",     "english"),
        ("tell me a joke",               "personality", "joke",            "english"),
        ("thank you",                    "personality", "compliment",      "english"),
        ("goodbye",                      "personality", "farewell",        "english"),
        ("what time is it",              "personality", "time_query",      "english"),
        ("what day is today",            "personality", "date_query",      "english"),
        ("wave your hand",               "predefined",  "gesture_wave",    "english"),
        ("fun fact",                     "predefined",  "fun_fact",        "english"),
        ("xkjhaksjdhaksjdhzxcv",        "fallback",    "unknown",         "english"),
        ("tum kaun ho",                  "predefined",  "identity",        "hindi"),
        ("kaise ho",                     "predefined",  "status_self",     "hindi"),
        ("tumhi kon aahat",              "predefined",  "identity",        "marathi"),
        ("kasa aahe",                    "predefined",  "status_self",     "marathi"),
        ("ok",                           "personality", "shallow_ack",     "english"),
        ("theek hai",                    "personality", "shallow_ack",     "hindi"),
    ]

    for text, exp_source, exp_intent, exp_lang in cases:
        result = router.route(text)

        source_ok  = result.source  == exp_source
        intent_ok  = result.intent  == exp_intent
        lang_ok    = result.lang    == exp_lang
        has_resp   = isinstance(result.response, str) and len(result.response) > 3
        has_emotion = isinstance(result.emotion, str) and len(result.emotion) > 0

        if source_ok and intent_ok and lang_ok and has_resp and has_emotion:
            ok(f"[{exp_lang:<8}] '{text:<30}' "
               f"source={result.source:<12} "
               f"intent={result.intent:<18} "
               f"emotion={result.emotion}")
        else:
            issues = []
            if not source_ok:  issues.append(f"source={result.source!r} (want {exp_source!r})")
            if not intent_ok:  issues.append(f"intent={result.intent!r} (want {exp_intent!r})")
            if not lang_ok:    issues.append(f"lang={result.lang!r} (want {exp_lang!r})")
            if not has_resp:   issues.append(f"empty response: {result.response!r}")
            if not has_emotion:issues.append("missing emotion")
            fail(f"'{text}'", " | ".join(issues))

    # gesture_hint populated
    section("brain/intent_router.py — gesture hints")
    gesture_cases = [
        ("hello",          "greet"),
        ("who are you",    "explain"),
        ("tell me a joke", "explain"),
        ("ok",             "thinking"),
        ("xyzblahblah",    "thinking"),
    ]
    for text, exp_gesture in gesture_cases:
        result = router.route(text)
        if result.gesture_hint == exp_gesture:
            ok(f"'{text}' → gesture_hint='{result.gesture_hint}'")
        else:
            fail(f"'{text}' gesture_hint",
                 f"expected '{exp_gesture}' got '{result.gesture_hint}'")


# ══════════════════════════════════════════════════════════════════════
# INTERACTIVE CHAT
# ══════════════════════════════════════════════════════════════════════

def interactive_chat():
    print(f"\n{CYAN}{'═' * 62}{RESET}")
    print(f"{CYAN}  V2 Robot — Interactive Brain Test{RESET}")
    print(f"{CYAN}  Speak in English, Hindi, or Marathi.{RESET}")
    print(f"{CYAN}  Type 'quit' to exit.{RESET}")
    print(f"{CYAN}{'═' * 62}{RESET}\n")

    from brain.intent_router import IntentRouter
    from brain.lang_detect   import detect_language

    router = IntentRouter(personality_mode="friendly")

    while True:
        try:
            text = input(f"{YELLOW}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            break

        lang   = detect_language(text)
        result = router.route(text)

        print(f"{GREEN}Robot:{RESET} {result.response}")
        print(
            f"       {CYAN}[intent={result.intent} | "
            f"source={result.source} | "
            f"lang={lang} | "
            f"emotion={result.emotion} | "
            f"gesture={result.gesture_hint}]{RESET}\n"
        )


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Enable ANSI on Windows
    if sys.platform == "win32":
        os.system("color")

    if "--chat" in sys.argv:
        interactive_chat()
        sys.exit(0)

    print(f"\n{CYAN}{'═' * 62}{RESET}")
    print(f"{CYAN}{BOLD}  V2 Robot — Brain Layer Test Suite{RESET}")
    print(f"{CYAN}{'═' * 62}{RESET}")

    test_helpers()
    test_timers()
    test_lang_detect()
    test_personality()
    test_predefined()
    test_engage()
    test_intent_router()

    print(f"\n{CYAN}{'═' * 62}{RESET}")
    total = _pass + _fail
    if _fail == 0:
        print(f"{GREEN}{BOLD}  ALL {total} TESTS PASSED ✓{RESET}")
    else:
        print(f"  {GREEN}{_pass} passed{RESET}  |  {RED}{_fail} failed{RESET}  "
              f"(total {total})")
    print(f"{CYAN}{'═' * 62}{RESET}\n")

    sys.exit(0 if _fail == 0 else 1)


# """
# test_brain.py
# =============
# Windows-compatible terminal test for:
#   brain/intent_router.py
#   brain/predefined.py
#   brain/personality.py
#   emotion/emotion_manager.py
#   emotion/emotion_rules.py
#   emotion/expression_map.py
#   behavior/plugins/  (greeting, explain, thinking, fallback)
#   utils/timer.py
#   utils/helper.py

# NO hardware, NO Jetson, NO LLM needed.

# Run:
#     python test_brain.py           # automated test suite
#     python test_brain.py --chat    # interactive chat mode (type inputs)

# Automated tests verify:
#   ✓ Every predefined keyword returns correct intent
#   ✓ Every emotion rule maps to a valid expression package
#   ✓ Personality phrases are non-empty strings
#   ✓ Intent router returns RouteResult for all inputs
#   ✓ Timer utilities work correctly
#   ✓ Helper utilities work correctly
# """

# import sys
# import os
# import time

# # Add project root to path so imports work from any directory
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# from utils.logger import get_logger
# from utils.timer import CountdownTimer, WatchdogTimer, StopWatch
# from utils.helper import clamp, lerp, elapsed_since, load_json, save_json
# from brain.predefined import PredefinedResponder
# from brain.personality import PersonalityManager
# from brain.intent_router import IntentRouter
# from emotion.emotion_manager import EmotionManager
# from emotion.emotion_rules import KEYWORD_RULES, INTENT_EMOTION
# from emotion.expression_map import EXPRESSION_MAP, get_expression

# logger = get_logger(__name__)

# # ── Colour helpers (Windows-compatible) ──────────────────────────────
# GREEN  = "\033[32m"
# RED    = "\033[31m"
# YELLOW = "\033[33m"
# CYAN   = "\033[36m"
# RESET  = "\033[0m"

# _pass = 0
# _fail = 0

# def ok(label):
#     global _pass
#     _pass += 1
#     print(f"  {GREEN}✓{RESET} {label}")

# def fail(label, reason=""):
#     global _fail
#     _fail += 1
#     print(f"  {RED}✗{RESET} {label}  {RED}{reason}{RESET}")

# def section(title):
#     print(f"\n{CYAN}{'─'*60}{RESET}")
#     print(f"{CYAN}  {title}{RESET}")
#     print(f"{CYAN}{'─'*60}{RESET}")


# # ══════════════════════════════════════════════════════════════════════
# # TEST SUITES
# # ══════════════════════════════════════════════════════════════════════

# def test_helpers():
#     section("utils/helper.py")

#     # clamp
#     assert clamp(150, 0, 100) == 100; ok("clamp(150, 0, 100) == 100")
#     assert clamp(-5,  0, 100) == 0;   ok("clamp(-5, 0, 100) == 0")
#     assert clamp(50,  0, 100) == 50;  ok("clamp(50, 0, 100) == 50")

#     # lerp
#     assert abs(lerp(0, 10, 0.5) - 5.0) < 1e-9; ok("lerp(0,10,0.5) == 5.0")
#     assert lerp(0, 10, 0.0) == 0.0;  ok("lerp t=0 → a")
#     assert lerp(0, 10, 1.0) == 10.0; ok("lerp t=1 → b")

#     # elapsed_since
#     import time as _time
#     snap = _time.monotonic()
#     _time.sleep(0.05)
#     e = elapsed_since(snap)
#     if 0.03 <= e <= 0.15:
#         ok(f"elapsed_since() ≈ 0.05s  (got {e:.3f}s)")
#     else:
#         fail("elapsed_since() out of range", f"got {e:.3f}s")

#     # load_json / save_json round-trip
#     import tempfile, os as _os
#     tmp = _os.path.join(tempfile.gettempdir(), "robot_test_helper.json")
#     data = {"robot": "V2", "version": 1}
#     assert save_json(tmp, data);       ok("save_json() returned True")
#     loaded = load_json(tmp)
#     assert loaded == data;             ok("load_json() round-trip matches")
#     missing = load_json("/nonexistent/path.json", default={"x": 1})
#     assert missing == {"x": 1};       ok("load_json() returns default on missing file")


# def test_timers():
#     section("utils/timer.py")

#     # CountdownTimer — fires callback, sets .expired
#     fired = []
#     cd = CountdownTimer(duration=0.15, on_expire=lambda: fired.append(1), name="test-cd")
#     cd.start()
#     assert cd.running;            ok("CountdownTimer.running == True after start()")
#     assert cd.remaining > 0;      ok("CountdownTimer.remaining > 0")
#     time.sleep(0.35)
#     if fired:
#         ok("CountdownTimer fired on_expire callback")
#     else:
#         fail("CountdownTimer did not fire")
#     assert cd.expired;            ok("CountdownTimer.expired == True after firing")
#     assert cd.remaining == 0.0;   ok("CountdownTimer.remaining == 0.0 after expiry")

#     # CountdownTimer — cancel before firing
#     fired2 = []
#     cd2 = CountdownTimer(duration=5.0, on_expire=lambda: fired2.append(1), name="test-cancel")
#     cd2.start()
#     cd2.cancel()
#     time.sleep(0.05)
#     if not fired2:
#         ok("CountdownTimer.cancel() prevents callback")
#     else:
#         fail("CountdownTimer fired after cancel()")

#     # WatchdogTimer — fires when not pet
#     wd_fired = []
#     wd = WatchdogTimer(timeout=0.2, on_timeout=lambda: wd_fired.append(1), name="test-wd")
#     wd.start()
#     time.sleep(0.45)
#     wd.stop()
#     if wd_fired:
#         ok(f"WatchdogTimer fired after inactivity  (fired {len(wd_fired)}x)")
#     else:
#         fail("WatchdogTimer did not fire")

#     # WatchdogTimer — pet() resets clock
#     wd2_fired = []
#     wd2 = WatchdogTimer(timeout=0.3, on_timeout=lambda: wd2_fired.append(1), name="test-wd-pet")
#     wd2.start()
#     for _ in range(4):
#         time.sleep(0.1)
#         wd2.pet()
#     wd2.stop()
#     if not wd2_fired:
#         ok("WatchdogTimer pet() successfully resets inactivity clock")
#     else:
#         fail("WatchdogTimer fired despite petting", f"fired {len(wd2_fired)}x")

#     # StopWatch
#     sw = StopWatch()
#     sw.start()
#     time.sleep(0.05)
#     t1 = sw.lap("step1")
#     time.sleep(0.05)
#     t2 = sw.lap("step2")
#     if 0.03 <= t1 <= 0.15 and t2 > t1:
#         ok(f"StopWatch laps correct  (t1={t1*1000:.0f}ms  t2={t2*1000:.0f}ms)")
#     else:
#         fail("StopWatch lap times unexpected", f"t1={t1:.3f} t2={t2:.3f}")


# def test_personality():
#     section("brain/personality.py")

#     p = PersonalityManager()

#     g = p.get_greeting()
#     if isinstance(g, str) and len(g) > 5:
#         ok(f"get_greeting() → '{g}'")
#     else:
#         fail("get_greeting() returned bad value")

#     g2 = p.get_greeting(name="Alice")
#     if "Alice" in g2:
#         ok(f"get_greeting(name='Alice') contains name → '{g2}'")
#     else:
#         fail("Named greeting missing name", g2)

#     joke = p.get_joke()
#     ok(f"get_joke() → '{joke}'")

#     offline = p.get_offline_response()
#     ok(f"get_offline_response() → '{offline}'")

#     battery = p.battery_response(72)
#     if "72" in battery:
#         ok(f"battery_response(72) → '{battery}'")
#     else:
#         fail("battery_response missing number", battery)

#     temp = p.temperature_response(65.0)
#     ok(f"temperature_response(65) → '{temp}'")

#     # Mode switching
#     p.set_mode("playful")
#     g3 = p.get_greeting()
#     ok(f"Mode=playful greeting → '{g3}'")

#     p.set_mode("formal")
#     g4 = p.get_greeting()
#     ok(f"Mode=formal greeting → '{g4}'")


# def test_predefined():
#     section("brain/predefined.py")

#     pr = PredefinedResponder()

#     test_cases = [
#         ("hello",                "greeting"),
#         ("tell me a joke",       "joke"),
#         ("who are you",          "identity"),
#         ("what can you do",      "capability"),
#         ("thank you",            "compliment"),
#         ("how are you",          "status_self"),
#         ("say goodbye",          "farewell"),    # "bye" substring matches
#         ("wave your hand",       "gesture_wave"),
#         ("go to sleep",          "sleep"),
#         ("what time is it",      "time_query"),
#     ]

#     for text, expected_intent in test_cases:
#         result = pr.match(text)
#         if expected_intent is None:
#             if result is None:
#                 ok(f"No match for '{text}' ✓")
#             else:
#                 fail(f"Unexpected match for '{text}'", str(result))
#         else:
#             if result and result[0] == expected_intent:
#                 ok(f"'{text}' → intent='{result[0]}'  "
#                    f"response='{str(result[1])[:40]}'")
#             else:
#                 got = result[0] if result else "None"
#                 fail(f"'{text}' expected '{expected_intent}' got '{got}'")


# def test_emotion():
#     section("emotion/emotion_manager.py")

#     em = EmotionManager()

#     # From intent
#     intents_to_test = [
#         ("greeting",    "happy"),
#         ("joke",        "playful"),
#         ("explain",     "thinking"),
#         ("unknown",     "confused"),
#         ("farewell",    "happy"),
#     ]
#     for intent, expected_emotion in intents_to_test:
#         pkg = em.from_intent(intent)
#         if em.current_emotion == expected_emotion:
#             ok(f"from_intent('{intent}') → emotion='{em.current_emotion}'")
#         else:
#             fail(f"from_intent('{intent}'): "
#                  f"expected '{expected_emotion}' got '{em.current_emotion}'")

#     # From text
#     text_cases = [
#         ("Can you explain black holes?", "thinking"),
#         ("Tell me a joke",               "playful"),
#         ("Hello there",                  "happy"),
#         ("What is the weather?",         "thinking"),  # "what is" matches thinking rule first
#     ]
#     for text, expected in text_cases:
#         em.from_text(text)
#         if em.current_emotion == expected:
#             ok(f"from_text('{text}') → '{em.current_emotion}'")
#         else:
#             fail(f"from_text('{text}'): "
#                  f"expected '{expected}' got '{em.current_emotion}'")

#     # Expression package completeness
#     section("emotion/expression_map.py — all emotions have complete packages")
#     required_keys = {"gesture", "servo_speed", "led", "tts_style",
#                      "pause_before", "pause_after"}
#     for emotion, pkg in EXPRESSION_MAP.items():
#         missing = required_keys - set(pkg.keys())
#         if not missing:
#             ok(f"emotion '{emotion}' package complete")
#         else:
#             fail(f"emotion '{emotion}' missing keys", str(missing))


# def test_intent_router():
#     section("brain/intent_router.py")

#     router = IntentRouter(enable_llm=False, enable_internet=False,
#                           personality_mode="friendly")

#     test_inputs = [
#         ("hello",                    "predefined", "greeting"),
#         ("who are you",              "predefined", "identity"),
#         ("tell me a joke",           "predefined", "joke"),
#         ("what time is it",          "dynamic",    "time_query"),
#         ("what day is today",        "dynamic",    "date_query"),
#         ("xkjhaksjdhaksjdhaksdj",   "fallback",   "unknown"),
#         ("goodbye",                  "predefined", "farewell"),
#         ("how are you doing today",  "predefined", "status_self"),
#         ("wave your hand",           "predefined", "gesture_wave"),
#     ]

#     for text, expected_source, expected_intent in test_inputs:
#         result = router.route(text)
#         source_ok  = result.source  == expected_source
#         intent_ok  = result.intent  == expected_intent
#         has_resp   = isinstance(result.response, str) and len(result.response) > 0
#         has_emotion = result.emotion in EXPRESSION_MAP

#         if source_ok and intent_ok and has_resp and has_emotion:
#             ok(f"'{text[:30]:<30}' → "
#                f"source={result.source:<12} "
#                f"intent={result.intent:<15} "
#                f"emotion={result.emotion:<10} "
#                f"gesture={result.gesture}")
#         else:
#             issues = []
#             if not source_ok:
#                 issues.append(f"source={result.source} (expected {expected_source})")
#             if not intent_ok:
#                 issues.append(f"intent={result.intent} (expected {expected_intent})")
#             if not has_resp:
#                 issues.append("empty response")
#             if not has_emotion:
#                 issues.append(f"unknown emotion '{result.emotion}'")
#             fail(f"'{text}'", "  ".join(issues))


# def test_behavior_plugins():
#     section("behavior/plugins/ — execution without hardware")

#     from brain.intent_router import RouteResult

#     # Mock result
#     result = RouteResult(
#         intent="greeting",
#         response="Hello! Welcome.",
#         source="predefined",
#         emotion="happy",
#         gesture="greet",
#         tts_style="normal",
#         pause_before=0.0,
#         pause_after=0.2,
#     )

#     import behavior.plugins.greeting as greeting_plugin
#     import behavior.plugins.explain  as explain_plugin
#     import behavior.plugins.thinking as thinking_plugin
#     import behavior.plugins.fallback as fallback_plugin

#     try:
#         greeting_plugin.execute(result, motion=None, tts=None)
#         ok("greeting plugin executed (motion=stub, tts=stub)")
#     except Exception as e:
#         fail("greeting plugin crashed", str(e))

#     result.intent  = "explain"
#     result.gesture = "explain"
#     try:
#         explain_plugin.execute(result, motion=None, tts=None)
#         ok("explain plugin executed")
#     except Exception as e:
#         fail("explain plugin crashed", str(e))

#     result.intent  = "thinking"
#     result.gesture = "thinking"
#     try:
#         thinking_plugin.execute(result, motion=None, tts=None)
#         ok("thinking plugin executed")
#     except Exception as e:
#         fail("thinking plugin crashed", str(e))

#     result.intent  = "unknown"
#     result.source  = "fallback"
#     result.gesture = None
#     try:
#         fallback_plugin.execute(result, motion=None, tts=None)
#         ok("fallback plugin executed")
#     except Exception as e:
#         fail("fallback plugin crashed", str(e))

#     time.sleep(0.2)   # let threads finish


# # ══════════════════════════════════════════════════════════════════════
# # INTERACTIVE CHAT MODE
# # ══════════════════════════════════════════════════════════════════════

# def interactive_chat():
#     print(f"\n{CYAN}{'═'*60}{RESET}")
#     print(f"{CYAN}  V2 Robot — Interactive Brain Test{RESET}")
#     print(f"{CYAN}  Type anything. 'quit' to exit.{RESET}")
#     print(f"{CYAN}{'═'*60}{RESET}\n")

#     router = IntentRouter(
#         enable_llm=False,
#         enable_internet=False,
#         personality_mode="friendly"
#     )

#     while True:
#         try:
#             text = input(f"{YELLOW}You:{RESET} ").strip()
#         except (EOFError, KeyboardInterrupt):
#             print("\nExiting chat.")
#             break

#         if text.lower() in ("quit", "exit", "q"):
#             break
#         if not text:
#             continue

#         result = router.route(text)

#         print(f"{GREEN}Robot:{RESET} {result.response}")
#         print(f"       {CYAN}[intent={result.intent} | "
#               f"source={result.source} | "
#               f"emotion={result.emotion} | "
#               f"gesture={result.gesture}]{RESET}\n")


# # ══════════════════════════════════════════════════════════════════════
# # MAIN
# # ══════════════════════════════════════════════════════════════════════

# if __name__ == "__main__":

#     if "--chat" in sys.argv:
#         interactive_chat()
#         sys.exit(0)

#     print(f"\n{CYAN}{'═'*60}{RESET}")
#     print(f"{CYAN}  V2 Robot — Brain Layer Test Suite{RESET}")
#     print(f"{CYAN}{'═'*60}{RESET}")

#     test_helpers()
#     test_timers()
#     test_personality()
#     test_predefined()
#     test_emotion()
#     test_intent_router()
#     test_behavior_plugins()

#     print(f"\n{CYAN}{'═'*60}{RESET}")
#     total = _pass + _fail
#     if _fail == 0:
#         print(f"{GREEN}  ALL {total} TESTS PASSED{RESET}")
#     else:
#         print(f"{GREEN}  {_pass} passed{RESET}  {RED}{_fail} failed{RESET}  "
#               f"of {total} total")
#     print(f"{CYAN}{'═'*60}{RESET}\n")

#     sys.exit(0 if _fail == 0 else 1)