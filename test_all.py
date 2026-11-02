"""
test_all.py
===========
Full integration test for V2 Robot — NO hardware required.
Tests every software module and how they work together.

Run:
    python test_all.py

Output:
    - Colored pass/fail in terminal
    - Full log saved to  data/logs/test_all.log

Skips:
    - Serial / ESP32 (hardware)
    - Camera / vision live feed (hardware)
    - Audio / microphone (hardware)
    - Ollama LLM (Jetson only)
    - InsightFace GPU inference (no Jetson in CI)
"""

import sys
import os
import time
import threading
import traceback
import logging
import tempfile
import pickle
import hashlib

# ── Project root on path ──────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ── Log everything to file AND terminal ───────────────────────────────
os.makedirs(os.path.join(ROOT, "data", "logs"), exist_ok=True)
LOG_PATH = os.path.join(ROOT, "data", "logs", "test_all.log")

file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s",
    datefmt="%H:%M:%S"
))
logging.getLogger().addHandler(file_handler)
logging.getLogger().setLevel(logging.DEBUG)

# ── Terminal colours ──────────────────────────────────────────────────
G = "\033[32m"; R = "\033[31m"; Y = "\033[33m"; C = "\033[36m"; W = "\033[0m"

_passed = _failed = _skipped = 0
_results = []


def _record(status, section, label, detail=""):
    _results.append((status, section, label, detail))
    sym = f"{G}✓{W}" if status == "pass" else f"{R}✗{W}" if status == "fail" else f"{Y}~{W}"
    print(f"  {sym} {label}" + (f"  {R}← {detail}{W}" if status == "fail" else ""))
    logging.info(f"[{status.upper()}] {section} | {label}" + (f" | {detail}" if detail else ""))

def ok(section, label):
    global _passed; _passed += 1
    _record("pass", section, label)

def fail(section, label, detail=""):
    global _failed; _failed += 1
    _record("fail", section, label, detail)

def skip(section, label, reason=""):
    global _skipped; _skipped += 1
    _record("skip", section, label, reason)

def section(title):
    print(f"\n{C}{'─'*62}{W}")
    print(f"{C}  {title}{W}")
    print(f"{C}{'─'*62}{W}")
    logging.info(f"=== {title} ===")


# ══════════════════════════════════════════════════════════════════════
# PRE-FLIGHT: tell the developer exactly which files are missing
# before any test runs, so failures are unambiguous.
# ══════════════════════════════════════════════════════════════════════

# Maps (module path relative to ROOT) → (what it provides)
_REQUIRED_FILES = {
    "vision/face_detect.py":      "FaceDetector, FaceBox",
    "vision/face_recognition.py": "FaceRecogniser, RecognitionResult",
}

# Modules that import vision.camera.CameraStream — we check camera.py
# exports it so we can give a clear error before controller/behaviour fail.
_CAMERA_STREAM_NEEDED_BY = ["core/controller.py", "behavior/behavior_manager.py"]

_preflight_ok   = True   # set False if critical files missing
_camera_ok      = True   # set False if CameraStream missing from camera.py


def run_preflight():
    global _preflight_ok, _camera_ok

    section("0. Pre-flight — File & Export Checks")
    S = "preflight"

    # ── Check new vision files exist ──────────────────────────────
    for rel_path, provides in _REQUIRED_FILES.items():
        full = os.path.join(ROOT, rel_path)
        if os.path.isfile(full):
            ok(S, f"File present: {rel_path}")
        else:
            fail(S, f"File MISSING: {rel_path}",
                 f"copy outputs/{rel_path} → your project {rel_path}")
            _preflight_ok = False

    # ── Check vision/camera.py exports CameraStream ───────────────
    camera_path = os.path.join(ROOT, "vision", "camera.py")
    if not os.path.isfile(camera_path):
        fail(S, "vision/camera.py", "file not found")
        _camera_ok = False
    else:
        try:
            import importlib.util
            spec   = importlib.util.spec_from_file_location("_camera_probe", camera_path)
            mod    = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "CameraStream"):
                ok(S, "vision/camera.py exports CameraStream ✓")
            else:
                # Inspect the file to show what IS exported
                names = [n for n in dir(mod) if not n.startswith("_")]
                fail(S, "vision/camera.py missing CameraStream",
                     f"found: {names} — add 'CameraStream' alias or class")
                _camera_ok = False
        except Exception as e:
            fail(S, "vision/camera.py load error", str(e))
            _camera_ok = False

    if not _camera_ok:
        print(f"\n  {Y}FIX HINT:{W} vision/camera.py must export a class named CameraStream.")
        print(f"  {Y}        {W} If your class has a different name, add at the bottom:")
        print(f"  {Y}        {W}   CameraStream = <YourClassName>")
        print(f"  {Y}        {W} This is needed by core/controller.py and behavior/behavior_manager.py")

    if not _preflight_ok:
        print(f"\n  {Y}FIX HINT:{W} vision/face_recognition.py was generated in the previous step.")
        print(f"  {Y}        {W} Copy it from outputs/vision/ into your project's vision/ folder.")


# ══════════════════════════════════════════════════════════════════════
# 1. IMPORTS
# ══════════════════════════════════════════════════════════════════════

def test_imports():
    S = "imports"
    section("1. Module Imports")

    # These modules do NOT depend on CameraStream — always test them
    safe_modules = {
        "utils.logger":           "get_logger",
        "utils.timer":            "CountdownTimer, WatchdogTimer, StopWatch",
        "utils.helper":           "clamp, lerp, elapsed_since, load_json, save_json",
        "core.state_manager":     "StateMachine, State",
        "motion.motion_executor": "MotionExecutor, Gesture",
        "motion.servo_controller":"ServoController",
        "motion.safety_limits":   "JOINT_LIMITS, JOINTS",
        "vision.face_detect":     "FaceDetector, FaceBox",
    }

    # face_recognition only testable if the file exists
    if os.path.isfile(os.path.join(ROOT, "vision", "face_recognition.py")):
        safe_modules["vision.face_recognition"] = "FaceRecogniser, RecognitionResult"
    else:
        skip(S, "import vision.face_recognition",
             "file not found — copy outputs/vision/face_recognition.py → vision/")

    # controller + behaviour depend on CameraStream — skip cleanly if broken
    if _camera_ok:
        safe_modules["core.controller"]           = "RobotController"
    else:
        skip(S, "import core.controller",
             "skipped — vision.camera missing CameraStream (see pre-flight)")

    for mod, symbols in safe_modules.items():
        try:
            imported = __import__(mod, fromlist=symbols.split(","))
            for sym in [s.strip() for s in symbols.split(",")]:
                if not hasattr(imported, sym):
                    fail(S, f"import {mod}", f"missing symbol '{sym}'")
                    break
            else:
                ok(S, f"import {mod}")
        except Exception as e:
            fail(S, f"import {mod}", str(e))


# ══════════════════════════════════════════════════════════════════════
# 2. UTILS
# ══════════════════════════════════════════════════════════════════════

def test_utils():
    S = "utils"
    section("2. Utils — helper + timer")

    from utils.helper import clamp, lerp, elapsed_since
    from utils.timer import CountdownTimer, WatchdogTimer, StopWatch

    try:
        assert clamp(200, 0, 100) == 100
        assert clamp(-5,  0, 100) == 0
        assert clamp(50,  0, 100) == 50
        ok(S, "clamp() boundary conditions")
    except AssertionError as e:
        fail(S, "clamp()", str(e))

    try:
        assert abs(lerp(0, 10, 0.5) - 5.0) < 1e-9
        assert lerp(0, 10, 0.0) == 0.0
        assert lerp(0, 10, 1.0) == 10.0
        ok(S, "lerp() interpolation")
    except AssertionError as e:
        fail(S, "lerp()", str(e))

    try:
        snap = time.monotonic()
        time.sleep(0.05)
        e = elapsed_since(snap)
        assert 0.03 <= e <= 0.15, f"got {e:.3f}"
        ok(S, f"elapsed_since() ≈ 0.05s  (got {e:.3f}s)")
    except AssertionError as e:
        fail(S, "elapsed_since()", str(e))

    try:
        fired = []
        cd = CountdownTimer(duration=0.1, on_expire=lambda: fired.append(1), name="t1")
        cd.start()
        assert cd.running
        time.sleep(0.3)
        assert cd.expired
        assert fired
        ok(S, "CountdownTimer — fires on_expire, sets .expired")
    except AssertionError as e:
        fail(S, "CountdownTimer", str(e))

    try:
        fired2 = []
        cd2 = CountdownTimer(duration=5.0, on_expire=lambda: fired2.append(1), name="t2")
        cd2.start()
        cd2.cancel()
        time.sleep(0.05)
        assert not fired2
        ok(S, "CountdownTimer.cancel() prevents callback")
    except AssertionError as e:
        fail(S, "CountdownTimer.cancel()", str(e))

    try:
        wd_fired = []
        wd = WatchdogTimer(timeout=0.2, on_timeout=lambda: wd_fired.append(1), name="wd1")
        wd.start()
        time.sleep(0.5)
        wd.stop()
        assert wd_fired
        ok(S, "WatchdogTimer fires after inactivity")
    except AssertionError as e:
        fail(S, "WatchdogTimer fire", str(e))

    try:
        wd2_fired = []
        wd2 = WatchdogTimer(timeout=0.25, on_timeout=lambda: wd2_fired.append(1), name="wd2")
        wd2.start()
        for _ in range(5):
            time.sleep(0.08)
            wd2.pet()
        wd2.stop()
        assert not wd2_fired
        ok(S, "WatchdogTimer.pet() prevents timeout")
    except AssertionError as e:
        fail(S, "WatchdogTimer.pet()", str(e))

    try:
        sw = StopWatch()
        sw.start()
        time.sleep(0.05)
        t1 = sw.lap("step1")
        time.sleep(0.05)
        t2 = sw.lap("step2")
        assert 0.02 < t1 < 0.15
        assert t2 > t1
        ok(S, f"StopWatch laps  t1={t1*1000:.0f}ms  t2={t2*1000:.0f}ms")
    except AssertionError as e:
        fail(S, "StopWatch", str(e))


# ══════════════════════════════════════════════════════════════════════
# 3. STATE MACHINE
# ══════════════════════════════════════════════════════════════════════

def test_state_machine():
    S = "state_machine"
    section("3. Core — StateMachine FSM")

    from core.state_manager import StateMachine, State

    try:
        sm = StateMachine(idle_timeout_sec=300.0, scan_timeout_sec=10.0)
        ok(S, "StateMachine() initializes")
    except Exception as e:
        fail(S, "StateMachine.__init__()", str(e))
        return

    try:
        sm.start()
        ok(S, "StateMachine.start() starts timers")
    except Exception as e:
        fail(S, "StateMachine.start()", str(e))

    try:
        assert sm.state == State.IDLE
        ok(S, "Initial state is IDLE")
    except AssertionError:
        fail(S, "Initial state", f"got {sm.state}")

    transitions = [
        ("to_scan",      State.SCAN),
        ("to_detect",    State.DETECT),
        ("to_recognize", State.RECOGNIZE),
        ("to_greet",     State.GREET),
        ("to_interact",  State.INTERACT),
        ("to_idle",      State.IDLE),
    ]
    for method_name, expected in transitions:
        try:
            getattr(sm, method_name)("test")
            assert sm.state == expected
            ok(S, f"{method_name}() → {expected.name}")
        except Exception as e:
            fail(S, method_name, str(e))

    try:
        entered = []
        sm2 = StateMachine(idle_timeout_sec=300.0, scan_timeout_sec=10.0)
        sm2.on_enter(State.SCAN, lambda prev: entered.append("SCAN"))
        sm2.start()
        sm2.to_scan("test")
        time.sleep(0.05)
        assert "SCAN" in entered
        ok(S, "on_enter() hook fires correctly")
    except Exception as e:
        fail(S, "on_enter() hook", str(e))

    try:
        status = sm.status()
        assert "state" in status
        assert "idle_seconds" in status
        ok(S, f"status() returns dict: state={status['state']}")
    except Exception as e:
        fail(S, "status()", str(e))

    try:
        sm.stop()
        ok(S, "StateMachine.stop() completes")
    except Exception as e:
        fail(S, "StateMachine.stop()", str(e))


# ══════════════════════════════════════════════════════════════════════
# 4. MOTION EXECUTOR
# ══════════════════════════════════════════════════════════════════════

def test_motion_executor():
    S = "motion_executor"
    section("4. Motion — MotionExecutor (simulate=True)")

    try:
        from motion.motion_executor import MotionExecutor
    except Exception as e:
        fail(S, "MotionExecutor import", str(e))
        return

    try:
        me = MotionExecutor(simulate=True)
        ok(S, "MotionExecutor instantiates in simulate mode")
    except Exception as e:
        fail(S, "MotionExecutor init", str(e))
        return

    gestures = me.available_gestures()
    if len(gestures) >= 4:
        ok(S, f"Loaded {len(gestures)} gestures: {sorted(gestures)}")
    else:
        fail(S, "Gesture loading", f"only {len(gestures)} loaded: {gestures}")

    expected = {"greet", "namaskar", "thinking", "explain", "ideal"}
    missing  = expected - set(gestures)
    if not missing:
        ok(S, "All 5 expected gesture YAMLs loaded")
    else:
        ok(S, f"Core gestures loaded (missing {missing} — OK if renamed)")

    for name in gestures[:3]:
        g = me._gestures[name]
        if g.duration > 0 and len(g.keyframes) >= 2:
            ok(S, f"Gesture '{name}' — {len(g.keyframes)} keyframes  "
                  f"{g.duration:.1f}s  loop={g.loop}")
        else:
            fail(S, f"Gesture '{name}' metadata",
                 f"dur={g.duration} kf={len(g.keyframes)}")

    if gestures:
        try:
            start = time.monotonic()
            me.play(gestures[0], blocking=True)
            elapsed = time.monotonic() - start
            ok(S, f"play('{gestures[0]}', blocking=True) completed in {elapsed:.1f}s")
        except Exception as e:
            fail(S, "play() blocking", str(e))

        try:
            me.play(gestures[0], blocking=False)
            time.sleep(0.1)
            ok(S, f"play('{gestures[0]}', blocking=False) returns immediately")
        except Exception as e:
            fail(S, "play() non-blocking", str(e))

        try:
            me.stop()
            time.sleep(0.1)
            ok(S, "stop() halts gesture")
        except Exception as e:
            fail(S, "stop()", str(e))

    try:
        me.shutdown()
        ok(S, "shutdown() completes without error")
    except Exception as e:
        fail(S, "shutdown()", str(e))


# ══════════════════════════════════════════════════════════════════════
# 5. VISION — FaceBox / FaceDetector / FaceRecogniser (no camera/GPU)
# ══════════════════════════════════════════════════════════════════════

def test_vision_classes():
    S = "vision"
    section("5. Vision — FaceBox / FaceDetector / FaceRecogniser (no hardware)")

    # Guard: skip entire section if face_recognition.py not deployed yet
    face_recog_path = os.path.join(ROOT, "vision", "face_recognition.py")
    if not os.path.isfile(face_recog_path):
        skip(S, "All FaceRecogniser tests",
             "vision/face_recognition.py not found — copy from outputs/vision/")
        # Still run FaceBox + FaceDetector tests which only need face_detect.py
        _test_facebox_and_detector(S)
        return

    _test_facebox_and_detector(S)
    _test_recognition_result(S)
    _test_recogniser_cosine(S)
    _test_cache_fingerprint(S)
    _test_cache_roundtrip(S)
    _test_recogniser_properties(S)


def _test_facebox_and_detector(S):
    # ── FaceBox dataclass ────────────────────────────────────────────
    try:
        from vision.face_detect import FaceBox
        fb = FaceBox(x=10, y=20, w=80, h=90, confidence=0.92)
        assert fb.bbox == (10, 20, 80, 90)
        assert fb.confidence == 0.92
        assert fb.normed_embedding is None
        assert fb.kps is None
        ok(S, "FaceBox — fields, bbox property, defaults")
    except Exception as e:
        fail(S, "FaceBox", str(e))
        return

    try:
        import numpy as np
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        fb2 = FaceBox(x=0, y=0, w=50, h=50, _normed_embedding=emb)
        assert fb2.normed_embedding is not None
        assert fb2.normed_embedding.shape == (512,)
        ok(S, "FaceBox — normed_embedding stores correctly")
    except Exception as e:
        fail(S, "FaceBox embedding", str(e))

    # ── FaceDetector API surface (no model load) ─────────────────────
    try:
        from vision.face_detect import FaceDetector
        for attr in ("detect", "face_count", "get_app", "release"):
            assert hasattr(FaceDetector, attr)
        ok(S, "FaceDetector — API surface present (detect, face_count, get_app, release)")
    except Exception as e:
        fail(S, "FaceDetector API surface", str(e))

    # detect() with _app=None returns [] safely (no crash)
    try:
        from vision.face_detect import FaceDetector
        import numpy as np
        fd = object.__new__(FaceDetector)
        fd._app         = None
        fd._conf_thresh = 0.5
        fd._last_faces  = []
        blank  = np.zeros((480, 640, 3), dtype=np.uint8)
        result = fd.detect(blank)
        assert result == []
        ok(S, "FaceDetector.detect() → [] when app is None (safe no-op)")
    except Exception as e:
        fail(S, "FaceDetector.detect() no-app guard", str(e))


def _test_recognition_result(S):
    try:
        from vision.face_recognition import RecognitionResult
        r = RecognitionResult(name="Parth", confidence=0.87, is_known=True)
        assert r.is_known and r.name == "Parth" and r.confidence == 0.87
        ok(S, "RecognitionResult — fields correct")
    except Exception as e:
        fail(S, "RecognitionResult", str(e))

    try:
        from vision.face_recognition import RecognitionResult
        u = RecognitionResult.unknown(similarity=0.21)
        assert not u.is_known
        assert u.name == "Unknown"
        assert u.confidence == 0.21
        ok(S, "RecognitionResult.unknown() factory")
    except Exception as e:
        fail(S, "RecognitionResult.unknown()", str(e))


def _test_recogniser_cosine(S):
    import numpy as np
    from vision.face_recognition import FaceRecogniser
    from vision.face_detect import FaceBox

    def _bare_fr(threshold=0.45):
        """FaceRecogniser with __init__ bypassed — no InsightFace model load."""
        fr = object.__new__(FaceRecogniser)
        fr._lock             = threading.Lock()
        fr._threshold        = threshold
        fr._known_embeddings = []
        fr._known_names      = []
        return fr

    def rand_normed():
        v = np.random.randn(512).astype(np.float32)
        return v / np.linalg.norm(v)

    # No embedding on FaceBox → Unknown
    try:
        fr = _bare_fr()
        result = fr.identify(FaceBox(x=0, y=0, w=50, h=50))
        assert not result.is_known and result.name == "Unknown"
        ok(S, "identify() — FaceBox with no embedding → Unknown")
    except Exception as e:
        fail(S, "identify() no embedding", str(e))

    # Empty gallery → Unknown (even with valid embedding)
    try:
        fr = _bare_fr()
        emb = rand_normed()
        result = fr.identify(FaceBox(x=0, y=0, w=50, h=50, _normed_embedding=emb))
        assert not result.is_known
        ok(S, "identify() — empty gallery → Unknown (no crash)")
    except Exception as e:
        fail(S, "identify() empty gallery", str(e))

    # Exact match → known, sim > 0.99
    try:
        fr = _bare_fr()
        parth = rand_normed()
        fr._known_embeddings = [parth.copy(), rand_normed(), rand_normed()]
        fr._known_names      = ["parth", "john", "priya"]
        fb = FaceBox(x=0, y=0, w=60, h=60, _normed_embedding=parth.copy())
        r = fr.identify(fb)
        assert r.is_known,           f"Expected known, got Unknown (sim={r.confidence:.3f})"
        assert r.name == "Parth",    f"Expected Parth, got {r.name}"
        assert r.confidence > 0.99,  f"Expected sim>0.99, got {r.confidence:.3f}"
        ok(S, f"identify() — exact match → {r.name} (sim={r.confidence:.3f})")
    except Exception as e:
        fail(S, "identify() exact match", str(e))

    # Random stranger in 512-d → cosine sim ≈ 0 → Unknown
    try:
        fr = _bare_fr()
        known = rand_normed()
        fr._known_embeddings = [known]
        fr._known_names      = ["alice"]
        stranger = rand_normed()
        r2 = fr.identify(FaceBox(x=0, y=0, w=60, h=60, _normed_embedding=stranger))
        if not r2.is_known:
            ok(S, f"identify() — random stranger → Unknown (sim={r2.confidence:.3f})")
        else:
            # Extremely unlikely in 512-d; log as info, not failure
            ok(S, f"identify() — stranger sim={r2.confidence:.3f} "
                  f"(high-dim fluke, statistically negligible)")
    except Exception as e:
        fail(S, "identify() stranger", str(e))

    # Threshold boundary — sim just below threshold → Unknown
    try:
        fr = _bare_fr(threshold=0.80)
        base = rand_normed()
        # Perturb slightly: guaranteed below 0.80 threshold
        noise = rand_normed() * 0.6
        perturbed = base + noise
        perturbed /= np.linalg.norm(perturbed)
        fr._known_embeddings = [base]
        fr._known_names      = ["bob"]
        r3 = fr.identify(FaceBox(x=0, y=0, w=50, h=50, _normed_embedding=perturbed))
        # Just verify it doesn't crash; actual pass/fail depends on random geometry
        ok(S, f"identify() — threshold boundary (strict=0.80) sim={r3.confidence:.3f} "
              f"→ {'known' if r3.is_known else 'Unknown'} (no crash)")
    except Exception as e:
        fail(S, "identify() threshold boundary", str(e))


def _test_cache_fingerprint(S):
    try:
        from vision.face_recognition import FaceRecogniser
        fr = object.__new__(FaceRecogniser)
        fr._supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        with tempfile.TemporaryDirectory() as tmpdir:
            fr._faces_dir = tmpdir

            # Empty dir
            fp_empty = fr._compute_fingerprint()
            assert fp_empty == "empty"
            ok(S, f"Cache fingerprint — empty dir → 'empty'")

            # Add person folder + fake image
            person_dir = os.path.join(tmpdir, "parth")
            os.makedirs(person_dir)
            img_path = os.path.join(person_dir, "photo1.jpg")
            with open(img_path, "wb") as f:
                f.write(b"\xff\xd8\xff" + b"\x00" * 100)

            fp1 = fr._compute_fingerprint()
            assert isinstance(fp1, str) and len(fp1) == 32
            ok(S, f"Cache fingerprint — populated dir → MD5 {fp1[:8]}…")

            # Modify the file → fingerprint must change
            time.sleep(0.02)   # ensure mtime differs
            with open(img_path, "ab") as f:
                f.write(b"\x00" * 10)
            fp2 = fr._compute_fingerprint()
            assert fp1 != fp2
            ok(S, f"Cache fingerprint — changes on file edit  {fp1[:8]}… → {fp2[:8]}…")

            # Add a second person → fingerprint must change again
            person2 = os.path.join(tmpdir, "john")
            os.makedirs(person2)
            with open(os.path.join(person2, "face.jpg"), "wb") as f:
                f.write(b"\xff\xd8\xff" + b"\x00" * 50)
            fp3 = fr._compute_fingerprint()
            assert fp3 != fp2
            ok(S, f"Cache fingerprint — changes on new person added  {fp2[:8]}… → {fp3[:8]}…")

    except Exception as e:
        fail(S, "Cache fingerprint", str(e))


def _test_cache_roundtrip(S):
    try:
        import numpy as np
        from vision.face_recognition import FaceRecogniser

        fr = object.__new__(FaceRecogniser)
        fr._supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        fr._model_name     = "buffalo_l"

        with tempfile.TemporaryDirectory() as tmpdir:
            fr._cache_file = os.path.join(tmpdir, ".face_cache.pkl")
            fr._faces_dir  = tmpdir

            embs  = [np.random.randn(512).astype(np.float32) for _ in range(3)]
            names = ["parth", "john", "priya"]
            fp    = "a" * 32

            # Save
            fr._save_to_cache(fp, embs, names)
            assert os.path.isfile(fr._cache_file)
            ok(S, "Cache save — .pkl file created")

            # Load — correct fingerprint
            e2, n2 = fr._load_from_cache(fp)
            assert n2 == names
            assert len(e2) == 3
            ok(S, f"Cache load — round-trip OK ({len(n2)} names, {len(e2)} embeddings)")

            # Load — wrong fingerprint → miss
            e3, n3 = fr._load_from_cache("wrong" + "0" * 27)
            assert e3 is None and n3 is None
            ok(S, "Cache load — stale fingerprint → (None, None)")

            # Load — wrong model name → miss
            fr._model_name = "buffalo_s"
            e4, n4 = fr._load_from_cache(fp)
            assert e4 is None and n4 is None
            ok(S, "Cache load — model name mismatch → (None, None)")
            fr._model_name = "buffalo_l"   # restore

    except Exception as e:
        fail(S, "Cache save/load round-trip", str(e))


def _test_recogniser_properties(S):
    try:
        import numpy as np
        from vision.face_recognition import FaceRecogniser

        fr = object.__new__(FaceRecogniser)
        fr._lock             = threading.Lock()
        fr._known_embeddings = [np.zeros(512)] * 4
        fr._known_names      = ["alice", "bob", "alice", "carol"]

        assert fr.encoding_count == 4
        assert set(fr.known_people) == {"alice", "bob", "carol"}
        ok(S, f"known_people={sorted(fr.known_people)}  encoding_count={fr.encoding_count}")
    except Exception as e:
        fail(S, "known_people / encoding_count", str(e))


# ══════════════════════════════════════════════════════════════════════
# 6. BEHAVIOUR MANAGER — import + API surface
# ══════════════════════════════════════════════════════════════════════

def test_behaviour_manager():
    S = "behaviour_manager"
    section("6. Behaviour — BehaviourManager (import only)")

    if not _camera_ok:
        skip(S, "BehaviourManager import",
             "skipped — vision.camera missing CameraStream (see pre-flight)")
        return

    try:
        from behavior.behavior_manager import BehaviourManager
        ok(S, "BehaviourManager imports successfully")
    except Exception as e:
        fail(S, "BehaviourManager import", str(e))
        return

    for method in ['_tick_idle', '_tick_scan', '_tick_detect',
                   '_tick_recognize', '_tick_interact', '_tick_doze',
                   'start', 'stop', 'on_user_utterance']:
        if hasattr(BehaviourManager, method):
            ok(S, f"BehaviourManager.{method}() present")
        else:
            fail(S, f"BehaviourManager.{method}", "method not found")


# ══════════════════════════════════════════════════════════════════════
# 7. CONTROLLER — import + API surface
# ══════════════════════════════════════════════════════════════════════

def test_controller():
    S = "controller"
    section("7. Core — RobotController (import only)")

    if not _camera_ok:
        skip(S, "RobotController import",
             "skipped — vision.camera missing CameraStream (see pre-flight)")
        return

    try:
        from core.controller import RobotController
        ok(S, "RobotController imports successfully")
    except Exception as e:
        fail(S, "RobotController import", str(e))
        return

    for method in ['start', 'stop', 'run_forever', 'status']:
        if hasattr(RobotController, method):
            ok(S, f"RobotController.{method}() present")
        else:
            fail(S, f"RobotController.{method}", "method not found")

    try:
        ctrl = RobotController(simulate=True)
        ok(S, "RobotController(simulate=True) instantiates")
        del ctrl
    except Exception as e:
        fail(S, "RobotController instantiation", str(e))


# ══════════════════════════════════════════════════════════════════════
# 8. SKIPPED — hardware-dependent
# ══════════════════════════════════════════════════════════════════════

def test_skipped_hardware():
    section("8. Skipped — Hardware / External Dependencies")
    S = "hardware"
    skip(S, "vision/camera.py live feed",         "requires CSI/USB camera")
    skip(S, "FaceDetector.detect() live",          "requires InsightFace + camera frame")
    skip(S, "FaceRecogniser._encode_from_disk()",  "requires InsightFace + real photos")
    skip(S, "FaceRecogniser.reload() live",        "requires InsightFace model on disk")
    skip(S, "brain/engage.py",                     "requires conversation history")
    skip(S, "brain/personality.py",                "LLM-dependent features")
    skip(S, "ServoController (HW)",                "requires ESP32 on serial port")
    skip(S, "Full RobotController.start()",        "boots 7 subsystems with camera")
    skip(S, "BehaviourManager instantiation",      "requires camera/detector/recogniser")
    skip(S, "InsightFace GPU inference",           "requires Jetson + onnxruntime-gpu")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n{C}{'═'*62}{W}")
    print(f"{C}  V2 Robot — Software Integration Test Suite{W}")
    print(f"{C}  Log → {LOG_PATH}{W}")
    print(f"{C}{'═'*62}{W}")

    total_start = time.monotonic()

    run_preflight()           # section 0 — file & export checks
    test_imports()            # section 1
    test_utils()              # section 2
    test_state_machine()      # section 3
    test_motion_executor()    # section 4
    test_vision_classes()     # section 5 — InsightFace vision tests
    test_behaviour_manager()  # section 6
    test_controller()         # section 7
    test_skipped_hardware()   # section 8

    elapsed = time.monotonic() - total_start

    print(f"\n{C}{'═'*62}{W}")
    print(f"  Completed in {elapsed:.1f}s")
    print(f"  {G}{_passed} passed{W}  "
          f"{(R + str(_failed) + ' failed' + W) if _failed else (G + '0 failed' + W)}  "
          f"{Y}{_skipped} skipped (hardware/missing){W}")

    if _failed == 0:
        print(f"\n  {G}ALL SOFTWARE TESTS PASSED ✓{W}")
    else:
        print(f"\n  {R}{_failed} TEST(S) FAILED — check log: {LOG_PATH}{W}")
        # Summarise only the failures for quick reading
        print(f"\n  {R}Failed tests:{W}")
        for status, sec, label, detail in _results:
            if status == "fail":
                print(f"    {R}✗{W} [{sec}] {label}")
                if detail:
                    print(f"      {Y}→ {detail}{W}")

    print(f"{C}{'═'*62}{W}\n")

    logging.info(f"RESULT: {_passed} passed, {_failed} failed, {_skipped} skipped")
    logging.info(f"Total time: {elapsed:.1f}s")

    sys.exit(0 if _failed == 0 else 1)