"""
robot_main.py
=============

KYRO: wake word -> listen -> think -> speak, together with the eyes / face UI.

    python robot_main.py                 # voice + eyes + face recognition
    python robot_main.py --no-ui         # voice only (no camera, no window)
    python robot_main.py --fullscreen    # extra options go to ui_integration

One conversation turn
---------------------
    IDLE       waiting for "Hey Kyro"            (microphone open)
    LISTENING  catches ONE spoken question        (microphone open)
               -> the microphone is CLOSED here
    THINKING   Whisper transcribes, Ollama answers (microphone closed)
    SPEAKING   Mithi says the answer               (microphone closed)
               -> then listens for a follow-up for a few seconds,
                  or goes back to IDLE

The microphone is never open while the robot is transcribing, thinking or
speaking, so it cannot hear background noise or its own voice in that time.

Everything runs in the tts_env environment (it has the TTS packages and
everything the other modules need).
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from typing import Callable, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402

from audio.tts_service import SORRY  # noqa: E402


def _cfg(name: str, default):
    return getattr(config, name, default)


IDLE, LISTENING, THINKING, SPEAKING = "idle", "listening", "thinking", "speaking"

# language code from the speech recogniser -> name used by core.api_client
LANG_NAME = {"en": "english", "hi": "hindi", "mr": "marathi"}

# eye emotion shown in each state (names understood by ui_integration)
DEFAULT_EMOTIONS = {
    IDLE: "neutral",
    LISTENING: "curious",
    THINKING: "calm",
    SPEAKING: "happy",
}


class Robot:

    def __init__(
        self,
        wake=None,
        stt=None,
        tts=None,
        llm: Optional[Callable[[str, str], str]] = None,
        set_emotion: Optional[Callable[[str], None]] = None,
        greet_by_voice: Optional[bool] = None,
    ) -> None:

        self.wake = wake
        self.stt = stt
        self.tts = tts
        self.llm = llm
        self.set_emotion = set_emotion or (lambda emotion: None)

        self.greet_by_voice = (
            _cfg("ROBO_GREET_BY_VOICE", True)
            if greet_by_voice is None else greet_by_voice
        )
        self.greeting_text = _cfg("ROBO_GREETING", "Hello {name}!")
        self.listen_timeout = float(_cfg("STT_LISTEN_TIMEOUT", 8.0))
        self.followup_seconds = float(_cfg("CONVERSATION_FOLLOWUP_SECONDS", 6.0))
        self.emotions = {**DEFAULT_EMOTIONS, **_cfg("ROBO_EMOTIONS", {})}

        self.state = IDLE
        self._stop = threading.Event()
        self._greetings: queue.Queue = queue.Queue()

    # ========================================================
    # SET-UP
    # ========================================================

    def load(self) -> None:
        """Load every model.  Slow (Whisper + Mithi + wake word)."""

        started = time.time()

        if self.stt is None:
            from audio.speech_to_text import SpeechToTextService
            self.stt = SpeechToTextService()
        self.stt.load_model()

        if self.tts is None:
            from audio.tts_service import TextToSpeech
            self.tts = TextToSpeech()
        self.tts.load()

        if self.wake is None:
            from audio.kyro_wakeword import KyroWakeWord
            self.wake = KyroWakeWord(
                model_path=_cfg(
                    "WAKE_MODEL_PATH",
                    os.path.join(ROOT, "models", "kyro", "kyro_wakeword.onnx"),
                ),
                threshold=_cfg("WAKE_THRESHOLD", 0.5),
            )

        if self.llm is None:
            self.llm = self._default_llm()

        print(f"[ROBO] All voice models loaded in {time.time() - started:.0f}s.")

    @staticmethod
    def _default_llm() -> Callable[[str, str], str]:

        from core.api_client import ask_llm, health_check

        try:
            if health_check():
                print("[ROBO] Ollama connected.")
            else:
                print("[ROBO] WARNING: Ollama is not answering. Is it running?")
        except Exception as error:
            print(f"[ROBO] WARNING: Ollama check failed: {error}")

        def ask(text: str, lang_name: str) -> str:
            try:
                return ask_llm(text, lang=lang_name, use_cache=False)
            except TypeError:                 # older signature without use_cache
                return ask_llm(text, lang=lang_name)

        return ask

    # ========================================================
    # CONTROL
    # ========================================================

    def stop(self) -> None:
        self._stop.set()

    def on_greet(self, name: str) -> None:
        """Called (from the UI thread) when a person is recognised."""
        if self.greet_by_voice and not self._stop.is_set():
            self._greetings.put(name)

    def _interrupted(self) -> bool:
        return self._stop.is_set() or not self._greetings.empty()

    def _set_state(self, state: str) -> None:
        self.state = state
        try:
            self.set_emotion(self.emotions.get(state, "neutral"))
        except Exception:
            pass

    def _drain_greetings(self) -> None:
        while True:
            try:
                self._greetings.get_nowait()
            except queue.Empty:
                return

    # ========================================================
    # MAIN LOOP
    # ========================================================

    def run(self) -> None:

        print("[ROBO] Ready. Say 'Hey Kyro'.")

        while not self._stop.is_set():
            try:
                self._idle_step()
            except Exception as error:
                print(f"[ROBO] Error: {error!r}")
                self._set_state(IDLE)
                # avoid a tight error loop (e.g. microphone unplugged)
                self._stop.wait(1.0)

        print("[ROBO] Voice loop stopped.")

    def _idle_step(self) -> None:

        self._set_state(IDLE)

        detected = self.wake.listen(should_stop=self._interrupted)

        if self._stop.is_set():
            return

        if not detected:                       # someone was recognised
            self._say_greetings()
            return

        print("[ROBO] Wake word heard.")
        self._conversation()

    # ----------------------------------------------------------

    def _say_greetings(self) -> None:

        while not self._stop.is_set():
            try:
                name = self._greetings.get_nowait()
            except queue.Empty:
                return

            self._set_state(SPEAKING)
            self.tts.speak(
                self.greeting_text.format(name=name), "en",
                should_stop=self._stop.is_set,
            )

        self._set_state(IDLE)

    def _conversation(self) -> None:

        self._drain_greetings()                # do not greet mid-conversation
        wait = self.listen_timeout

        while not self._stop.is_set():

            # ---- listen: the mic is open only inside listen_once() ----
            self._set_state(LISTENING)
            result = self.stt.listen_once(
                wait_for_speech=wait, should_stop=self._stop.is_set
            )

            if result is None:
                print("[ROBO] Nothing heard, going back to sleep.")
                return

            # ---- the mic is closed from here until the next listen ----
            language = result.language if result.language in LANG_NAME else "en"
            print(f"[ROBO] You ({language}): {result.text}")

            self._set_state(THINKING)
            answer = self._answer(result.text, language)
            print(f"[ROBO] Kyro: {answer}")

            self._set_state(SPEAKING)
            self.tts.speak(answer, language, should_stop=self._stop.is_set)

            self._drain_greetings()

            if self.followup_seconds <= 0:
                return

            wait = self.followup_seconds       # short window for follow-ups

    def _answer(self, text: str, language: str) -> str:

        answer = None

        try:
            answer = self.llm(text, LANG_NAME[language])
        except Exception as error:
            print(f"[ROBO] LLM error: {error!r}")

        if not answer or not str(answer).strip():
            return SORRY[language]

        return str(answer).strip()


# ============================================================
# ENTRY POINT
# ============================================================

def main(argv=None) -> None:

    parser = argparse.ArgumentParser(description="KYRO robot")
    parser.add_argument("--no-ui", action="store_true",
                        help="voice only: no camera, face recognition or eyes")
    parser.add_argument("--no-greet", action="store_true",
                        help="do not greet recognised people by voice")
    args, ui_args = parser.parse_known_args(argv)

    os.chdir(ROOT)

    robot = Robot(greet_by_voice=False if args.no_greet else None)
    robot.load()                      # voice models first, then the eyes

    if args.no_ui:
        try:
            robot.run()
        except KeyboardInterrupt:
            robot.stop()
        return

    import ui_integration as ui

    robot.set_emotion = ui.eyes_set_emotion

    original_greet = ui.on_greet

    def greet(name: str) -> None:
        original_greet(name)
        robot.on_greet(name)

    ui.on_greet = greet               # ui_integration looks this up at call time

    thread = threading.Thread(target=robot.run, name="ROBO-voice", daemon=True)
    thread.start()

    try:
        ui.main(ui_args)              # pygame needs the main thread
    finally:
        robot.stop()
        thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
