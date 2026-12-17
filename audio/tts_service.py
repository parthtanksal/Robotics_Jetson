"""
audio/tts_service.py
====================

Mithi Tiny text-to-speech for ROBO  (English / Hindi / Marathi + 8 more).

    tts = TextToSpeech()
    tts.load()                                   # once, at start-up
    tts.speak("Hello! How can I help?", lang="en")   # blocks until finished

How it works
------------
* run.py in models/mithi-tiny carries the whole model code inside itself, so
  it is loaded straight from that file (nothing to pip install).
* The reply is split into sentences.  A background thread synthesises them
  one by one while the calling thread plays them, so the first sentence is
  heard long before the last one is generated (same idea as stream_test.py).
* speak() returns only when the sound has finished playing, plus a short
  tail so the room echo dies away.  The microphone should stay closed until
  then.

Settings (all optional, read from config.py):
    MITHI_DIR, MITHI_VOICE, MITHI_GAP_SECONDS, MITHI_START_BUFFER,
    TTS_TAIL_SECONDS, SPEAKER_DEVICE_INDEX
"""

from __future__ import annotations

import importlib.util
import os
import queue
import re
import sys
import threading
import time
from math import gcd
from typing import Callable, List, Optional

import numpy as np
from scipy import signal

try:
    import config
except ImportError:          # allows importing this file on its own
    config = None


def _cfg(name: str, default):
    return getattr(config, name, default) if config is not None else default


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SENTENCE_SPLIT = re.compile(r"(?<=[.!?।॥])\s+")
EMOJI_AND_SYMBOLS = re.compile(
    "[\U00010000-\U0010ffff\u2600-\u27bf\u2b00-\u2bff\ufe0f]"
)
MARKDOWN = re.compile(r"[*_#`~>|]+")

# Spoken when something goes wrong, per language.
SORRY = {
    "en": "Sorry, I could not answer that right now.",
    "hi": "माफ़ कीजिए, अभी मैं इसका जवाब नहीं दे पा रहा हूँ।",
    "mr": "माफ करा, मला आत्ता याचे उत्तर देता येत नाही.",
}


class TextToSpeech:

    def __init__(
        self,
        voice: Optional[str] = None,
        model_dir: Optional[str] = None,
        device: Optional[str] = None,
        output_device=None,
    ) -> None:

        self.model_dir = model_dir or _cfg(
            "MITHI_DIR", os.path.join(ROOT, "models", "mithi-tiny")
        )
        self.voice = voice or _cfg("MITHI_VOICE", "satvik")
        self.device = device
        self.output_device = (
            output_device
            if output_device is not None
            else _cfg("SPEAKER_DEVICE_INDEX", None)
        )

        self.gap_seconds = float(_cfg("MITHI_GAP_SECONDS", 0.15))
        self.start_buffer = max(1, int(_cfg("MITHI_START_BUFFER", 2)))
        self.tail_seconds = float(_cfg("TTS_TAIL_SECONDS", 0.3))

        self.tts = None
        self.sample_rate = 24000
        self._out_config = None          # (sample_rate, channels) that worked

    # ========================================================
    # LOADING
    # ========================================================

    def load(self) -> None:

        if self.tts is not None:
            return

        run_py = os.path.join(self.model_dir, "run.py")

        if not os.path.exists(run_py):
            raise FileNotFoundError(
                f"Mithi model not found: {run_py}\n"
                "Set MITHI_DIR in config.py to the mithi-tiny folder."
            )

        print(f"[TTS] Loading Mithi from {self.model_dir} ...")
        started = time.time()

        # Load run.py by path (its folder name has a hyphen, so it cannot be
        # imported as a normal package).  It finds its weights next to itself.
        spec = importlib.util.spec_from_file_location("mithi_run", run_py)
        module = importlib.util.module_from_spec(spec)
        sys.modules["mithi_run"] = module
        spec.loader.exec_module(module)

        self.sample_rate = int(module.SR)

        import torch

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tts = module.Mithi(self.model_dir, device=device)

        voices = list(self.tts.voices)
        if self.voice not in voices:
            print(f"[TTS] Voice '{self.voice}' not found, using '{voices[0]}'.")
            self.voice = voices[0]

        print(f"[TTS] Mithi loaded on {device} in {time.time() - started:.1f}s "
              f"(voice: {self.voice})")

        self._warm_up()

    def _warm_up(self) -> None:
        """One tiny synthesis so the first real sentence is not slow."""
        try:
            started = time.time()
            self.tts.synth_sentence("Hello.", "en", self.voice, seed=0)
            print(f"[TTS] Warm-up done in {time.time() - started:.1f}s")
        except Exception as error:
            print(f"[TTS] Warm-up failed: {error}")

    # ========================================================
    # TEXT PREPARATION
    # ========================================================

    @staticmethod
    def clean(text: str) -> str:
        """Remove markdown, emoji and extra spaces an LLM may add."""
        text = EMOJI_AND_SYMBOLS.sub("", text or "")
        text = MARKDOWN.sub("", text)
        return " ".join(text.split())

    def pieces(self, text: str, lang: str) -> List[str]:
        """Sentences, with over-long ones split further by Mithi itself."""
        out: List[str] = []

        for sentence in SENTENCE_SPLIT.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            try:
                out.extend(p for p in self.tts.split(sentence, lang) if p.strip())
            except Exception:
                out.append(sentence)

        return out

    def _language(self, lang: str) -> str:
        lang = (lang or "en").lower()
        return lang if lang in self.tts.LANGS else "en"

    # ========================================================
    # OUTPUT DEVICE
    # ========================================================

    def _open_output(self):
        """
        Open the speaker.  Tries Mithi's native 24 kHz first; some USB audio
        devices (the ReSpeaker Lite runs at 16 kHz) only accept their own
        rate, in which case audio is resampled.  Returns (stream, rate, ch).
        """
        import sounddevice as sd

        attempts = []

        if self._out_config:
            attempts.append(self._out_config)

        attempts += [(self.sample_rate, 1), (self.sample_rate, 2)]

        try:
            info = sd.query_devices(self.output_device, "output")
            native = int(info["default_samplerate"])
            attempts += [(native, 1), (native, 2)]
        except Exception:
            pass

        errors = []
        tried = set()

        for rate, channels in attempts:

            if (rate, channels) in tried:
                continue
            tried.add((rate, channels))

            try:
                stream = sd.OutputStream(
                    samplerate=rate,
                    channels=channels,
                    dtype="float32",
                    device=self.output_device,
                )
                stream.start()
                self._out_config = (rate, channels)
                return stream, rate, channels
            except Exception as error:
                errors.append(f"{rate} Hz x{channels}: {str(error)[:80]}")

        raise RuntimeError(
            "Could not open the speaker "
            f"(device={self.output_device!r}): " + "; ".join(errors)
        )

    def _to_device(self, audio: np.ndarray, rate: int, channels: int) -> np.ndarray:
        if rate != self.sample_rate:
            g = gcd(rate, self.sample_rate)
            audio = signal.resample_poly(audio, rate // g, self.sample_rate // g)
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
        if channels == 1:
            return audio.reshape(-1, 1)
        return np.repeat(audio.reshape(-1, 1), channels, axis=1)

    # ========================================================
    # SPEAK
    # ========================================================

    def speak(
        self,
        text: str,
        lang: str = "en",
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """
        Say `text` and block until it has been played.

        Returns True if everything was spoken, False if it was interrupted
        (should_stop) or nothing could be spoken.
        """

        self.load()

        text = self.clean(text)

        if not text:
            return False

        lang = self._language(lang)
        pieces = self.pieces(text, lang)

        if not pieces:
            return False

        cancel = threading.Event()
        audio_q: queue.Queue = queue.Queue()
        DONE = object()

        def producer() -> None:
            try:
                for index, piece in enumerate(pieces, 1):
                    if cancel.is_set():
                        break
                    started = time.perf_counter()
                    try:
                        audio = self.tts.synth_sentence(
                            piece, lang, self.voice, seed=0
                        )
                    except Exception as error:
                        print(f"[TTS] Could not synthesise piece {index}: {error}")
                        continue
                    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                    print(
                        f"[TTS] piece {index}/{len(pieces)} ready: "
                        f"{len(audio) / self.sample_rate:.1f}s of audio "
                        f"in {time.perf_counter() - started:.2f}s"
                    )
                    audio_q.put(audio)
            finally:
                audio_q.put(DONE)

        thread = threading.Thread(target=producer, name="ROBO-TTS", daemon=True)
        thread.start()

        spoken = True
        stream = None

        def stopped() -> bool:
            return should_stop is not None and should_stop()

        try:
            ready: List[np.ndarray] = []
            finished = False

            # Wait for a small head start so playback does not stutter.
            while len(ready) < self.start_buffer and not finished:
                if stopped():
                    return False
                try:
                    item = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is DONE:
                    finished = True
                else:
                    ready.append(item)

            if not ready:
                return False

            stream, rate, channels = self._open_output()

            gap = np.zeros(int(self.gap_seconds * self.sample_rate), np.float32)
            chunk = int(0.1 * rate)
            first = True

            while ready or not finished:

                if ready:
                    audio = ready.pop(0)
                else:
                    try:
                        item = audio_q.get(timeout=0.1)
                    except queue.Empty:
                        if stopped():
                            spoken = False
                            break
                        continue
                    if item is DONE:
                        finished = True
                        continue
                    audio = item

                if not first and len(gap):
                    audio = np.concatenate([gap, audio])
                first = False

                data = self._to_device(audio, rate, channels)

                for start in range(0, len(data), chunk):
                    if stopped():
                        spoken = False
                        break
                    stream.write(data[start:start + chunk])

                if not spoken:
                    break

        except Exception as error:
            print(f"[TTS] Playback problem: {error}")
            spoken = False

        finally:
            cancel.set()
            if stream is not None:
                try:
                    stream.stop()      # waits for queued audio to finish
                    stream.close()
                except Exception:
                    pass

        thread.join(timeout=5.0)

        # Let the speaker tail and room echo die away before the mic opens.
        if spoken and self.tail_seconds > 0:
            end = time.monotonic() + self.tail_seconds
            while time.monotonic() < end and not stopped():
                time.sleep(0.02)

        return spoken


if __name__ == "__main__":

    # python -m audio.tts_service "text to say" [en|hi|mr]
    words = sys.argv[1] if len(sys.argv) > 1 else "Hello! I am Kyro, your college assistant."
    language = sys.argv[2] if len(sys.argv) > 2 else "en"

    speaker = TextToSpeech()
    speaker.load()
    speaker.speak(words, language)
