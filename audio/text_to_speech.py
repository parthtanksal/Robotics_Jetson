"""
audio/text_to_speech.py
=======================
Multilingual Text-to-Speech engine for the V2 Premium Robot.

Architecture (as per design discussion)
----------------------------------------
  English              → Kokoro-82M       (fastest, highest English quality)
  Hindi / Marathi      → Indic Parler-TTS (native Indic quality + emotion tags)
  Offline / fallback   → Piper TTS        (always-resident, sub-200ms, no GPU)
  Cloud fallback       → Edge TTS         (best naturalness when internet available)

Integration points
------------------
  - lang_detect.py   supplies the `lang` argument ("english" | "hindi" | "marathi")
  - expression_map.py supplies `tts_style` ("normal"|"slow"|"fast"|"soft"|"excited")
  - emotion_manager.py maps intents → tts_style before calling speak()
  - behavior_manager.py calls speak() after gesture is triggered
  - controller.py calls warmup() during boot (step 2, after MotionExecutor)

DOZE mode
---------
  In DOZE state only Piper is used — Kokoro and Parler are suspended to free
  GPU memory for InsightFace + camera. Call set_doze(True/False) from
  behavior_manager when transitioning DOZE ↔ WAKE.

Usage
-----
    from audio.text_to_speech import TextToSpeech
    tts = TextToSpeech(config)
    tts.warmup()                                    # call once at boot
    tts.speak("Hello!", lang="english")
    tts.speak("नमस्ते!", lang="hindi", tts_style="excited")
    tts.speak("नमस्कार!", lang="marathi", tts_style="soft")
    tts.set_doze(True)                              # DOZE: Piper only
    tts.speak("Wake up phrase", lang="english")     # uses Piper
    tts.set_doze(False)                             # back to full engines
"""

import os
import io
import time
import threading
import tempfile
import subprocess
import numpy as np
import sounddevice as sd
import soundfile as sf

from utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# TTS style → Indic Parler-TTS prompt mapping
# Maps expression_map.py tts_style values to natural-language prompt prefixes
# that Parler-TTS understands.
# ---------------------------------------------------------------------------
_PARLER_STYLE_PROMPTS = {
    "normal":   "A clear, friendly voice speaks at a natural pace.",
    "slow":     "A calm, measured voice speaks slowly and clearly.",
    "fast":     "An energetic voice speaks quickly and clearly.",
    "soft":     "A gentle, soft voice speaks warmly and quietly.",
    "excited":  "An enthusiastic, expressive voice speaks with energy and joy.",
}

# Kokoro language/voice codes
_KOKORO_VOICE_EN = "af_heart"       # warm female English voice (top-rated)
_KOKORO_VOICE_HI = "hf_alpha"       # Hindi voice pack (if available)

# Indic Parler model identifier on HuggingFace
_PARLER_MODEL_ID = "ai4bharat/indic-parler-tts"

# Piper model paths (relative to project root — edit in config.py)
_PIPER_MODEL_EN = "data/tts_models/piper/en_US-lessac-medium.onnx"
_PIPER_MODEL_HI = "data/tts_models/piper/hi_IN-google-medium.onnx"


# ---------------------------------------------------------------------------

class TextToSpeech:
    """
    Multilingual TTS dispatcher.

    Call order:
        tts = TextToSpeech(config)
        tts.warmup()          ← at boot, blocks until models are loaded
        tts.speak(...)        ← non-blocking by default (threaded)
    """

    def __init__(self, config=None):
        self._config = config or {}
        self._doze   = False
        self._lock   = threading.Lock()
        self._speak_thread: threading.Thread | None = None

        # Engine instances — populated by warmup()
        self._kokoro   = None
        self._parler   = None
        self._piper_en = None
        self._piper_hi = None

        # Feature flags — can disable engines via config
        self._use_kokoro = self._config.get("TTS_USE_KOKORO", True)
        self._use_parler = self._config.get("TTS_USE_PARLER", True)
        self._use_piper  = self._config.get("TTS_USE_PIPER",  True)
        self._use_edge   = self._config.get("TTS_USE_EDGE",   True)

        self._sample_rate = self._config.get("AUDIO_SAMPLE_RATE", 22050)
        self._output_device = self._config.get("AUDIO_OUTPUT_DEVICE", None)

        log.info("TextToSpeech: initialised (engines load on warmup())")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def warmup(self):
        """
        Load all TTS models once at boot.
        Call from controller.py during subsystem init.
        Blocks until all models are ready.
        """
        log.info("TTS warmup: loading engines...")
        t0 = time.time()

        if self._use_kokoro:
            self._load_kokoro()

        if self._use_parler:
            self._load_parler()

        if self._use_piper:
            self._load_piper()

        # Silent warm-up inference — avoids first-call latency spike
        self._silent_warmup()

        log.info(f"TTS warmup: complete in {time.time() - t0:.1f}s")

    def speak(self, text: str, lang: str = "english",
              tts_style: str = "normal", blocking: bool = False):
        """
        Speak `text` using the appropriate engine for `lang`.

        Args:
            text       : The text to speak.
            lang       : "english" | "hindi" | "marathi"
            tts_style  : "normal" | "slow" | "fast" | "soft" | "excited"
                         (from expression_map.py → passed by behavior_manager)
            blocking   : If True, wait for speech to finish before returning.
                         Default False (non-blocking, background thread).
        """
        if not text or not text.strip():
            return

        if blocking:
            self._speak_impl(text, lang, tts_style)
        else:
            # Cancel any currently playing speech
            self._stop_current()
            self._speak_thread = threading.Thread(
                target=self._speak_impl,
                args=(text, lang, tts_style),
                daemon=True
            )
            self._speak_thread.start()

    def stop(self):
        """Interrupt any currently playing speech immediately."""
        self._stop_current()

    def set_doze(self, active: bool):
        """
        Switch DOZE mode on/off.
        In DOZE: only Piper is used (tiny, CPU-resident, instant).
        Called by behavior_manager on DOZE ↔ WAKE transitions.
        """
        self._doze = active
        state = "DOZE (Piper only)" if active else "NORMAL (full engines)"
        log.info(f"TTS: mode → {state}")

    def is_speaking(self) -> bool:
        """Returns True if a speak() call is currently in progress."""
        return (self._speak_thread is not None and
                self._speak_thread.is_alive())

    def shutdown(self):
        """Release all resources. Called by controller.py on stop()."""
        self._stop_current()
        log.info("TTS: shutdown complete")

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _speak_impl(self, text: str, lang: str, tts_style: str):
        """Core dispatch — runs in background thread."""
        with self._lock:
            try:
                t0 = time.time()

                if self._doze:
                    # DOZE mode — always use Piper for instant response
                    audio = self._synth_piper(text, lang)
                    engine_used = "piper(doze)"

                elif lang == "english":
                    audio, engine_used = self._synth_english(text, tts_style)

                elif lang in ("hindi", "marathi"):
                    audio, engine_used = self._synth_indic(text, lang, tts_style)

                else:
                    # Unknown language — fall back to English Kokoro
                    log.warning(f"TTS: unknown lang='{lang}', falling back to English")
                    audio, engine_used = self._synth_english(text, tts_style)

                if audio is not None:
                    latency = (time.time() - t0) * 1000
                    log.info(f"TTS [{engine_used}] lang={lang} style={tts_style} "
                             f"latency={latency:.0f}ms len={len(text)}chars")
                    self._play_audio(audio)
                else:
                    log.error("TTS: all engines failed, no audio produced")

            except Exception as e:
                log.error(f"TTS speak error: {e}", exc_info=True)

    def _synth_english(self, text: str, tts_style: str):
        """English path: Kokoro → Piper → Edge TTS."""
        if self._kokoro and self._use_kokoro:
            try:
                audio = self._synth_kokoro(text, tts_style)
                if audio is not None:
                    return audio, "kokoro"
            except Exception as e:
                log.warning(f"TTS Kokoro failed: {e} — trying Piper")

        if self._use_piper and self._piper_en:
            try:
                audio = self._synth_piper(text, "english")
                if audio is not None:
                    return audio, "piper"
            except Exception as e:
                log.warning(f"TTS Piper(EN) failed: {e} — trying Edge TTS")

        if self._use_edge:
            try:
                audio = self._synth_edge(text, "en-IN-NeerjaNeural")
                if audio is not None:
                    return audio, "edge_tts"
            except Exception as e:
                log.warning(f"TTS Edge TTS failed: {e}")

        return None, "none"

    def _synth_indic(self, text: str, lang: str, tts_style: str):
        """Hindi/Marathi path: Indic Parler → Piper(HI) → Edge TTS."""
        if self._parler and self._use_parler:
            try:
                audio = self._synth_parler(text, lang, tts_style)
                if audio is not None:
                    return audio, "indic_parler"
            except Exception as e:
                log.warning(f"TTS Parler failed: {e} — trying Piper")

        # Piper has Hindi model; use it for Marathi too (best offline fallback)
        if self._use_piper and self._piper_hi:
            try:
                audio = self._synth_piper(text, "hindi")
                if audio is not None:
                    return audio, "piper_hi"
            except Exception as e:
                log.warning(f"TTS Piper(HI) failed: {e} — trying Edge TTS")

        if self._use_edge:
            voice = ("hi-IN-SwaraNeural" if lang == "hindi"
                     else "mr-IN-AarohiNeural")
            try:
                audio = self._synth_edge(text, voice)
                if audio is not None:
                    return audio, "edge_tts"
            except Exception as e:
                log.warning(f"TTS Edge TTS({lang}) failed: {e}")

        return None, "none"

    # ------------------------------------------------------------------
    # Engine: Kokoro-82M
    # ------------------------------------------------------------------

    def _load_kokoro(self):
        try:
            from kokoro import KPipeline
            self._kokoro = KPipeline(lang_code="a")   # "a" = American English
            log.info("TTS: Kokoro-82M loaded")
        except ImportError:
            log.warning("TTS: kokoro not installed — pip install kokoro")
        except Exception as e:
            log.error(f"TTS: Kokoro load error: {e}")

    def _synth_kokoro(self, text: str, tts_style: str) -> np.ndarray | None:
        """
        Synthesise with Kokoro.
        Speed is mapped from tts_style:
            normal=1.0, slow=0.8, fast=1.2, soft=0.9, excited=1.15
        """
        speed_map = {
            "normal": 1.0, "slow": 0.8, "fast": 1.2,
            "soft": 0.9, "excited": 1.15
        }
        speed = speed_map.get(tts_style, 1.0)

        generator = self._kokoro(
            text,
            voice=_KOKORO_VOICE_EN,
            speed=speed,
            split_pattern=r"\n+"
        )
        chunks = []
        for _, _, audio_chunk in generator:
            chunks.append(audio_chunk)

        if not chunks:
            return None

        audio = np.concatenate(chunks)
        return audio.astype(np.float32)

    # ------------------------------------------------------------------
    # Engine: Indic Parler-TTS
    # ------------------------------------------------------------------

    def _load_parler(self):
        try:
            import torch
            from parler_tts import ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer

            device = "cuda" if self._has_cuda() else "cpu"
            dtype  = self._torch_dtype()

            log.info(f"TTS: loading Indic Parler-TTS on {device} ({dtype})...")
            self._parler = {
                "model": ParlerTTSForConditionalGeneration.from_pretrained(
                    _PARLER_MODEL_ID,
                    torch_dtype=dtype
                ).to(device),
                "tokenizer": AutoTokenizer.from_pretrained(_PARLER_MODEL_ID),
                "device": device,
            }
            log.info("TTS: Indic Parler-TTS loaded")
        except ImportError:
            log.warning("TTS: parler_tts not installed — "
                        "pip install git+https://github.com/huggingface/parler-tts")
        except Exception as e:
            log.error(f"TTS: Parler load error: {e}")

    def _synth_parler(self, text: str, lang: str,
                      tts_style: str) -> np.ndarray | None:
        """
        Synthesise with Indic Parler-TTS.
        The `description` prompt encodes emotion + voice character.
        """
        import torch

        style_prompt = _PARLER_STYLE_PROMPTS.get(tts_style,
                                                   _PARLER_STYLE_PROMPTS["normal"])
        # Add language-specific voice character
        lang_hint = {
            "hindi":   "The speaker has a clear Indian Hindi accent.",
            "marathi": "The speaker has a clear Marathi accent.",
        }.get(lang, "")

        description = f"{style_prompt} {lang_hint}".strip()

        model     = self._parler["model"]
        tokenizer = self._parler["tokenizer"]
        device    = self._parler["device"]

        input_ids = tokenizer(
            description, return_tensors="pt"
        ).input_ids.to(device)

        prompt_ids = tokenizer(
            text, return_tensors="pt"
        ).input_ids.to(device)

        with torch.no_grad():
            generation = model.generate(
                input_ids=input_ids,
                prompt_input_ids=prompt_ids
            )

        audio = generation.cpu().numpy().squeeze().astype(np.float32)
        # Normalise to [-1, 1]
        peak = np.abs(audio).max()
        if peak > 0:
            audio /= peak
        return audio

    # ------------------------------------------------------------------
    # Engine: Piper TTS (offline fallback + DOZE mode)
    # ------------------------------------------------------------------

    def _load_piper(self):
        """
        Piper runs as a subprocess (most reliable on Jetson arm64).
        Just verify the model files exist.
        """
        en_path = self._config.get("PIPER_MODEL_EN", _PIPER_MODEL_EN)
        hi_path = self._config.get("PIPER_MODEL_HI", _PIPER_MODEL_HI)

        if os.path.exists(en_path):
            self._piper_en = en_path
            log.info(f"TTS: Piper EN model found: {en_path}")
        else:
            log.warning(f"TTS: Piper EN model not found at {en_path}")

        if os.path.exists(hi_path):
            self._piper_hi = hi_path
            log.info(f"TTS: Piper HI model found: {hi_path}")
        else:
            log.warning(f"TTS: Piper HI model not found at {hi_path}")

    def _synth_piper(self, text: str, lang: str) -> np.ndarray | None:
        """
        Synthesise via Piper subprocess.
        Piper binary must be on PATH: pip install piper-tts
        """
        model = self._piper_en if lang == "english" else (
            self._piper_hi or self._piper_en
        )
        if not model:
            log.warning("TTS: no Piper model available")
            return None

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            cmd = [
                "piper",
                "--model", model,
                "--output_file", tmp_path,
            ]
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=10
            )
            if proc.returncode != 0:
                log.warning(f"TTS: Piper returned {proc.returncode}: "
                            f"{proc.stderr.decode()}")
                return None

            audio, sr = sf.read(tmp_path, dtype="float32")
            if sr != self._sample_rate:
                audio = self._resample(audio, sr, self._sample_rate)
            return audio

        except FileNotFoundError:
            log.warning("TTS: piper binary not found — install piper-tts")
            return None
        except subprocess.TimeoutExpired:
            log.warning("TTS: Piper subprocess timed out")
            return None
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # ------------------------------------------------------------------
    # Engine: Edge TTS (cloud fallback, online only)
    # ------------------------------------------------------------------

    def _synth_edge(self, text: str, voice: str) -> np.ndarray | None:
        """
        Synthesise via Microsoft Edge TTS (requires internet).
        Voices:
          English : en-IN-NeerjaNeural  (Indian English accent)
          Hindi   : hi-IN-SwaraNeural
          Marathi : mr-IN-AarohiNeural
        """
        try:
            import asyncio
            import edge_tts

            async def _run():
                communicate = edge_tts.Communicate(text, voice)
                buf = io.BytesIO()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        buf.write(chunk["data"])
                buf.seek(0)
                return buf

            buf = asyncio.run(_run())
            audio, sr = sf.read(buf, dtype="float32")
            if sr != self._sample_rate:
                audio = self._resample(audio, sr, self._sample_rate)
            return audio

        except ImportError:
            log.warning("TTS: edge-tts not installed — pip install edge-tts")
            return None
        except Exception as e:
            log.warning(f"TTS: Edge TTS error: {e}")
            return None

    # ------------------------------------------------------------------
    # Audio playback
    # ------------------------------------------------------------------

    def _play_audio(self, audio: np.ndarray):
        """Play numpy audio array through the configured output device."""
        try:
            if audio.ndim == 1:
                audio = audio.reshape(-1, 1)
            sd.play(audio, samplerate=self._sample_rate,
                    device=self._output_device, blocking=True)
            sd.wait()
        except Exception as e:
            log.error(f"TTS: audio playback error: {e}")

    def _stop_current(self):
        """Stop any in-progress playback."""
        try:
            sd.stop()
        except Exception:
            pass
        if self._speak_thread and self._speak_thread.is_alive():
            self._speak_thread.join(timeout=0.5)

    # ------------------------------------------------------------------
    # Silent warm-up — eliminates first-call latency spike
    # ------------------------------------------------------------------

    def _silent_warmup(self):
        """Run a silent inference on each engine to warm the GPU kernels."""
        log.info("TTS: running silent warm-up inference...")
        silence = np.zeros(512, dtype=np.float32)

        if self._kokoro:
            try:
                self._synth_kokoro("Warming up.", "normal")
                log.debug("TTS: Kokoro warmed up")
            except Exception as e:
                log.warning(f"TTS: Kokoro warm-up failed: {e}")

        if self._parler:
            try:
                self._synth_parler("वार्म अप।", "hindi", "normal")
                log.debug("TTS: Parler warmed up")
            except Exception as e:
                log.warning(f"TTS: Parler warm-up failed: {e}")

        log.info("TTS: warm-up complete")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    @staticmethod
    def _torch_dtype():
        try:
            import torch
            return torch.float16 if torch.cuda.is_available() else torch.float32
        except ImportError:
            return None

    @staticmethod
    def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        """Simple linear resample — use librosa if installed for better quality."""
        try:
            import librosa
            return librosa.resample(audio, orig_sr=src_sr, target_sr=dst_sr)
        except ImportError:
            ratio = dst_sr / src_sr
            n_samples = int(len(audio) * ratio)
            return np.interp(
                np.linspace(0, len(audio), n_samples),
                np.arange(len(audio)),
                audio
            ).astype(np.float32)