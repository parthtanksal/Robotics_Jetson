# """
# audio/speech_to_text.py
# =======================

# ROBO Speech-to-Text Service  (English / Hindi / Marathi)

# Pipeline
# --------

#     Microphone (PortAudio callback thread)
#             |  512-sample blocks, never blocks on Whisper
#             v
#     Silero ONNX VAD thread  --> utterance start / end detection
#             |  complete utterances
#             v
#     ASR thread
#         1. clean-up      DC removal, 80 Hz high-pass, loudness normalisation
#         2. encode once   (the Whisper encoder runs a single time)
#         3. language ID   restricted to {en, hi, mr}
#         4. decode        language-specific Devanagari prompt, beam search
#            (Hindi vs Marathi is ambiguous -> decode both, pick the better)
#         5. quality gates no-speech, log-prob, repetition, prompt echo
#             v
#     Transcript queues

# Public API (backwards compatible)
# ---------------------------------
#     stt = SpeechToTextService()
#     stt.start()
#     text   = stt.get_transcript()   # -> str | None
#     result = stt.get_result()       # -> TranscriptResult | None (has .language)
#     stt.stop()

# Offline test on a recording:
#     python -m audio.speech_to_text --file ~/hindi_test.wav
#     python -m audio.speech_to_text --file ~/hindi_test.wav --model small
# """

# from __future__ import annotations

# import argparse
# import logging
# import math
# import os
# import queue
# import re
# import threading
# import time
# import unicodedata
# from collections import deque
# from dataclasses import dataclass, field
# from pathlib import Path
# from typing import Dict, List, Optional, Sequence, Tuple

# import numpy as np
# import onnxruntime as ort
# import torch
# import whisper
# from scipy import signal

# import config


# logger = logging.getLogger(__name__)


# def _cfg(name: str, default):
#     """Read a setting from config.py, falling back to a default."""
#     return getattr(config, name, default)


# # ============================================================
# # LANGUAGE DATA
# # ============================================================

# # Devanagari block + normal word characters.  Python's plain \w does NOT
# # match Devanagari vowel signs (matras) or the virama, so it would split
# # every Hindi/Marathi word into fragments.
# WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)
# DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
# LATIN_RE = re.compile(r"[A-Za-z]")

# # Short Devanagari prompts steer Whisper to (a) write Devanagari instead of
# # romanised Hinglish and (b) spell the college name correctly.  Override in
# # config.STT_INITIAL_PROMPTS.  Do not use a sentence visitors are likely to
# # say word-for-word.
# DEFAULT_INITIAL_PROMPTS: Dict[str, str] = {
#     "en": "Hello, I want some information about Dahanukar College, Vile Parle.",
#     "hi": "नमस्ते, मुझे डहाणूकर कॉलेज के बारे में जानकारी चाहिए।",
#     "mr": "नमस्कार, मला डहाणूकर कॉलेजबद्दल माहिती हवी आहे.",
# }

# # Words that clearly belong to one language.  Used only to break ties when
# # Whisper cannot decide between Hindi and Marathi.
# MARATHI_MARKERS = frozenset({
#     "आहे", "आहेत", "आहेस", "आहात", "नाही", "माझे", "माझा", "माझी", "माझं",
#     "तुमचे", "तुमचा", "तुमची", "तुमचं", "तुम्ही", "आम्ही", "आपण", "काय",
#     "कसे", "कसा", "कशी", "कसं", "कुठे", "कुठं", "मला", "तुला", "आणि",
#     "मी", "इथे", "तिथे", "पाहिजे", "हवे", "हवा", "हवी", "नका", "सांगा",
#     "करा", "होतं", "कोण", "आपले", "आपला", "आपली",
# })
# HINDI_MARKERS = frozenset({
#     "है", "हैं", "हूँ", "हूं", "मेरा", "मेरी", "मेरे", "आपका", "आपकी",
#     "आपके", "क्या", "कैसे", "कैसा", "कैसी", "कहाँ", "कहां", "नहीं", "और",
#     "मुझे", "मैं", "हम", "यहाँ", "यहां", "वहाँ", "वहां", "चाहिए", "बताइए",
#     "बताओ", "कौन", "था", "थी", "रहा", "रही", "करो", "करें", "में", "को",
# })

# # Typical Whisper hallucinations on noise (English only: Hindi/Marathi
# # equivalents such as "धन्यवाद" are things real visitors say).
# HALLUCINATION_PHRASES = (
#     "thanks for watching",
#     "thank you for watching",
#     "like and subscribe",
#     "please subscribe",
#     "subtitles by",
# )


# # ============================================================
# # RESULT TYPE
# # ============================================================

# @dataclass
# class TranscriptResult:
#     text: str
#     language: str                      # "en" | "hi" | "mr"
#     language_confidence: float         # restricted to the allowed set
#     avg_logprob: float
#     no_speech_prob: float
#     audio_seconds: float
#     latency_seconds: float
#     script_ok: bool = True             # Devanagari for hi/mr
#     language_probs: Dict[str, float] = field(default_factory=dict)

#     def __str__(self) -> str:
#         return self.text


# # ============================================================
# # AUDIO PRE-PROCESSING
# # ============================================================

# def preprocess_audio(
#     audio: np.ndarray,
#     sample_rate: int = 16000,
#     highpass_hz: float = 80.0,
#     target_rms: float = 0.08,
#     max_gain: float = 20.0,
#     peak_limit: float = 0.95,
# ) -> np.ndarray:
#     """
#     Make a microphone recording friendlier to Whisper.

#     * removes DC offset
#     * high-pass filter: low-frequency rumble (fans, motors, table thumps)
#       carries a lot of energy and distorts Whisper's log-mel scaling
#     * loudness normalisation: very quiet clips are boosted, very hot clips
#       are attenuated, never beyond +-peak_limit
#     """
#     x = np.asarray(audio, dtype=np.float32).reshape(-1)

#     if x.size == 0:
#         return x

#     x = x - float(np.mean(x))

#     if highpass_hz and x.size > 256:
#         sos = signal.butter(
#             4, highpass_hz, btype="highpass", fs=sample_rate, output="sos"
#         )
#         try:
#             x = signal.sosfiltfilt(sos, x)
#         except ValueError:
#             x = signal.sosfilt(sos, x)

#     rms = float(np.sqrt(np.mean(np.square(x))))
#     peak = float(np.max(np.abs(x)))

#     if rms < 1e-6 or peak < 1e-6:
#         return x.astype(np.float32)

#     gain = min(target_rms / rms, peak_limit / peak, max_gain)

#     return (x * gain).astype(np.float32)


# # ============================================================
# # SILERO ONNX VAD
# # ============================================================

# class SileroONNXVAD:
#     """
#     Direct Silero VAD ONNX Runtime implementation.

#     Input : 512 samples of 16 kHz mono float32 audio
#     Output: speech probability 0.0 - 1.0
#     """

#     SAMPLE_RATE = 16000

#     def __init__(self, model_path: str) -> None:

#         self.model_path = model_path

#         if not os.path.exists(self.model_path):
#             raise FileNotFoundError(
#                 f"Silero VAD model not found:\n{self.model_path}"
#             )

#         print("[STT] Loading Silero ONNX VAD...")

#         self.session = ort.InferenceSession(
#             self.model_path,
#             providers=["CPUExecutionProvider"],
#         )

#         self.reset_states()

#         print("[STT] Silero ONNX VAD loaded.")

#     def reset_states(self) -> None:
#         self.state = np.zeros((2, 1, 128), dtype=np.float32)
#         self.context = np.zeros((1, 64), dtype=np.float32)

#     def __call__(self, audio: np.ndarray) -> float:

#         audio = np.asarray(audio, dtype=np.float32)

#         if audio.ndim > 1:
#             audio = np.mean(audio, axis=-1)

#         if len(audio) < 512:
#             audio = np.pad(audio, (0, 512 - len(audio)))
#         elif len(audio) > 512:
#             audio = audio[-512:]

#         audio = audio.reshape(1, -1)

#         input_audio = np.concatenate(
#             (self.context, audio), axis=1
#         ).astype(np.float32)

#         outputs = self.session.run(
#             None,
#             {
#                 "input": input_audio,
#                 "state": self.state,
#                 "sr": np.array(self.SAMPLE_RATE, dtype=np.int64),
#             },
#         )

#         self.state = outputs[1]
#         self.context = audio[:, -64:]

#         return float(outputs[0][0][0])


# # ============================================================
# # SPEECH TO TEXT SERVICE
# # ============================================================

# class SpeechToTextService:
#     """
#     Background speech recognition service for English, Hindi and Marathi.
#     """

#     def __init__(
#         self,
#         model_name: str = _cfg("WHISPER_MODEL", "medium"),
#         device: str = _cfg("WHISPER_DEVICE", "cuda"),
#         language: Optional[str] = None,
#         sample_rate: int = _cfg("MIC_SAMPLE_RATE", 16000),
#         channels: int = _cfg("MIC_CHANNELS", 1),
#         device_index: Optional[int] = _cfg("MIC_DEVICE_INDEX", None),
#     ) -> None:

#         # ---------------- Whisper ----------------
#         self.model_name = model_name

#         # If set, language detection is skipped and this language is forced.
#         # Leave as None for automatic en/hi/mr detection.
#         self.forced_language = language or None

#         if device == "cuda" and not torch.cuda.is_available():
#             print("[STT] CUDA unavailable. Using CPU.")
#             self.device = "cpu"
#         else:
#             self.device = device

#         self._fp16 = self.device == "cuda"
#         self.model = None
#         self.n_mels = 80

#         self.allowed_languages: Tuple[str, ...] = tuple(
#             _cfg("STT_ALLOWED_LANGUAGES", ("en", "hi", "mr"))
#         )
#         self.default_language: str = _cfg("STT_DEFAULT_LANGUAGE", "en")

#         prompts = dict(DEFAULT_INITIAL_PROMPTS)
#         prompts.update(_cfg("STT_INITIAL_PROMPTS", {}))
#         self.initial_prompts = prompts

#         beam = _cfg("STT_BEAM_SIZE", 3)
#         self.beam_size: Optional[int] = beam if beam and beam > 1 else None

#         # Ratio of the 2nd Indic language inside {hi, mr} above which both
#         # are decoded and the better one is kept.
#         self.indic_second_min: float = _cfg("STT_INDIC_SECOND_MIN", 0.10)

#         # ---------------- quality gates ----------------
#         self.no_speech_threshold = _cfg("WHISPER_NO_SPEECH_THRESHOLD", 0.60)
#         self.logprob_threshold = _cfg("WHISPER_LOGPROB_THRESHOLD", -1.0)
#         self.logprob_threshold_indic = _cfg(
#             "WHISPER_LOGPROB_THRESHOLD_INDIC", -1.5
#         )
#         self.compression_threshold = _cfg(
#             "WHISPER_COMPRESSION_RATIO_THRESHOLD", 2.4
#         )
#         self.compression_threshold_indic = _cfg(
#             "WHISPER_COMPRESSION_RATIO_THRESHOLD_INDIC", 3.0
#         )

#         # ---------------- pre-processing ----------------
#         self.preprocess_enabled: bool = _cfg("STT_PREPROCESS", True)
#         self.highpass_hz: float = _cfg("STT_HIGHPASS_HZ", 80.0)
#         self.target_rms: float = _cfg("STT_TARGET_RMS", 0.08)
#         self.max_gain: float = _cfg("STT_MAX_GAIN", 20.0)

#         # ---------------- microphone ----------------
#         self.sample_rate = sample_rate
#         self.channels = channels
#         self.device_index = device_index

#         if self.sample_rate != 16000:
#             raise ValueError(
#                 "Whisper and Silero VAD need MIC_SAMPLE_RATE = 16000"
#             )

#         # 512 samples @ 16 kHz = 32 ms (Silero block size)
#         self.block_frames = 512
#         block_seconds = self.block_frames / self.sample_rate

#         # ---------------- VAD ----------------
#         project_root = Path(__file__).resolve().parent.parent
#         default_vad_path = project_root / "models" / "vad" / "silero_vad.onnx"

#         self.vad_model_path = _cfg(
#             "SILERO_VAD_MODEL_PATH", str(default_vad_path)
#         )
#         self.vad: Optional[SileroONNXVAD] = None   # created in start()
#         self.vad_threshold = _cfg("SILERO_VAD_THRESHOLD", 0.5)
#         self.speech_start_frames = _cfg("SILERO_SPEECH_START_FRAMES", 3)
#         self.speech_end_frames = _cfg("SILERO_SPEECH_END_FRAMES", 25)
#         self.min_speech_frames = _cfg("STT_MIN_SPEECH_FRAMES", 6)

#         self.max_recording_duration = _cfg("VAD_MAX_RECORDING_DURATION", 15.0)
#         self.min_recording_duration = _cfg("VAD_MIN_RECORDING_DURATION", 0.5)
#         self.pre_speech_blocks = max(
#             1, int(_cfg("VAD_PRE_SPEECH_DURATION", 0.5) / block_seconds)
#         )

#         # One utterance at a time.  The microphone is closed from the moment
#         # an utterance ends until its transcription is finished, so noise and
#         # other people talking during that time are never heard.
#         #
#         # False: the mic reopens automatically after each transcription.
#         # True : the mic stays closed after a transcript until the program
#         #        calls resume_listening() (use it while the robot replies, so
#         #        ROBO does not hear its own voice).
#         self.hold_after_transcript: bool = _cfg(
#             "STT_HOLD_AFTER_TRANSCRIPT", False
#         )

#         self.save_debug_wav: bool = _cfg("STT_SAVE_DEBUG_WAV", True)
#         self.debug_wav_path: str = _cfg(
#             "STT_DEBUG_WAV_PATH", "/tmp/robo_last_utterance.wav"
#         )

#         # ---------------- threading ----------------
#         self._text_queue: queue.Queue = queue.Queue()
#         self._result_queue: queue.Queue = queue.Queue()
#         self._audio_queue: queue.Queue = queue.Queue(maxsize=2000)  # ~64 s
#         self._utterance_queue: queue.Queue = queue.Queue(maxsize=4)

#         self._threads: List[threading.Thread] = []
#         self._stream = None
#         self._running = threading.Event()
#         self._stop_event = threading.Event()
#         self._muted = threading.Event()       # closed by the application
#         self._busy = threading.Event()        # closed while transcribing
#         self._asr_active = threading.Event()  # Whisper is working right now
#         self._lock = threading.Lock()
#         self._overflow_count = 0

#         self.last_result: Optional[TranscriptResult] = None

#     # ========================================================
#     # MODEL LOADING
#     # ========================================================

#     def _build_model(self, half: bool):
#         """
#         Load Whisper on the CPU, optionally convert to fp16, then move it to
#         the target device (loading straight onto CUDA would first allocate
#         fp32 weights, twice the memory, which matters on an 8 GB Jetson).
#         """

#         model = whisper.load_model(self.model_name, device="cpu")

#         if half:
#             model = model.half()

#             # Whisper's LayerNorm casts its input to float32 internally, so
#             # its own weights must stay float32 or PyTorch raises
#             # "expected scalar type Float but found Half".
#             for module in model.modules():
#                 if isinstance(module, torch.nn.LayerNorm):
#                     module.float()

#         return model.to(self.device)

#     def load_model(self) -> None:

#         if self.model is not None:
#             return

#         print(f"[STT] Loading Whisper '{self.model_name}' on {self.device}...")

#         start = time.time()

#         use_half = self._fp16

#         self.model = self._build_model(half=use_half)
#         self.n_mels = self.model.dims.n_mels   # 80, or 128 for large-v3/turbo

#         print(f"[STT] Whisper loaded in {time.time() - start:.2f}s")

#         error = self._warm_up()

#         if error is not None and use_half:

#             # fp16 weights did not work on this PyTorch build.  Fall back to
#             # stock Whisper behaviour: fp32 weights, fp16 maths.
#             print(
#                 f"[STT] fp16 weights failed ({error}). "
#                 "Reloading with fp32 weights (uses about twice the memory)..."
#             )

#             self.model = None

#             if self.device == "cuda":
#                 torch.cuda.empty_cache()

#             self.model = self._build_model(half=False)
#             self.n_mels = self.model.dims.n_mels

#             error = self._warm_up()

#         if error is not None:
#             self.model = None
#             raise RuntimeError(f"Whisper failed its warm-up pass: {error}")

#     def _warm_up(self) -> Optional[Exception]:
#         """
#         Run one dummy pass.  Compiles CUDA kernels so the first real
#         utterance is not slow, and proves the model really works.
#         Returns None on success, or the exception.
#         """
#         try:
#             start = time.time()
#             features = self._encode(np.zeros(16000, dtype=np.float32))
#             self._decode(features, self.default_language, sample_len=4)
#             print(f"[STT] Warm-up done in {time.time() - start:.2f}s")
#             return None
#         except Exception as error:
#             logger.warning("Whisper warm-up failed: %s", error)
#             return error

#     # ========================================================
#     # SERVICE CONTROL
#     # ========================================================

#     def start(self) -> None:

#         with self._lock:

#             if self._running.is_set():
#                 print("[STT] Already running.")
#                 return

#             self.load_model()

#             if self.vad is None:
#                 self.vad = SileroONNXVAD(self.vad_model_path)

#             self.vad.reset_states()
#             self._stop_event.clear()
#             self._muted.clear()
#             self._busy.clear()
#             self._asr_active.clear()
#             self._drain(self._audio_queue)
#             self._drain(self._utterance_queue)

#             self._open_stream()

#             self._running.set()

#             self._threads = [
#                 threading.Thread(
#                     target=self._vad_loop, name="ROBO-STT-VAD", daemon=True
#                 ),
#                 threading.Thread(
#                     target=self._asr_loop, name="ROBO-STT-ASR", daemon=True
#                 ),
#             ]

#             for thread in self._threads:
#                 thread.start()

#             logger.info("STT worker started.")

#             print()
#             print("[STT] Listening...")
#             print("[STT] Waiting for human speech.")
#             print()

#     def stop(self, timeout: float = 5.0) -> None:

#         if not self._running.is_set():
#             return

#         print("[STT] Stopping...")

#         self._stop_event.set()

#         if self._stream is not None:
#             try:
#                 self._stream.stop()
#                 self._stream.close()
#             except Exception:
#                 logger.exception("Error closing microphone stream.")
#             self._stream = None

#         for thread in self._threads:
#             thread.join(timeout=timeout)

#         self._threads = []
#         self._running.clear()

#         logger.info("STT worker stopped.")
#         print("[STT] Stopped.")

#     def is_running(self) -> bool:
#         return self._running.is_set()

#     def mute(self) -> None:
#         """Ignore microphone input (call while the robot is speaking)."""
#         self._muted.set()
#         self._drain(self._audio_queue)

#     def unmute(self) -> None:
#         """Undo mute().  Does not reopen a mic that is busy transcribing."""
#         self._drain(self._audio_queue)
#         self._muted.clear()

#         if self.is_running() and self.state == "listening":
#             print("[STT] Listening...")

#     def resume_listening(self) -> None:
#         """
#         Reopen the microphone for the next utterance.

#         Only needed when STT_HOLD_AFTER_TRANSCRIPT is True (call it after the
#         robot has finished replying).  Ignored while a transcription is still
#         running, so it can never reopen the mic too early.
#         """
#         if self._asr_active.is_set() or not self._utterance_queue.empty():
#             return

#         self._drain(self._audio_queue)
#         self._busy.clear()
#         self._muted.clear()

#         if self.is_running():
#             print("[STT] Listening...")

#     @property
#     def state(self) -> str:
#         """stopped | listening | processing | waiting | muted"""
#         if not self.is_running():
#             return "stopped"
#         if self._muted.is_set():
#             return "muted"
#         if self._busy.is_set():
#             if self._asr_active.is_set() or not self._utterance_queue.empty():
#                 return "processing"
#             return "waiting"   # transcript delivered, hold mode, mic closed
#         return "listening"

#     # ========================================================
#     # TRANSCRIPT QUEUES
#     # ========================================================

#     def get_transcript(self) -> Optional[str]:
#         """Next transcript as plain text (backwards compatible)."""
#         try:
#             return self._text_queue.get_nowait()
#         except queue.Empty:
#             return None

#     def get_result(self) -> Optional[TranscriptResult]:
#         """Next transcript with language information."""
#         try:
#             return self._result_queue.get_nowait()
#         except queue.Empty:
#             return None

#     def clear_transcripts(self) -> None:
#         self._drain(self._text_queue)
#         self._drain(self._result_queue)

#     @staticmethod
#     def _drain(q: queue.Queue) -> None:
#         while True:
#             try:
#                 q.get_nowait()
#             except queue.Empty:
#                 break

#     # ========================================================
#     # MICROPHONE CAPTURE
#     # ========================================================

#     def _open_stream(self) -> None:

#         import sounddevice as sd   # imported here so --file mode needs no mic

#         self._stream = sd.InputStream(
#             samplerate=self.sample_rate,
#             blocksize=self.block_frames,
#             channels=self.channels,
#             dtype="float32",
#             device=self.device_index,
#             latency="high",
#             callback=self._audio_callback,
#         )

#         self._stream.start()

#     def _audio_callback(self, indata, frames, time_info, status) -> None:
#         """
#         PortAudio thread.  Must be fast: copy the block and return.
#         Whisper never runs here, so the mic buffer no longer overflows
#         while a transcription is in progress.
#         """

#         if status and status.input_overflow:
#             self._overflow_count += 1

#         # Mic closed (transcribing, or muted by the program): discard.
#         if self._busy.is_set() or self._muted.is_set():
#             return

#         block = indata[:, 0] if indata.shape[1] == 1 else indata.mean(axis=1)
#         block = np.array(block, dtype=np.float32, copy=True)

#         try:
#             self._audio_queue.put_nowait(block)
#         except queue.Full:
#             try:
#                 self._audio_queue.get_nowait()   # drop oldest
#                 self._audio_queue.put_nowait(block)
#             except (queue.Empty, queue.Full):
#                 pass

#     # ========================================================
#     # VAD LOOP  (utterance segmentation)
#     # ========================================================

#     def _vad_loop(self) -> None:

#         pre_buffer: deque = deque(maxlen=self.pre_speech_blocks)
#         blocks: List[np.ndarray] = []
#         active = False
#         start_count = 0
#         silence_count = 0
#         speech_frames = 0
#         reported_overflows = 0

#         max_blocks = int(
#             self.max_recording_duration * self.sample_rate / self.block_frames
#         )

#         def reset() -> None:
#             nonlocal blocks, active, start_count, silence_count, speech_frames
#             self.vad.reset_states()
#             pre_buffer.clear()
#             blocks = []
#             active = False
#             start_count = 0
#             silence_count = 0
#             speech_frames = 0

#         try:
#             while not self._stop_event.is_set():

#                 try:
#                     block = self._audio_queue.get(timeout=0.1)
#                 except queue.Empty:
#                     continue

#                 if self._overflow_count != reported_overflows:
#                     reported_overflows = self._overflow_count
#                     logger.warning(
#                         "Microphone overflow (total %d).", reported_overflows
#                     )

#                 if self._muted.is_set() or self._busy.is_set():
#                     if active or start_count or pre_buffer:
#                         reset()
#                     continue

#                 is_speech = self.vad(block) >= self.vad_threshold

#                 # ----- waiting for speech -----
#                 if not active:

#                     pre_buffer.append(block)
#                     start_count = start_count + 1 if is_speech else 0

#                     if start_count >= self.speech_start_frames:
#                         active = True
#                         blocks = list(pre_buffer)
#                         silence_count = 0
#                         speech_frames = start_count
#                         print("[STT] Speech started.")

#                     continue

#                 # ----- recording -----
#                 blocks.append(block)

#                 if is_speech:
#                     silence_count = 0
#                     speech_frames += 1
#                 else:
#                     silence_count += 1

#                 reached_max = len(blocks) >= max_blocks
#                 finished = silence_count >= self.speech_end_frames

#                 if not (finished or reached_max):
#                     continue

#                 print(
#                     "[STT] Maximum recording reached."
#                     if reached_max else "[STT] Speech ended."
#                 )

#                 utterance = np.concatenate(blocks)
#                 enough_speech = speech_frames >= self.min_speech_frames

#                 reset()

#                 if not enough_speech:
#                     print("[STT] Too little speech, ignored.")
#                     continue

#                 # Close the microphone NOW.  Anything captured from here
#                 # until the transcription is done is thrown away.
#                 self._busy.set()
#                 self._drain(self._audio_queue)
#                 print("[STT] Mic closed while transcribing.")

#                 self._submit_utterance(utterance)

#         except Exception:
#             logger.exception("STT VAD loop crashed.")
#             print("[STT] VAD worker error.")

#     def _submit_utterance(self, utterance: np.ndarray) -> None:
#         try:
#             self._utterance_queue.put_nowait(utterance)
#         except queue.Full:
#             try:
#                 self._utterance_queue.get_nowait()
#                 print("[STT] ASR is behind, dropping oldest utterance.")
#             except queue.Empty:
#                 pass
#             try:
#                 self._utterance_queue.put_nowait(utterance)
#             except queue.Full:
#                 pass

#     # ========================================================
#     # ASR LOOP  (Whisper runs here, never in the mic thread)
#     # ========================================================

#     def _asr_loop(self) -> None:

#         while not self._stop_event.is_set():

#             try:
#                 utterance = self._utterance_queue.get(timeout=0.2)
#             except queue.Empty:
#                 continue

#             self._asr_active.set()
#             published = False

#             try:
#                 if self.save_debug_wav:
#                     self._save_debug_wav(utterance)

#                 result = self.transcribe_array(utterance)

#                 if result is not None:
#                     self.last_result = result
#                     self._text_queue.put(result.text)
#                     self._result_queue.put(result)
#                     published = True

#             except Exception:
#                 logger.exception("Transcription failed.")

#             finally:
#                 self._asr_active.clear()
#                 self._finish_turn(published)

#     def _finish_turn(self, published: bool) -> None:
#         """Transcription is done: decide whether to reopen the microphone."""

#         if published and self.hold_after_transcript:
#             print("[STT] Mic stays closed until resume_listening().")
#             return

#         # Discard anything that slipped into the queue meanwhile, then reopen.
#         self._drain(self._audio_queue)
#         self._busy.clear()

#         if not self._muted.is_set():
#             print("[STT] Listening...")

#     def _save_debug_wav(self, audio: np.ndarray) -> None:
#         try:
#             from scipy.io.wavfile import write

#             pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
#             write(self.debug_wav_path, self.sample_rate, pcm)
#         except Exception as error:
#             logger.warning("Could not save debug wav: %s", error)

#     # ========================================================
#     # WHISPER HELPERS
#     # ========================================================

#     def _encode(self, audio: np.ndarray):
#         """Run the Whisper encoder once; reused by LID and decoding."""

#         audio = whisper.pad_or_trim(np.asarray(audio, dtype=np.float32))

#         mel = whisper.log_mel_spectrogram(
#             audio, n_mels=self.n_mels, device=self.device
#         )

#         if self._fp16:
#             mel = mel.half()

#         with torch.no_grad():
#             return self.model.encoder(mel.unsqueeze(0))

#     def _identify_language(
#         self, features
#     ) -> Tuple[str, Dict[str, float], Dict[str, float]]:
#         """
#         Language ID restricted to the allowed set.

#         Whisper's raw detector picks from ~99 languages and often answers
#         Urdu / Punjabi / Nepali for Hindi.  Only en / hi / mr are valid
#         here, so the probabilities are re-normalised over those.
#         """

#         with torch.no_grad():
#             _, probs = self.model.detect_language(features)

#         raw: Dict[str, float] = probs[0]

#         top_raw = sorted(raw.items(), key=lambda kv: kv[1], reverse=True)[:3]
#         print(
#             "[STT] Whisper LID (raw top 3): "
#             + ", ".join(f"{k}={v:.2f}" for k, v in top_raw)
#         )

#         subset = {
#             lang: float(raw.get(lang, 0.0)) for lang in self.allowed_languages
#         }
#         total = sum(subset.values())

#         if total <= 1e-9:
#             return self.default_language, {}, raw

#         normalised = {k: v / total for k, v in subset.items()}
#         best = max(normalised, key=normalised.get)

#         return best, normalised, raw

#     def _decode(
#         self,
#         features,
#         language: str,
#         sample_len: Optional[int] = None,
#     ):
#         options = whisper.DecodingOptions(
#             task="transcribe",
#             language=language,
#             temperature=0.0,
#             beam_size=self.beam_size,
#             sample_len=sample_len,
#             prompt=self.initial_prompts.get(language) or None,
#             suppress_blank=True,
#             without_timestamps=True,
#             fp16=self._fp16,
#         )

#         results = whisper.decode(self.model, features, options)

#         return results[0] if isinstance(results, list) else results

#     # ========================================================
#     # TEXT HELPERS
#     # ========================================================

#     @staticmethod
#     def _clean_text(text: str) -> str:
#         text = unicodedata.normalize("NFC", text or "")
#         return re.sub(r"\s+", " ", text).strip()

#     @staticmethod
#     def _words(text: str) -> List[str]:
#         return WORD_RE.findall(text.lower())

#     @classmethod
#     def _marker_votes(cls, text: str) -> Tuple[int, int]:
#         """Return (marathi_votes, hindi_votes) for a Devanagari text."""
#         words = cls._words(text)
#         return (
#             sum(w in MARATHI_MARKERS for w in words),
#             sum(w in HINDI_MARKERS for w in words),
#         )

#     @classmethod
#     def _is_repetitive_text(cls, text: str) -> bool:

#         words = cls._words(text)

#         if len(words) < 4:
#             return False

#         consecutive = 1

#         for i in range(1, len(words)):
#             if words[i] == words[i - 1]:
#                 consecutive += 1
#                 if consecutive >= 3:
#                     return True
#             else:
#                 consecutive = 1

#         if len(words) >= 6 and len(set(words)) / len(words) < 0.40:
#             return True

#         for size in (2, 3, 4):

#             if len(words) < size * 2:
#                 continue

#             phrases = [
#                 tuple(words[i:i + size])
#                 for i in range(len(words) - size + 1)
#             ]

#             if len(phrases) > 2 and len(set(phrases)) / len(phrases) < 0.55:
#                 return True

#         return False

#     @staticmethod
#     def _is_prompt_echo(text: str, prompt: Optional[str]) -> bool:
#         """True when Whisper just parrots the prompt on silence/noise."""

#         if not prompt:
#             return False

#         def norm(s: str) -> str:
#             return " ".join(WORD_RE.findall(s.lower()))

#         t, p = norm(text), norm(prompt)

#         if not t or not p:
#             return False

#         # Only reject near-complete copies, so that a visitor who simply says
#         # "नमस्कार" (a fragment of the prompt) is still accepted.
#         return (t in p and len(t) >= 0.8 * len(p)) or (
#             p in t and len(p) >= 0.8 * len(t)
#         )

#     @staticmethod
#     def _script_ok(text: str, language: str) -> bool:
#         if language not in ("hi", "mr"):
#             return True
#         dev = len(DEVANAGARI_RE.findall(text))
#         lat = len(LATIN_RE.findall(text))
#         return dev >= lat

#     # ========================================================
#     # CANDIDATE SELECTION / QUALITY GATES
#     # ========================================================

#     def _choose_hi_or_mr(self, cand_hi, cand_mr) -> str:
#         """
#         Pick between a Hindi-forced and a Marathi-forced decode of the same
#         audio.  Function words (आहे/नाही/काय... vs है/नहीं/क्या...) are a far
#         stronger signal than log-probabilities, which are comparable across
#         languages only roughly.
#         """

#         mr_a, hi_a = self._marker_votes(cand_hi.text)
#         mr_b, hi_b = self._marker_votes(cand_mr.text)

#         evidence = (mr_a + mr_b) - (hi_a + hi_b)

#         print(
#             f"[STT] hi/mr candidates: marker evidence={evidence:+d}, "
#             f"logprob hi={cand_hi.avg_logprob:.2f} "
#             f"mr={cand_mr.avg_logprob:.2f}"
#         )

#         if evidence > 0:
#             return "mr"
#         if evidence < 0:
#             return "hi"

#         return "hi" if cand_hi.avg_logprob >= cand_mr.avg_logprob else "mr"

#     def _reject_reason(self, result, language: str, text: str) -> Optional[str]:

#         indic = language in ("hi", "mr")

#         if not text:
#             return "no transcript"

#         if len(text) < 2:
#             return "transcript too short"

#         no_speech = float(result.no_speech_prob)
#         logprob = float(result.avg_logprob)

#         logprob_limit = (
#             self.logprob_threshold_indic if indic else self.logprob_threshold
#         )
#         compression_limit = (
#             self.compression_threshold_indic
#             if indic else self.compression_threshold
#         )

#         if not math.isnan(no_speech) and no_speech > self.no_speech_threshold:
#             if math.isnan(logprob) or logprob < logprob_limit:
#                 return f"noise/silence (no_speech={no_speech:.2f})"
#             if no_speech > 0.9:
#                 return f"noise/silence (no_speech={no_speech:.2f})"

#         if not math.isnan(logprob) and logprob < logprob_limit:
#             return f"low confidence (logprob={logprob:.2f})"

#         ratio = float(result.compression_ratio)

#         if not math.isnan(ratio) and ratio > compression_limit:
#             return f"repetitive output (compression={ratio:.2f})"

#         if self._is_repetitive_text(text):
#             return "repetitive transcript"

#         lowered = text.lower()

#         if any(phrase in lowered for phrase in HALLUCINATION_PHRASES):
#             return "known hallucination"

#         if self._is_prompt_echo(text, self.initial_prompts.get(language)):
#             return "prompt echo"

#         return None

#     # ========================================================
#     # PUBLIC: TRANSCRIBE A NUMPY ARRAY
#     # ========================================================

#     def transcribe_array(
#         self, audio: np.ndarray
#     ) -> Optional[TranscriptResult]:
#         """
#         Transcribe one complete utterance (16 kHz mono float32).
#         Used by the live loop and by the --file test mode.
#         """

#         if self.model is None:
#             self.load_model()

#         audio = np.asarray(audio, dtype=np.float32).reshape(-1)

#         if audio.size == 0:
#             return None

#         duration = len(audio) / self.sample_rate

#         if duration < self.min_recording_duration:
#             print("[STT] Audio too short.")
#             return None

#         print(f"[STT] Audio duration: {duration:.2f}s")
#         print(f"[STT] Audio peak: {float(np.max(np.abs(audio))):.4f}")

#         started = time.time()

#         if self.preprocess_enabled:
#             audio = preprocess_audio(
#                 audio,
#                 self.sample_rate,
#                 highpass_hz=self.highpass_hz,
#                 target_rms=self.target_rms,
#                 max_gain=self.max_gain,
#             )

#         features = self._encode(audio)

#         # ---------------- language ----------------
#         language_probs: Dict[str, float] = {}

#         if self.forced_language:
#             language = self.forced_language
#             confidence = 1.0
#             print(f"[STT] Forced language: {language}")
#         else:
#             language, language_probs, _ = self._identify_language(features)
#             confidence = language_probs.get(language, 0.0)

#             print(
#                 "[STT] Language: "
#                 f"{language} ({confidence:.2f})  "
#                 + " ".join(f"{k}={v:.2f}" for k, v in language_probs.items())
#             )

#         # ---------------- decode ----------------
#         print("[STT] Transcribing...")

#         decoded = None

#         indic_pair = {"hi", "mr"}.issubset(self.allowed_languages)
#         ambiguous = False

#         if (
#             indic_pair
#             and not self.forced_language
#             and language in ("hi", "mr")
#         ):
#             pair_total = language_probs.get("hi", 0) + language_probs.get("mr", 0)
#             other = "mr" if language == "hi" else "hi"
#             ratio = language_probs.get(other, 0.0) / pair_total if pair_total else 0
#             ambiguous = ratio >= self.indic_second_min

#         if ambiguous:
#             print("[STT] Hindi/Marathi ambiguous, decoding both.")
#             cand_hi = self._decode(features, "hi")
#             cand_mr = self._decode(features, "mr")
#             language = self._choose_hi_or_mr(cand_hi, cand_mr)
#             decoded = cand_hi if language == "hi" else cand_mr
#         else:
#             decoded = self._decode(features, language)

#         text = self._clean_text(decoded.text)

#         elapsed = time.time() - started

#         print(
#             f"[STT] no_speech={decoded.no_speech_prob:.2f}, "
#             f"logprob={decoded.avg_logprob:.2f}"
#         )

#         reason = self._reject_reason(decoded, language, text)

#         if reason:
#             print(f"[STT] Rejected: {reason}  (text was: {text!r})")
#             return None

#         script_ok = self._script_ok(text, language)

#         if not script_ok:
#             print(
#                 "[STT] Warning: Hindi/Marathi text came out in Latin script."
#             )

#         print(f"[STT] Heard [{language}]: {text}")
#         print(f"[STT] Time: {elapsed:.2f}s")

#         return TranscriptResult(
#             text=text,
#             language=language,
#             language_confidence=float(confidence),
#             avg_logprob=float(decoded.avg_logprob),
#             no_speech_prob=float(decoded.no_speech_prob),
#             audio_seconds=duration,
#             latency_seconds=elapsed,
#             script_ok=script_ok,
#             language_probs=language_probs,
#         )

#     # ========================================================
#     # STATUS
#     # ========================================================

#     def get_status(self) -> dict:
#         return {
#             "running": self.is_running(),
#             "state": self.state,
#             "device": self.device,
#             "model": self.model_name,
#             "languages": self.allowed_languages,
#             "forced_language": self.forced_language,
#             "last_language": (
#                 self.last_result.language if self.last_result else None
#             ),
#             "vad_model": self.vad_model_path,
#             "vad_threshold": self.vad_threshold,
#             "mic_overflows": self._overflow_count,
#         }


# # ============================================================
# # COMMAND LINE: LIVE TEST OR OFFLINE FILE TEST
# # ============================================================

# def _load_wav_16k_mono(path: str) -> np.ndarray:

#     from math import gcd
#     from scipy.io import wavfile

#     rate, data = wavfile.read(os.path.expanduser(path))

#     if data.dtype == np.int16:
#         data = data.astype(np.float32) / 32768.0
#     elif data.dtype == np.int32:
#         data = data.astype(np.float32) / 2147483648.0
#     elif data.dtype == np.uint8:
#         data = (data.astype(np.float32) - 128.0) / 128.0
#     else:
#         data = data.astype(np.float32)

#     if data.ndim > 1:
#         data = data.mean(axis=1)

#     if rate != 16000:
#         g = gcd(rate, 16000)
#         data = signal.resample_poly(data, 16000 // g, rate // g)

#     return data.astype(np.float32)


# def _main() -> None:

#     parser = argparse.ArgumentParser(description="ROBO speech-to-text test")
#     parser.add_argument("--file", nargs="+", help="transcribe wav file(s) "
#                         "instead of using the microphone")
#     parser.add_argument("--model", help="whisper model: small, medium, turbo...")
#     parser.add_argument("--language", choices=["en", "hi", "mr"],
#                         help="force a language (skip detection)")
#     parser.add_argument("--device", choices=["cuda", "cpu"])
#     args = parser.parse_args()

#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s | %(levelname)s | %(message)s",
#     )

#     kwargs = {}
#     if args.model:
#         kwargs["model_name"] = args.model
#     if args.device:
#         kwargs["device"] = args.device
#     if args.language:
#         kwargs["language"] = args.language

#     stt = SpeechToTextService(**kwargs)

#     # ------------------------------------------------ offline file mode
#     if args.file:

#         stt.load_model()

#         for path in args.file:
#             print()
#             print("=" * 60)
#             print(path)
#             print("=" * 60)

#             result = stt.transcribe_array(_load_wav_16k_mono(path))

#             print()
#             print(">>> RESULT:", result.text if result else "(nothing)")
#             if result:
#                 print(">>> LANGUAGE:", result.language)

#         return

#     # ------------------------------------------------ live microphone mode
#     try:
#         stt.start()

#         print("=" * 60)
#         print("ROBO SPEECH TEST  (English / Hindi / Marathi)")
#         print("Speak normally.  Press Ctrl+C to stop.")
#         print("=" * 60)

#         while True:
#             result = stt.get_result()

#             if result:
#                 print()
#                 print(f">>> [{result.language}] {result.text}")
#                 print()

#             time.sleep(0.05)

#     except KeyboardInterrupt:
#         print("\n[STT] Stopping...")

#     finally:
#         stt.stop()


# if __name__ == "__main__":
#     _main()


"""
audio/speech_to_text.py
=======================

ROBO Speech-to-Text Service  (English / Hindi / Marathi)

Pipeline
--------

    Microphone (PortAudio callback thread)
            |  512-sample blocks, never blocks on Whisper
            v
    Silero ONNX VAD thread  --> utterance start / end detection
            |  complete utterances
            v
    ASR thread
        1. clean-up      DC removal, 80 Hz high-pass, loudness normalisation
        2. encode once   (the Whisper encoder runs a single time)
        3. language ID   restricted to {en, hi, mr}
        4. decode        language-specific Devanagari prompt, beam search
           (Hindi vs Marathi is ambiguous -> decode both, pick the better)
        5. quality gates no-speech, log-prob, repetition, prompt echo
            v
    Transcript queues

Public API (backwards compatible)
---------------------------------
    stt = SpeechToTextService()
    stt.start()
    text   = stt.get_transcript()   # -> str | None
    result = stt.get_result()       # -> TranscriptResult | None (has .language)
    stt.stop()

Offline test on a recording:
    python -m audio.speech_to_text --file ~/hindi_test.wav
    python -m audio.speech_to_text --file ~/hindi_test.wav --model small
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import queue
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
import whisper
from scipy import signal

import config


logger = logging.getLogger(__name__)


def _cfg(name: str, default):
    """Read a setting from config.py, falling back to a default."""
    return getattr(config, name, default)


# ============================================================
# LANGUAGE DATA
# ============================================================

# Devanagari block + normal word characters.  Python's plain \w does NOT
# match Devanagari vowel signs (matras) or the virama, so it would split
# every Hindi/Marathi word into fragments.
WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")

# Short Devanagari prompts steer Whisper to (a) write Devanagari instead of
# romanised Hinglish and (b) spell the college name correctly.  Override in
# config.STT_INITIAL_PROMPTS.  Do not use a sentence visitors are likely to
# say word-for-word.
DEFAULT_INITIAL_PROMPTS: Dict[str, str] = {
    "en": "Hello, I want some information about Dahanukar College, Vile Parle.",
    "hi": "नमस्ते, मुझे डहाणूकर कॉलेज के बारे में जानकारी चाहिए।",
    "mr": "नमस्कार, मला डहाणूकर कॉलेजबद्दल माहिती हवी आहे.",
}

# Words that clearly belong to one language.  Used only to break ties when
# Whisper cannot decide between Hindi and Marathi.
MARATHI_MARKERS = frozenset({
    "आहे", "आहेत", "आहेस", "आहात", "नाही", "माझे", "माझा", "माझी", "माझं",
    "तुमचे", "तुमचा", "तुमची", "तुमचं", "तुम्ही", "आम्ही", "आपण", "काय",
    "कसे", "कसा", "कशी", "कसं", "कुठे", "कुठं", "मला", "तुला", "आणि",
    "मी", "इथे", "तिथे", "पाहिजे", "हवे", "हवा", "हवी", "नका", "सांगा",
    "करा", "होतं", "कोण", "आपले", "आपला", "आपली",
})
HINDI_MARKERS = frozenset({
    "है", "हैं", "हूँ", "हूं", "मेरा", "मेरी", "मेरे", "आपका", "आपकी",
    "आपके", "क्या", "कैसे", "कैसा", "कैसी", "कहाँ", "कहां", "नहीं", "और",
    "मुझे", "मैं", "हम", "यहाँ", "यहां", "वहाँ", "वहां", "चाहिए", "बताइए",
    "बताओ", "कौन", "था", "थी", "रहा", "रही", "करो", "करें", "में", "को",
})

# Typical Whisper hallucinations on noise (English only: Hindi/Marathi
# equivalents such as "धन्यवाद" are things real visitors say).
HALLUCINATION_PHRASES = (
    "thanks for watching",
    "thank you for watching",
    "like and subscribe",
    "please subscribe",
    "subtitles by",
)


# ============================================================
# RESULT TYPE
# ============================================================

@dataclass
class TranscriptResult:
    text: str
    language: str                      # "en" | "hi" | "mr"
    language_confidence: float         # restricted to the allowed set
    avg_logprob: float
    no_speech_prob: float
    audio_seconds: float
    latency_seconds: float
    script_ok: bool = True             # Devanagari for hi/mr
    language_probs: Dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text


# ============================================================
# AUDIO PRE-PROCESSING
# ============================================================

def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    highpass_hz: float = 80.0,
    target_rms: float = 0.08,
    max_gain: float = 20.0,
    peak_limit: float = 0.95,
) -> np.ndarray:
    """
    Make a microphone recording friendlier to Whisper.

    * removes DC offset
    * high-pass filter: low-frequency rumble (fans, motors, table thumps)
      carries a lot of energy and distorts Whisper's log-mel scaling
    * loudness normalisation: very quiet clips are boosted, very hot clips
      are attenuated, never beyond +-peak_limit
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)

    if x.size == 0:
        return x

    x = x - float(np.mean(x))

    if highpass_hz and x.size > 256:
        sos = signal.butter(
            4, highpass_hz, btype="highpass", fs=sample_rate, output="sos"
        )
        try:
            x = signal.sosfiltfilt(sos, x)
        except ValueError:
            x = signal.sosfilt(sos, x)

    rms = float(np.sqrt(np.mean(np.square(x))))
    peak = float(np.max(np.abs(x)))

    if rms < 1e-6 or peak < 1e-6:
        return x.astype(np.float32)

    gain = min(target_rms / rms, peak_limit / peak, max_gain)

    return (x * gain).astype(np.float32)


# ============================================================
# SILERO ONNX VAD
# ============================================================

class SileroONNXVAD:
    """
    Direct Silero VAD ONNX Runtime implementation.

    Input : 512 samples of 16 kHz mono float32 audio
    Output: speech probability 0.0 - 1.0
    """

    SAMPLE_RATE = 16000

    def __init__(self, model_path: str) -> None:

        self.model_path = model_path

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Silero VAD model not found:\n{self.model_path}"
            )

        print("[STT] Loading Silero ONNX VAD...")

        self.session = ort.InferenceSession(
            self.model_path,
            providers=["CPUExecutionProvider"],
        )

        self.reset_states()

        print("[STT] Silero ONNX VAD loaded.")

    def reset_states(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, audio: np.ndarray) -> float:

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        if len(audio) < 512:
            audio = np.pad(audio, (0, 512 - len(audio)))
        elif len(audio) > 512:
            audio = audio[-512:]

        audio = audio.reshape(1, -1)

        input_audio = np.concatenate(
            (self.context, audio), axis=1
        ).astype(np.float32)

        outputs = self.session.run(
            None,
            {
                "input": input_audio,
                "state": self.state,
                "sr": np.array(self.SAMPLE_RATE, dtype=np.int64),
            },
        )

        self.state = outputs[1]
        self.context = audio[:, -64:]

        return float(outputs[0][0][0])


# ============================================================
# UTTERANCE SEGMENTER
# ============================================================

class UtteranceSegmenter:
    """
    Turns a stream of 32 ms microphone blocks into complete utterances
    using Silero VAD.  Shared by the background service and listen_once().

    feed(block) returns the finished utterance (float32 array) or None.
    """

    def __init__(
        self,
        vad,
        threshold: float,
        start_frames: int,
        end_frames: int,
        min_speech_frames: int,
        pre_blocks: int,
        max_blocks: int,
    ) -> None:
        self.vad = vad
        self.threshold = threshold
        self.start_frames = start_frames
        self.end_frames = end_frames
        self.min_speech_frames = min_speech_frames
        self.max_blocks = max_blocks
        self._pre: deque = deque(maxlen=pre_blocks)
        self.reset()

    def reset(self) -> None:
        self.vad.reset_states()
        self._pre.clear()
        self._blocks: List[np.ndarray] = []
        self.active = False
        self._start = 0
        self._silence = 0
        self._speech = 0

    @property
    def dirty(self) -> bool:
        """True if anything is half-way through (needs a reset)."""
        return self.active or self._start > 0 or len(self._pre) > 0

    def feed(self, block: np.ndarray) -> Optional[np.ndarray]:

        is_speech = self.vad(block) >= self.threshold

        # ----- waiting for speech -----
        if not self.active:

            self._pre.append(block)
            self._start = self._start + 1 if is_speech else 0

            if self._start >= self.start_frames:
                self.active = True
                self._blocks = list(self._pre)
                self._silence = 0
                self._speech = self._start
                print("[STT] Speech started.")

            return None

        # ----- recording -----
        self._blocks.append(block)

        if is_speech:
            self._silence = 0
            self._speech += 1
        else:
            self._silence += 1

        reached_max = len(self._blocks) >= self.max_blocks
        finished = self._silence >= self.end_frames

        if not (finished or reached_max):
            return None

        print(
            "[STT] Maximum recording reached."
            if reached_max else "[STT] Speech ended."
        )

        utterance = np.concatenate(self._blocks)
        enough_speech = self._speech >= self.min_speech_frames

        self.reset()

        if not enough_speech:
            print("[STT] Too little speech, ignored.")
            return None

        return utterance


# ============================================================
# SPEECH TO TEXT SERVICE
# ============================================================

class SpeechToTextService:
    """
    Background speech recognition service for English, Hindi and Marathi.
    """

    def __init__(
        self,
        model_name: str = _cfg("WHISPER_MODEL", "medium"),
        device: str = _cfg("WHISPER_DEVICE", "cuda"),
        language: Optional[str] = None,
        sample_rate: int = _cfg("MIC_SAMPLE_RATE", 16000),
        channels: int = _cfg("MIC_CHANNELS", 1),
        device_index: Optional[int] = _cfg("MIC_DEVICE_INDEX", None),
    ) -> None:

        # ---------------- Whisper ----------------
        self.model_name = model_name

        # If set, language detection is skipped and this language is forced.
        # Leave as None for automatic en/hi/mr detection.
        self.forced_language = language or None

        if device == "cuda" and not torch.cuda.is_available():
            print("[STT] CUDA unavailable. Using CPU.")
            self.device = "cpu"
        else:
            self.device = device

        self._fp16 = self.device == "cuda"
        self.model = None
        self.n_mels = 80

        self.allowed_languages: Tuple[str, ...] = tuple(
            _cfg("STT_ALLOWED_LANGUAGES", ("en", "hi", "mr"))
        )
        self.default_language: str = _cfg("STT_DEFAULT_LANGUAGE", "en")

        prompts = dict(DEFAULT_INITIAL_PROMPTS)
        prompts.update(_cfg("STT_INITIAL_PROMPTS", {}))
        self.initial_prompts = prompts

        beam = _cfg("STT_BEAM_SIZE", 3)
        self.beam_size: Optional[int] = beam if beam and beam > 1 else None

        # Ratio of the 2nd Indic language inside {hi, mr} above which both
        # are decoded and the better one is kept.
        self.indic_second_min: float = _cfg("STT_INDIC_SECOND_MIN", 0.10)

        # ---------------- quality gates ----------------
        self.no_speech_threshold = _cfg("WHISPER_NO_SPEECH_THRESHOLD", 0.60)
        self.logprob_threshold = _cfg("WHISPER_LOGPROB_THRESHOLD", -1.0)
        self.logprob_threshold_indic = _cfg(
            "WHISPER_LOGPROB_THRESHOLD_INDIC", -1.5
        )
        self.compression_threshold = _cfg(
            "WHISPER_COMPRESSION_RATIO_THRESHOLD", 2.4
        )
        self.compression_threshold_indic = _cfg(
            "WHISPER_COMPRESSION_RATIO_THRESHOLD_INDIC", 3.0
        )

        # ---------------- pre-processing ----------------
        self.preprocess_enabled: bool = _cfg("STT_PREPROCESS", True)
        self.highpass_hz: float = _cfg("STT_HIGHPASS_HZ", 80.0)
        self.target_rms: float = _cfg("STT_TARGET_RMS", 0.08)
        self.max_gain: float = _cfg("STT_MAX_GAIN", 20.0)

        # ---------------- microphone ----------------
        self.sample_rate = sample_rate
        self.channels = channels
        self.device_index = device_index

        if self.sample_rate != 16000:
            raise ValueError(
                "Whisper and Silero VAD need MIC_SAMPLE_RATE = 16000"
            )

        # 512 samples @ 16 kHz = 32 ms (Silero block size)
        self.block_frames = 512
        block_seconds = self.block_frames / self.sample_rate

        # ---------------- VAD ----------------
        project_root = Path(__file__).resolve().parent.parent
        default_vad_path = project_root / "models" / "vad" / "silero_vad.onnx"

        self.vad_model_path = _cfg(
            "SILERO_VAD_MODEL_PATH", str(default_vad_path)
        )
        self.vad: Optional[SileroONNXVAD] = None   # created in start()
        self.vad_threshold = _cfg("SILERO_VAD_THRESHOLD", 0.5)
        self.speech_start_frames = _cfg("SILERO_SPEECH_START_FRAMES", 3)
        self.speech_end_frames = _cfg("SILERO_SPEECH_END_FRAMES", 25)
        self.min_speech_frames = _cfg("STT_MIN_SPEECH_FRAMES", 6)

        self.max_recording_duration = _cfg("VAD_MAX_RECORDING_DURATION", 15.0)
        self.min_recording_duration = _cfg("VAD_MIN_RECORDING_DURATION", 0.5)
        self.pre_speech_blocks = max(
            1, int(_cfg("VAD_PRE_SPEECH_DURATION", 0.5) / block_seconds)
        )

        # One utterance at a time.  The microphone is closed from the moment
        # an utterance ends until its transcription is finished, so noise and
        # other people talking during that time are never heard.
        #
        # False: the mic reopens automatically after each transcription.
        # True : the mic stays closed after a transcript until the program
        #        calls resume_listening() (use it while the robot replies, so
        #        ROBO does not hear its own voice).
        self.hold_after_transcript: bool = _cfg(
            "STT_HOLD_AFTER_TRANSCRIPT", False
        )

        self.save_debug_wav: bool = _cfg("STT_SAVE_DEBUG_WAV", True)
        self.debug_wav_path: str = _cfg(
            "STT_DEBUG_WAV_PATH", "/tmp/robo_last_utterance.wav"
        )

        # ---------------- threading ----------------
        self._text_queue: queue.Queue = queue.Queue()
        self._result_queue: queue.Queue = queue.Queue()
        self._audio_queue: queue.Queue = queue.Queue(maxsize=2000)  # ~64 s
        self._utterance_queue: queue.Queue = queue.Queue(maxsize=4)

        self._threads: List[threading.Thread] = []
        self._stream = None
        self._running = threading.Event()
        self._stop_event = threading.Event()
        self._muted = threading.Event()       # closed by the application
        self._busy = threading.Event()        # closed while transcribing
        self._asr_active = threading.Event()  # Whisper is working right now
        self._lock = threading.Lock()
        self._overflow_count = 0

        self.last_result: Optional[TranscriptResult] = None

    # ========================================================
    # MODEL LOADING
    # ========================================================

    def _build_model(self, half: bool):
        """
        Load Whisper on the CPU, optionally convert to fp16, then move it to
        the target device (loading straight onto CUDA would first allocate
        fp32 weights, twice the memory, which matters on an 8 GB Jetson).
        """

        model = whisper.load_model(self.model_name, device="cpu")

        if half:
            model = model.half()

            # Whisper's LayerNorm casts its input to float32 internally, so
            # its own weights must stay float32 or PyTorch raises
            # "expected scalar type Float but found Half".
            for module in model.modules():
                if isinstance(module, torch.nn.LayerNorm):
                    module.float()

        return model.to(self.device)

    def load_model(self) -> None:

        if self.model is not None:
            return

        print(f"[STT] Loading Whisper '{self.model_name}' on {self.device}...")

        start = time.time()

        use_half = self._fp16

        self.model = self._build_model(half=use_half)
        self.n_mels = self.model.dims.n_mels   # 80, or 128 for large-v3/turbo

        print(f"[STT] Whisper loaded in {time.time() - start:.2f}s")

        error = self._warm_up()

        if error is not None and use_half:

            # fp16 weights did not work on this PyTorch build.  Fall back to
            # stock Whisper behaviour: fp32 weights, fp16 maths.
            print(
                f"[STT] fp16 weights failed ({error}). "
                "Reloading with fp32 weights (uses about twice the memory)..."
            )

            self.model = None

            if self.device == "cuda":
                torch.cuda.empty_cache()

            self.model = self._build_model(half=False)
            self.n_mels = self.model.dims.n_mels

            error = self._warm_up()

        if error is not None:
            self.model = None
            raise RuntimeError(f"Whisper failed its warm-up pass: {error}")

    def _warm_up(self) -> Optional[Exception]:
        """
        Run one dummy pass.  Compiles CUDA kernels so the first real
        utterance is not slow, and proves the model really works.
        Returns None on success, or the exception.
        """
        try:
            start = time.time()
            features = self._encode(np.zeros(16000, dtype=np.float32))
            self._decode(features, self.default_language, sample_len=4)
            print(f"[STT] Warm-up done in {time.time() - start:.2f}s")
            return None
        except Exception as error:
            logger.warning("Whisper warm-up failed: %s", error)
            return error

    # ========================================================
    # SERVICE CONTROL
    # ========================================================

    def start(self) -> None:

        with self._lock:

            if self._running.is_set():
                print("[STT] Already running.")
                return

            self.load_model()

            if self.vad is None:
                self.vad = SileroONNXVAD(self.vad_model_path)

            self.vad.reset_states()
            self._stop_event.clear()
            self._muted.clear()
            self._busy.clear()
            self._asr_active.clear()
            self._drain(self._audio_queue)
            self._drain(self._utterance_queue)

            self._open_stream()

            self._running.set()

            self._threads = [
                threading.Thread(
                    target=self._vad_loop, name="ROBO-STT-VAD", daemon=True
                ),
                threading.Thread(
                    target=self._asr_loop, name="ROBO-STT-ASR", daemon=True
                ),
            ]

            for thread in self._threads:
                thread.start()

            logger.info("STT worker started.")

            print()
            print("[STT] Listening...")
            print("[STT] Waiting for human speech.")
            print()

    def stop(self, timeout: float = 5.0) -> None:

        if not self._running.is_set():
            return

        print("[STT] Stopping...")

        self._stop_event.set()

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                logger.exception("Error closing microphone stream.")
            self._stream = None

        for thread in self._threads:
            thread.join(timeout=timeout)

        self._threads = []
        self._running.clear()

        logger.info("STT worker stopped.")
        print("[STT] Stopped.")

    def is_running(self) -> bool:
        return self._running.is_set()

    def mute(self) -> None:
        """Ignore microphone input (call while the robot is speaking)."""
        self._muted.set()
        self._drain(self._audio_queue)

    def unmute(self) -> None:
        """Undo mute().  Does not reopen a mic that is busy transcribing."""
        self._drain(self._audio_queue)
        self._muted.clear()

        if self.is_running() and self.state == "listening":
            print("[STT] Listening...")

    def resume_listening(self) -> None:
        """
        Reopen the microphone for the next utterance.

        Only needed when STT_HOLD_AFTER_TRANSCRIPT is True (call it after the
        robot has finished replying).  Ignored while a transcription is still
        running, so it can never reopen the mic too early.
        """
        if self._asr_active.is_set() or not self._utterance_queue.empty():
            return

        self._drain(self._audio_queue)
        self._busy.clear()
        self._muted.clear()

        if self.is_running():
            print("[STT] Listening...")

    @property
    def state(self) -> str:
        """stopped | listening | processing | waiting | muted"""
        if not self.is_running():
            return "stopped"
        if self._muted.is_set():
            return "muted"
        if self._busy.is_set():
            if self._asr_active.is_set() or not self._utterance_queue.empty():
                return "processing"
            return "waiting"   # transcript delivered, hold mode, mic closed
        return "listening"

    # ========================================================
    # TRANSCRIPT QUEUES
    # ========================================================

    def get_transcript(self) -> Optional[str]:
        """Next transcript as plain text (backwards compatible)."""
        try:
            return self._text_queue.get_nowait()
        except queue.Empty:
            return None

    def get_result(self) -> Optional[TranscriptResult]:
        """Next transcript with language information."""
        try:
            return self._result_queue.get_nowait()
        except queue.Empty:
            return None

    def clear_transcripts(self) -> None:
        self._drain(self._text_queue)
        self._drain(self._result_queue)

    @staticmethod
    def _drain(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    # ========================================================
    # MICROPHONE CAPTURE
    # ========================================================

    def _open_stream(self) -> None:

        import sounddevice as sd   # imported here so --file mode needs no mic

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_frames,
            channels=self.channels,
            dtype="float32",
            device=self.device_index,
            latency="high",
            callback=self._audio_callback,
        )

        self._stream.start()

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        """
        PortAudio thread.  Must be fast: copy the block and return.
        Whisper never runs here, so the mic buffer no longer overflows
        while a transcription is in progress.
        """

        if status and status.input_overflow:
            self._overflow_count += 1

        # Mic closed (transcribing, or muted by the program): discard.
        if self._busy.is_set() or self._muted.is_set():
            return

        block = indata[:, 0] if indata.shape[1] == 1 else indata.mean(axis=1)
        block = np.array(block, dtype=np.float32, copy=True)

        try:
            self._audio_queue.put_nowait(block)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()   # drop oldest
                self._audio_queue.put_nowait(block)
            except (queue.Empty, queue.Full):
                pass

    # ========================================================
    # VAD LOOP  (utterance segmentation)
    # ========================================================

    def _make_segmenter(self) -> UtteranceSegmenter:
        return UtteranceSegmenter(
            vad=self.vad,
            threshold=self.vad_threshold,
            start_frames=self.speech_start_frames,
            end_frames=self.speech_end_frames,
            min_speech_frames=self.min_speech_frames,
            pre_blocks=self.pre_speech_blocks,
            max_blocks=int(
                self.max_recording_duration
                * self.sample_rate / self.block_frames
            ),
        )

    def _vad_loop(self) -> None:

        segmenter = self._make_segmenter()
        reported_overflows = 0

        try:
            while not self._stop_event.is_set():

                try:
                    block = self._audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if self._overflow_count != reported_overflows:
                    reported_overflows = self._overflow_count
                    logger.warning(
                        "Microphone overflow (total %d).", reported_overflows
                    )

                if self._muted.is_set() or self._busy.is_set():
                    if segmenter.dirty:
                        segmenter.reset()
                    continue

                utterance = segmenter.feed(block)

                if utterance is None:
                    continue

                # Close the microphone NOW.  Anything captured from here
                # until the transcription is done is thrown away.
                self._busy.set()
                self._drain(self._audio_queue)
                print("[STT] Mic closed while transcribing.")

                self._submit_utterance(utterance)

        except Exception:
            logger.exception("STT VAD loop crashed.")
            print("[STT] VAD worker error.")

    # ========================================================
    # ONE-SHOT LISTENING  (turn-based use: wake word -> ask -> answer)
    # ========================================================

    def listen_once(
        self,
        wait_for_speech: float = 8.0,
        should_stop=None,
    ) -> Optional[TranscriptResult]:
        """
        Open the microphone, wait for ONE utterance, CLOSE the microphone,
        then transcribe it.

        Because the stream is closed before Whisper runs (and stays closed
        until the program calls listen_once() again), nothing said or heard
        during transcription, thinking or the robot's reply is captured.

        wait_for_speech : give up (return None) if nobody starts speaking
                          within this many seconds.  Once speech has begun
                          the utterance is always recorded to its end.
        should_stop     : optional callable; return True to abort quickly.

        Returns a TranscriptResult, or None (no speech / rejected audio).
        Do not call while the background service (start()) is running.
        """

        if self.is_running():
            raise RuntimeError(
                "listen_once() cannot be used while start() is running"
            )

        self.load_model()

        if self.vad is None:
            self.vad = SileroONNXVAD(self.vad_model_path)

        segmenter = self._make_segmenter()
        segmenter.reset()

        import sounddevice as sd   # imported here so --file mode needs no mic

        utterance = None
        deadline = time.monotonic() + wait_for_speech

        print("[STT] Listening...")

        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_frames,
            channels=self.channels,
            dtype="float32",
            device=self.device_index,
            latency="high",
        ) as stream:

            while True:

                if should_stop is not None and should_stop():
                    return None

                data, _overflowed = stream.read(self.block_frames)

                block = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
                block = np.asarray(block, dtype=np.float32)

                utterance = segmenter.feed(block)

                if utterance is not None:
                    break

                if not segmenter.active and time.monotonic() >= deadline:
                    print("[STT] No speech heard.")
                    return None

        # The microphone stream is closed here.
        print("[STT] Mic closed, transcribing...")

        if self.save_debug_wav:
            self._save_debug_wav(utterance)

        result = self.transcribe_array(utterance)

        if result is not None:
            self.last_result = result

        return result

    def _submit_utterance(self, utterance: np.ndarray) -> None:
        try:
            self._utterance_queue.put_nowait(utterance)
        except queue.Full:
            try:
                self._utterance_queue.get_nowait()
                print("[STT] ASR is behind, dropping oldest utterance.")
            except queue.Empty:
                pass
            try:
                self._utterance_queue.put_nowait(utterance)
            except queue.Full:
                pass

    # ========================================================
    # ASR LOOP  (Whisper runs here, never in the mic thread)
    # ========================================================

    def _asr_loop(self) -> None:

        while not self._stop_event.is_set():

            try:
                utterance = self._utterance_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            self._asr_active.set()
            published = False

            try:
                if self.save_debug_wav:
                    self._save_debug_wav(utterance)

                result = self.transcribe_array(utterance)

                if result is not None:
                    self.last_result = result
                    self._text_queue.put(result.text)
                    self._result_queue.put(result)
                    published = True

            except Exception:
                logger.exception("Transcription failed.")

            finally:
                self._asr_active.clear()
                self._finish_turn(published)

    def _finish_turn(self, published: bool) -> None:
        """Transcription is done: decide whether to reopen the microphone."""

        if published and self.hold_after_transcript:
            print("[STT] Mic stays closed until resume_listening().")
            return

        # Discard anything that slipped into the queue meanwhile, then reopen.
        self._drain(self._audio_queue)
        self._busy.clear()

        if not self._muted.is_set():
            print("[STT] Listening...")

    def _save_debug_wav(self, audio: np.ndarray) -> None:
        try:
            from scipy.io.wavfile import write

            pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
            write(self.debug_wav_path, self.sample_rate, pcm)
        except Exception as error:
            logger.warning("Could not save debug wav: %s", error)

    # ========================================================
    # WHISPER HELPERS
    # ========================================================

    def _encode(self, audio: np.ndarray):
        """Run the Whisper encoder once; reused by LID and decoding."""

        audio = whisper.pad_or_trim(np.asarray(audio, dtype=np.float32))

        mel = whisper.log_mel_spectrogram(
            audio, n_mels=self.n_mels, device=self.device
        )

        if self._fp16:
            mel = mel.half()

        with torch.no_grad():
            return self.model.encoder(mel.unsqueeze(0))

    def _identify_language(
        self, features
    ) -> Tuple[str, Dict[str, float], Dict[str, float]]:
        """
        Language ID restricted to the allowed set.

        Whisper's raw detector picks from ~99 languages and often answers
        Urdu / Punjabi / Nepali for Hindi.  Only en / hi / mr are valid
        here, so the probabilities are re-normalised over those.
        """

        with torch.no_grad():
            _, probs = self.model.detect_language(features)

        raw: Dict[str, float] = probs[0]

        top_raw = sorted(raw.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print(
            "[STT] Whisper LID (raw top 3): "
            + ", ".join(f"{k}={v:.2f}" for k, v in top_raw)
        )

        subset = {
            lang: float(raw.get(lang, 0.0)) for lang in self.allowed_languages
        }
        total = sum(subset.values())

        if total <= 1e-9:
            return self.default_language, {}, raw

        normalised = {k: v / total for k, v in subset.items()}
        best = max(normalised, key=normalised.get)

        return best, normalised, raw

    def _decode(
        self,
        features,
        language: str,
        sample_len: Optional[int] = None,
    ):
        options = whisper.DecodingOptions(
            task="transcribe",
            language=language,
            temperature=0.0,
            beam_size=self.beam_size,
            sample_len=sample_len,
            prompt=self.initial_prompts.get(language) or None,
            suppress_blank=True,
            without_timestamps=True,
            fp16=self._fp16,
        )

        results = whisper.decode(self.model, features, options)

        return results[0] if isinstance(results, list) else results

    # ========================================================
    # TEXT HELPERS
    # ========================================================

    @staticmethod
    def _clean_text(text: str) -> str:
        text = unicodedata.normalize("NFC", text or "")
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _words(text: str) -> List[str]:
        return WORD_RE.findall(text.lower())

    @classmethod
    def _marker_votes(cls, text: str) -> Tuple[int, int]:
        """Return (marathi_votes, hindi_votes) for a Devanagari text."""
        words = cls._words(text)
        return (
            sum(w in MARATHI_MARKERS for w in words),
            sum(w in HINDI_MARKERS for w in words),
        )

    @classmethod
    def _is_repetitive_text(cls, text: str) -> bool:

        words = cls._words(text)

        if len(words) < 4:
            return False

        consecutive = 1

        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                consecutive += 1
                if consecutive >= 3:
                    return True
            else:
                consecutive = 1

        if len(words) >= 6 and len(set(words)) / len(words) < 0.40:
            return True

        for size in (2, 3, 4):

            if len(words) < size * 2:
                continue

            phrases = [
                tuple(words[i:i + size])
                for i in range(len(words) - size + 1)
            ]

            if len(phrases) > 2 and len(set(phrases)) / len(phrases) < 0.55:
                return True

        return False

    @staticmethod
    def _is_prompt_echo(text: str, prompt: Optional[str]) -> bool:
        """True when Whisper just parrots the prompt on silence/noise."""

        if not prompt:
            return False

        def norm(s: str) -> str:
            return " ".join(WORD_RE.findall(s.lower()))

        t, p = norm(text), norm(prompt)

        if not t or not p:
            return False

        # Only reject near-complete copies, so that a visitor who simply says
        # "नमस्कार" (a fragment of the prompt) is still accepted.
        return (t in p and len(t) >= 0.8 * len(p)) or (
            p in t and len(p) >= 0.8 * len(t)
        )

    @staticmethod
    def _script_ok(text: str, language: str) -> bool:
        if language not in ("hi", "mr"):
            return True
        dev = len(DEVANAGARI_RE.findall(text))
        lat = len(LATIN_RE.findall(text))
        return dev >= lat

    # ========================================================
    # CANDIDATE SELECTION / QUALITY GATES
    # ========================================================

    def _choose_hi_or_mr(self, cand_hi, cand_mr) -> str:
        """
        Pick between a Hindi-forced and a Marathi-forced decode of the same
        audio.  Function words (आहे/नाही/काय... vs है/नहीं/क्या...) are a far
        stronger signal than log-probabilities, which are comparable across
        languages only roughly.
        """

        mr_a, hi_a = self._marker_votes(cand_hi.text)
        mr_b, hi_b = self._marker_votes(cand_mr.text)

        evidence = (mr_a + mr_b) - (hi_a + hi_b)

        print(
            f"[STT] hi/mr candidates: marker evidence={evidence:+d}, "
            f"logprob hi={cand_hi.avg_logprob:.2f} "
            f"mr={cand_mr.avg_logprob:.2f}"
        )

        if evidence > 0:
            return "mr"
        if evidence < 0:
            return "hi"

        return "hi" if cand_hi.avg_logprob >= cand_mr.avg_logprob else "mr"

    def _reject_reason(self, result, language: str, text: str) -> Optional[str]:

        indic = language in ("hi", "mr")

        if not text:
            return "no transcript"

        if len(text) < 2:
            return "transcript too short"

        no_speech = float(result.no_speech_prob)
        logprob = float(result.avg_logprob)

        logprob_limit = (
            self.logprob_threshold_indic if indic else self.logprob_threshold
        )
        compression_limit = (
            self.compression_threshold_indic
            if indic else self.compression_threshold
        )

        if not math.isnan(no_speech) and no_speech > self.no_speech_threshold:
            if math.isnan(logprob) or logprob < logprob_limit:
                return f"noise/silence (no_speech={no_speech:.2f})"
            if no_speech > 0.9:
                return f"noise/silence (no_speech={no_speech:.2f})"

        if not math.isnan(logprob) and logprob < logprob_limit:
            return f"low confidence (logprob={logprob:.2f})"

        ratio = float(result.compression_ratio)

        if not math.isnan(ratio) and ratio > compression_limit:
            return f"repetitive output (compression={ratio:.2f})"

        if self._is_repetitive_text(text):
            return "repetitive transcript"

        lowered = text.lower()

        if any(phrase in lowered for phrase in HALLUCINATION_PHRASES):
            return "known hallucination"

        if self._is_prompt_echo(text, self.initial_prompts.get(language)):
            return "prompt echo"

        return None

    # ========================================================
    # PUBLIC: TRANSCRIBE A NUMPY ARRAY
    # ========================================================

    def transcribe_array(
        self, audio: np.ndarray
    ) -> Optional[TranscriptResult]:
        """
        Transcribe one complete utterance (16 kHz mono float32).
        Used by the live loop and by the --file test mode.
        """

        if self.model is None:
            self.load_model()

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)

        if audio.size == 0:
            return None

        duration = len(audio) / self.sample_rate

        if duration < self.min_recording_duration:
            print("[STT] Audio too short.")
            return None

        print(f"[STT] Audio duration: {duration:.2f}s")
        print(f"[STT] Audio peak: {float(np.max(np.abs(audio))):.4f}")

        started = time.time()

        if self.preprocess_enabled:
            audio = preprocess_audio(
                audio,
                self.sample_rate,
                highpass_hz=self.highpass_hz,
                target_rms=self.target_rms,
                max_gain=self.max_gain,
            )

        features = self._encode(audio)

        # ---------------- language ----------------
        language_probs: Dict[str, float] = {}

        if self.forced_language:
            language = self.forced_language
            confidence = 1.0
            print(f"[STT] Forced language: {language}")
        else:
            language, language_probs, _ = self._identify_language(features)
            confidence = language_probs.get(language, 0.0)

            print(
                "[STT] Language: "
                f"{language} ({confidence:.2f})  "
                + " ".join(f"{k}={v:.2f}" for k, v in language_probs.items())
            )

        # ---------------- decode ----------------
        print("[STT] Transcribing...")

        decoded = None

        indic_pair = {"hi", "mr"}.issubset(self.allowed_languages)
        ambiguous = False

        if (
            indic_pair
            and not self.forced_language
            and language in ("hi", "mr")
        ):
            pair_total = language_probs.get("hi", 0) + language_probs.get("mr", 0)
            other = "mr" if language == "hi" else "hi"
            ratio = language_probs.get(other, 0.0) / pair_total if pair_total else 0
            ambiguous = ratio >= self.indic_second_min

        if ambiguous:
            print("[STT] Hindi/Marathi ambiguous, decoding both.")
            cand_hi = self._decode(features, "hi")
            cand_mr = self._decode(features, "mr")
            language = self._choose_hi_or_mr(cand_hi, cand_mr)
            decoded = cand_hi if language == "hi" else cand_mr
        else:
            decoded = self._decode(features, language)

        text = self._clean_text(decoded.text)

        elapsed = time.time() - started

        print(
            f"[STT] no_speech={decoded.no_speech_prob:.2f}, "
            f"logprob={decoded.avg_logprob:.2f}"
        )

        reason = self._reject_reason(decoded, language, text)

        if reason:
            print(f"[STT] Rejected: {reason}  (text was: {text!r})")
            return None

        script_ok = self._script_ok(text, language)

        if not script_ok:
            print(
                "[STT] Warning: Hindi/Marathi text came out in Latin script."
            )

        print(f"[STT] Heard [{language}]: {text}")
        print(f"[STT] Time: {elapsed:.2f}s")

        return TranscriptResult(
            text=text,
            language=language,
            language_confidence=float(confidence),
            avg_logprob=float(decoded.avg_logprob),
            no_speech_prob=float(decoded.no_speech_prob),
            audio_seconds=duration,
            latency_seconds=elapsed,
            script_ok=script_ok,
            language_probs=language_probs,
        )

    # ========================================================
    # STATUS
    # ========================================================

    def get_status(self) -> dict:
        return {
            "running": self.is_running(),
            "state": self.state,
            "device": self.device,
            "model": self.model_name,
            "languages": self.allowed_languages,
            "forced_language": self.forced_language,
            "last_language": (
                self.last_result.language if self.last_result else None
            ),
            "vad_model": self.vad_model_path,
            "vad_threshold": self.vad_threshold,
            "mic_overflows": self._overflow_count,
        }


# ============================================================
# COMMAND LINE: LIVE TEST OR OFFLINE FILE TEST
# ============================================================

def _load_wav_16k_mono(path: str) -> np.ndarray:

    from math import gcd
    from scipy.io import wavfile

    rate, data = wavfile.read(os.path.expanduser(path))

    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)

    if data.ndim > 1:
        data = data.mean(axis=1)

    if rate != 16000:
        g = gcd(rate, 16000)
        data = signal.resample_poly(data, 16000 // g, rate // g)

    return data.astype(np.float32)


def _main() -> None:

    parser = argparse.ArgumentParser(description="ROBO speech-to-text test")
    parser.add_argument("--file", nargs="+", help="transcribe wav file(s) "
                        "instead of using the microphone")
    parser.add_argument("--model", help="whisper model: small, medium, turbo...")
    parser.add_argument("--language", choices=["en", "hi", "mr"],
                        help="force a language (skip detection)")
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument(
        "--reply-seconds", type=float, default=3.0,
        help="live test only: pretend ROBO speaks its reply for this many "
             "seconds (mic closed) before listening again. Used when "
             "STT_HOLD_AFTER_TRANSCRIPT is True. Default 3.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    kwargs = {}
    if args.model:
        kwargs["model_name"] = args.model
    if args.device:
        kwargs["device"] = args.device
    if args.language:
        kwargs["language"] = args.language

    stt = SpeechToTextService(**kwargs)

    # ------------------------------------------------ offline file mode
    if args.file:

        stt.load_model()

        for path in args.file:
            print()
            print("=" * 60)
            print(path)
            print("=" * 60)

            result = stt.transcribe_array(_load_wav_16k_mono(path))

            print()
            print(">>> RESULT:", result.text if result else "(nothing)")
            if result:
                print(">>> LANGUAGE:", result.language)

        return

    # ------------------------------------------------ live microphone mode
    try:
        stt.start()

        print("=" * 60)
        print("ROBO SPEECH TEST  (English / Hindi / Marathi)")
        print("Speak normally.  Press Ctrl+C to stop.")
        print("=" * 60)

        while True:
            result = stt.get_result()

            if result:
                print()
                print(f">>> [{result.language}] {result.text}")
                print()

                # In a real program this is where ROBO would ask the LLM and
                # speak the answer.  The mic is closed for all of it.  Here
                # we only simulate the speaking time, then reopen the mic.
                if stt.hold_after_transcript:
                    print(
                        f"[TEST] ROBO is 'speaking' for "
                        f"{args.reply_seconds:.1f}s (mic closed)..."
                    )
                    time.sleep(args.reply_seconds)
                    stt.resume_listening()

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n[STT] Stopping...")

    finally:
        stt.stop()


if __name__ == "__main__":
    _main()