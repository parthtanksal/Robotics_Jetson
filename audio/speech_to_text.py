"""
audio/speech_to_text.py
=======================

ROBO Speech-to-Text Service

Pipeline:

    ReSpeaker Microphone
            ↓
    SoundDevice audio capture
            ↓
    Silero VAD ONNX Runtime
            ↓
    Speech start confirmation
            ↓
    Complete utterance recording
            ↓
    Speech end detection
            ↓
    Whisper GPU transcription
            ↓
    Language detection
            ↓
    Hallucination / repetition filtering
            ↓
    Transcript Queue

Designed for:
    NVIDIA Jetson Orin Nano
    JetPack 6.2
    CUDA 12.6
    PyTorch CUDA
    Whisper
    ONNX Runtime
"""

from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import sounddevice as sd
import torch
import whisper

import config


logger = logging.getLogger(__name__)


# ============================================================
# SILERO ONNX VAD
# ============================================================

class SileroONNXVAD:
    """
    Direct Silero VAD ONNX Runtime implementation.

    This avoids:
        silero-vad Python package
        torchaudio
        PyTorch binary compatibility issues

    Input:
        16 kHz mono float32 audio

    Output:
        speech probability between 0.0 and 1.0
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_path: str,
    ) -> None:

        self.model_path = model_path

        if not os.path.exists(
            self.model_path
        ):
            raise FileNotFoundError(
                f"Silero VAD model not found:\n"
                f"{self.model_path}"
            )

        print(
            "[STT] Loading Silero ONNX VAD..."
        )

        self.session = ort.InferenceSession(
            self.model_path,
            providers=[
                "CPUExecutionProvider"
            ],
        )

        self.reset_states()

        print(
            "[STT] Silero ONNX VAD loaded."
        )

    def reset_states(self) -> None:
        """
        Reset recurrent VAD state.
        """

        self.state = np.zeros(
            (
                2,
                1,
                128,
            ),
            dtype=np.float32,
        )

        self.context = np.zeros(
            (
                1,
                64,
            ),
            dtype=np.float32,
        )

    def __call__(
        self,
        audio: np.ndarray,
    ) -> float:
        """
        Return speech probability.

        Silero VAD expects exactly 512
        samples at 16 kHz.
        """

        audio = np.asarray(
            audio,
            dtype=np.float32,
        )

        if audio.ndim > 1:

            audio = np.mean(
                audio,
                axis=-1,
            )

        # Silero ONNX model expects
        # exactly 512 samples.
        if len(audio) < 512:

            audio = np.pad(
                audio,
                (
                    0,
                    512 - len(audio),
                ),
            )

        elif len(audio) > 512:

            audio = audio[
                -512:
            ]

        audio = audio.reshape(
            1,
            -1,
        )

        # Add previous context.
        input_audio = np.concatenate(
            (
                self.context,
                audio,
            ),
            axis=1,
        ).astype(
            np.float32
        )

        ort_inputs = {
            "input": input_audio,
            "state": self.state,
            "sr": np.array(
                self.SAMPLE_RATE,
                dtype=np.int64,
            ),
        }

        outputs = self.session.run(
            None,
            ort_inputs,
        )

        probability = float(
            outputs[0][0][0]
        )

        self.state = outputs[1]

        # Keep latest context.
        self.context = audio[
            :,
            -64:
        ]

        return probability


# ============================================================
# SPEECH TO TEXT SERVICE
# ============================================================

class SpeechToTextService:
    """
    Background speech recognition service.

    The microphone continuously listens.

    Silero VAD determines when actual
    speech starts and ends.

    Whisper runs only after a complete
    utterance has been captured.
    """

    def __init__(
        self,
        model_name: str = config.WHISPER_MODEL,
        device: str = config.WHISPER_DEVICE,
        language: Optional[str] = None,
        sample_rate: int = config.MIC_SAMPLE_RATE,
        channels: int = config.MIC_CHANNELS,
        device_index: Optional[int] = config.MIC_DEVICE_INDEX,
    ) -> None:

        # ====================================================
        # WHISPER
        # ====================================================

        self.model_name = model_name

        # None means automatic language detection.
        self.language = language

        if (
            device == "cuda"
            and
            not torch.cuda.is_available()
        ):

            print(
                "[STT] CUDA unavailable. "
                "Using CPU."
            )

            self.device = "cpu"

        else:

            self.device = device

        self.model = None

        # ====================================================
        # MICROPHONE
        # ====================================================

        self.sample_rate = sample_rate

        self.channels = channels

        self.device_index = device_index

        self.block_duration = getattr(
            config,
            "MIC_BLOCK_DURATION",
            0.032,
        )

        # IMPORTANT:
        #
        # 512 samples at 16 kHz = 32 ms.
        #
        # This is the ideal input block
        # size for Silero VAD.
        self.block_frames = 512

        # ====================================================
        # SILERO VAD
        # ====================================================

        project_root = (
            Path(__file__)
            .resolve()
            .parent
            .parent
        )

        default_vad_path = (
            project_root
            / "models"
            / "vad"
            / "silero_vad.onnx"
        )

        self.vad_model_path = getattr(
            config,
            "SILERO_VAD_MODEL_PATH",
            str(default_vad_path),
        )

        self.vad = SileroONNXVAD(
            self.vad_model_path
        )

        self.vad_threshold = getattr(
            config,
            "SILERO_VAD_THRESHOLD",
            0.5,
        )

        # Number of consecutive VAD frames
        # required before confirming speech.
        self.speech_start_frames = getattr(
            config,
            "SILERO_SPEECH_START_FRAMES",
            3,
        )

        # Number of consecutive non-speech
        # frames required to confirm silence.
        self.speech_end_frames = getattr(
            config,
            "SILERO_SPEECH_END_FRAMES",
            25,
        )

        # ====================================================
        # UTTERANCE SETTINGS
        # ====================================================

        self.max_recording_duration = getattr(
            config,
            "VAD_MAX_RECORDING_DURATION",
            15.0,
        )

        self.min_recording_duration = getattr(
            config,
            "VAD_MIN_RECORDING_DURATION",
            0.5,
        )

        self.pre_speech_duration = getattr(
            config,
            "VAD_PRE_SPEECH_DURATION",
            0.5,
        )

        self.pre_speech_blocks = max(
            1,
            int(
                self.pre_speech_duration
                /
                (512 / 16000)
            ),
        )

        # ====================================================
        # WHISPER FILTERS
        # ====================================================

        self.whisper_no_speech_threshold = getattr(
            config,
            "WHISPER_NO_SPEECH_THRESHOLD",
            0.60,
        )

        self.whisper_logprob_threshold = getattr(
            config,
            "WHISPER_LOGPROB_THRESHOLD",
            -1.0,
        )

        self.whisper_compression_ratio_threshold = (
            getattr(
                config,
                "WHISPER_COMPRESSION_RATIO_THRESHOLD",
                2.0,
            )
        )

        # ====================================================
        # THREADING
        # ====================================================

        self._transcript_queue: queue.Queue = (
            queue.Queue()
        )

        self._thread: Optional[
            threading.Thread
        ] = None

        self._running = threading.Event()

        self._stop_event = threading.Event()

        self._lock = threading.Lock()

    # ========================================================
    # MODEL LOADING
    # ========================================================

    def load_model(
        self,
    ) -> None:

        if self.model is not None:

            return

        print(
            f"[STT] Loading Whisper "
            f"'{self.model_name}' "
            f"on {self.device}..."
        )

        start_time = time.time()

        self.model = whisper.load_model(
            self.model_name,
            device=self.device,
        )

        elapsed = (
            time.time()
            -
            start_time
        )

        print(
            f"[STT] Whisper loaded "
            f"in {elapsed:.2f}s"
        )

    # ========================================================
    # SERVICE CONTROL
    # ========================================================

    def start(
        self,
    ) -> None:

        with self._lock:

            if self._running.is_set():

                print(
                    "[STT] Already running."
                )

                return

            self.load_model()

            self.vad.reset_states()

            self._stop_event.clear()

            self._running.set()

            self._thread = threading.Thread(
                target=self._worker_loop,
                name="ROBO-STT",
                daemon=True,
            )

            self._thread.start()

    def stop(
        self,
        timeout: float = 5.0,
    ) -> None:

        if not self._running.is_set():

            return

        print(
            "[STT] Stopping..."
        )

        self._stop_event.set()

        if self._thread is not None:

            self._thread.join(
                timeout=timeout
            )

        self._thread = None

        self._running.clear()

        print(
            "[STT] Stopped."
        )

    def is_running(
        self,
    ) -> bool:

        return self._running.is_set()

    # ========================================================
    # TRANSCRIPT QUEUE
    # ========================================================

    def get_transcript(
        self,
    ) -> Optional[str]:

        try:

            return (
                self._transcript_queue
                .get_nowait()
            )

        except queue.Empty:

            return None

    def clear_transcripts(
        self,
    ) -> None:

        while True:

            try:

                (
                    self._transcript_queue
                    .get_nowait()
                )

            except queue.Empty:

                break

    # ========================================================
    # AUDIO HELPERS
    # ========================================================

    @staticmethod
    def _to_mono(
        audio: np.ndarray,
    ) -> np.ndarray:

        if audio.ndim > 1:

            audio = np.mean(
                audio,
                axis=1,
            )

        return np.asarray(
            audio,
            dtype=np.float32,
        )

    # ========================================================
    # REPETITION DETECTION
    # ========================================================

    @staticmethod
    def _is_repetitive_text(
        text: str,
    ) -> bool:

        cleaned = re.sub(
            r"[^\w\s]",
            " ",
            text.lower(),
            flags=re.UNICODE,
        )

        words = cleaned.split()

        if len(words) < 4:

            return False

        # Consecutive repeated words.

        consecutive = 1

        for i in range(
            1,
            len(words),
        ):

            if (
                words[i]
                ==
                words[i - 1]
            ):

                consecutive += 1

                if consecutive >= 3:

                    return True

            else:

                consecutive = 1

        # Very low vocabulary diversity.

        if len(words) >= 6:

            diversity = (
                len(set(words))
                /
                len(words)
            )

            if diversity < 0.40:

                return True

        # Repeated phrases.

        for phrase_size in (
            2,
            3,
            4,
        ):

            if (
                len(words)
                <
                phrase_size * 2
            ):

                continue

            phrases = []

            for i in range(
                len(words)
                -
                phrase_size
                +
                1
            ):

                phrases.append(
                    tuple(
                        words[
                            i:
                            i
                            +
                            phrase_size
                        ]
                    )
                )

            if len(phrases) > 2:

                ratio = (
                    len(set(phrases))
                    /
                    len(phrases)
                )

                if ratio < 0.55:

                    return True

        return False

    # ========================================================
    # LANGUAGE DETECTION
    # ========================================================

    def _detect_language(
        self,
        audio: np.ndarray,
    ) -> Optional[str]:

        if self.model is None:

            return None

        try:

            audio = whisper.pad_or_trim(
                audio
            )

            mel = (
                whisper
                .log_mel_spectrogram(
                    audio
                )
                .to(
                    self.device
                )
            )

            _, probabilities = (
                self.model.detect_language(
                    mel
                )
            )

            language = max(
                probabilities,
                key=probabilities.get,
            )

            probability = (
                probabilities[
                    language
                ]
            )

            print(
                f"[STT] Language: "
                f"{language} "
                f"({probability:.2f})"
            )

            return language

        except Exception as error:

            logger.warning(
                "Language detection failed: %s",
                error,
            )

            return None

    # ========================================================
    # TRANSCRIPTION
    # ========================================================

    def _transcribe(
        self,
        audio: np.ndarray,
    ) -> Optional[str]:

        if self.model is None:

            return None

        if audio.size == 0:

            return None

        duration = (
            len(audio)
            /
            self.sample_rate
        )

        if (
            duration
            <
            self.min_recording_duration
        ):

            print(
                "[STT] Audio too short."
            )

            return None

        print(
            "[STT] Detecting language..."
        )

        detected_language = (
            self._detect_language(
                audio
            )
        )

        print(
            "[STT] Transcribing..."
        )

        start_time = time.time()

        try:

            result = (
                self.model.transcribe(

                    audio,

                    language=(
                        detected_language
                        if detected_language
                        else self.language
                    ),

                    task="transcribe",

                    fp16=(
                        self.device
                        ==
                        "cuda"
                    ),

                    verbose=False,

                    condition_on_previous_text=False,

                    temperature=0.0,

                    no_speech_threshold=(
                        self
                        .whisper_no_speech_threshold
                    ),

                    logprob_threshold=(
                        self
                        .whisper_logprob_threshold
                    ),

                    compression_ratio_threshold=(
                        self
                        .whisper_compression_ratio_threshold
                    ),
                )
            )

        except Exception:

            logger.exception(
                "Whisper transcription failed."
            )

            return None

        elapsed = (
            time.time()
            -
            start_time
        )

        text = (
            result.get(
                "text",
                "",
            )
            .strip()
        )

        segments = result.get(
            "segments",
            [],
        )

        # No transcript.

        if not text:

            print(
                "[STT] No transcript."
            )

            return None

        # Repetition filter.

        if self._is_repetitive_text(
            text
        ):

            print(
                "[STT] Repetitive "
                "transcript rejected."
            )

            return None

        # Confidence filtering.

        if segments:

            no_speech_prob = max(
                segment.get(
                    "no_speech_prob",
                    0.0,
                )
                for segment
                in segments
            )

            avg_logprob = (
                sum(
                    segment.get(
                        "avg_logprob",
                        0.0,
                    )
                    for segment
                    in segments
                )
                /
                len(segments)
            )

            print(
                f"[STT] "
                f"no_speech="
                f"{no_speech_prob:.2f}, "
                f"logprob="
                f"{avg_logprob:.2f}"
            )

            if (
                no_speech_prob
                >
                self
                .whisper_no_speech_threshold
            ):

                print(
                    "[STT] Noise/silence "
                    "rejected."
                )

                return None

            if (
                avg_logprob
                <
                self
                .whisper_logprob_threshold
            ):

                print(
                    "[STT] Low confidence "
                    "rejected."
                )

                return None

        if len(text) < 2:

            return None

        print(
            f"[STT] Heard: "
            f"{text}"
        )

        print(
            f"[STT] Time: "
            f"{elapsed:.2f}s"
        )

        return text

    # ========================================================
    # MAIN MICROPHONE LOOP
    # ========================================================

    def _worker_loop(
        self,
    ) -> None:

        logger.info(
            "STT worker started."
        )

        pre_speech_buffer = deque(
            maxlen=self.pre_speech_blocks
        )

        audio_blocks = []

        speech_active = False

        speech_start_count = 0

        silence_count = 0

        utterance_start_time = None

        try:

            with sd.InputStream(

                samplerate=self.sample_rate,

                blocksize=self.block_frames,

                channels=self.channels,

                dtype="float32",

                device=self.device_index,

            ) as stream:

                print()
                print(
                    "[STT] Listening..."
                )

                print(
                    "[STT] Waiting for "
                    "human speech."
                )

                print()

                while (
                    not self._stop_event.is_set()
                ):

                    block, overflowed = (
                        stream.read(
                            self.block_frames
                        )
                    )

                    if overflowed:

                        logger.warning(
                            "Audio overflow."
                        )

                    mono = self._to_mono(
                        block
                    )

                    # ============================================
                    # VAD
                    # ============================================

                    speech_probability = (
                        self.vad(
                            mono
                        )
                    )

                    is_speech = (
                        speech_probability
                        >=
                        self.vad_threshold
                    )

                    # Optional debugging.
                    #
                    # Uncomment if needed:
                    #
                    # print(
                    #     f"VAD: "
                    #     f"{speech_probability:.2f}"
                    # )

                    # ============================================
                    # WAITING FOR SPEECH
                    # ============================================

                    if not speech_active:

                        pre_speech_buffer.append(
                            mono.copy()
                        )

                        if is_speech:

                            speech_start_count += 1

                        else:

                            speech_start_count = 0

                        # Require consecutive
                        # speech frames.

                        if (
                            speech_start_count
                            >=
                            self
                            .speech_start_frames
                        ):

                            speech_active = True

                            silence_count = 0

                            utterance_start_time = (
                                time.monotonic()
                            )

                            audio_blocks = list(
                                pre_speech_buffer
                            )

                            print(
                                "[STT] Speech started."
                            )

                        continue

                    # ============================================
                    # RECORDING SPEECH
                    # ============================================

                    audio_blocks.append(
                        mono
                    )

                    if is_speech:

                        silence_count = 0

                    else:

                        silence_count += 1

                    elapsed = (
                        time.monotonic()
                        -
                        utterance_start_time
                    )

                    # ============================================
                    # MAXIMUM RECORDING TIME
                    # ============================================

                    reached_maximum = (
                        elapsed
                        >=
                        self
                        .max_recording_duration
                    )

                    # ============================================
                    # SPEECH END
                    # ============================================

                    speech_finished = (
                        silence_count
                        >=
                        self
                        .speech_end_frames
                    )

                    if (
                        speech_finished
                        or
                        reached_maximum
                    ):

                        if reached_maximum:

                            print(
                                "[STT] Maximum "
                                "recording reached."
                            )

                        else:

                            print(
                                "[STT] Speech ended."
                            )

                        utterance = (
                            np.concatenate(
                                audio_blocks
                            )
                        )

                        # ========================================
                        # RESET VAD BEFORE NEXT UTTERANCE
                        # ========================================

                        self.vad.reset_states()

                        # Reset microphone state.

                        pre_speech_buffer.clear()

                        audio_blocks = []

                        speech_active = False

                        speech_start_count = 0

                        silence_count = 0

                        utterance_start_time = None

                        # ========================================
                        # TRANSCRIBE
                        # ========================================

                        text = (
                            self._transcribe(
                                utterance
                            )
                        )

                        if text:

                            self._transcript_queue.put(
                                text
                            )

        except Exception:

            logger.exception(
                "STT worker crashed."
            )

            print(
                "[STT] Worker error."
            )

        finally:

            self._running.clear()

            logger.info(
                "STT worker stopped."
            )

    # ========================================================
    # STATUS
    # ========================================================

    def get_status(
        self,
    ) -> dict:

        return {

            "running": (
                self.is_running()
            ),

            "device": (
                self.device
            ),

            "model": (
                self.model_name
            ),

            "vad_model": (
                self.vad_model_path
            ),

            "vad_threshold": (
                self.vad_threshold
            ),
        }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        ),
    )

    stt = SpeechToTextService()

    try:

        stt.start()

        print()
        print("=" * 60)
        print(
            "ROBO VAD + WHISPER TEST"
        )
        print("=" * 60)
        print(
            "Speak normally."
        )
        print(
            "Press Ctrl+C to stop."
        )
        print("=" * 60)
        print()

        while True:

            transcript = (
                stt.get_transcript()
            )

            if transcript:

                print()
                print(
                    ">>> TRANSCRIPT:"
                )

                print(
                    transcript
                )

                print()

            time.sleep(
                0.05
            )

    except KeyboardInterrupt:

        print(
            "\n[STT] Stopping..."
        )

    finally:

        stt.stop()