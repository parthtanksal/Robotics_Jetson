"""
wake_word_test.py
=================

Standalone OpenWakeWord microphone test for Aira.

Current test wake word:
    "Hey Jarvis"

This verifies:
    ReSpeaker microphone
        ↓
    16 kHz mono audio
        ↓
    OpenWakeWord
        ↓
    Wake-word detection

Later, the Hey Jarvis model will be replaced with a
custom-trained "Hey Aira" model.
"""

import sys
import time
import numpy as np
import sounddevice as sd

from openwakeword.model import Model

import config


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = config.MIC_SAMPLE_RATE
CHANNELS = config.MIC_CHANNELS
DEVICE = config.MIC_DEVICE_INDEX

# OpenWakeWord expects audio chunks of 1280 samples.
CHUNK_SIZE = 1280

# Test model.
WAKE_MODEL = "hey_jarvis"

# Detection confidence.
#
# Start at 0.50.
# Increase if there are false triggers.
WAKE_THRESHOLD = 0.50

# Prevent repeated detection immediately after waking.
COOLDOWN_SECONDS = 3.0


# ============================================================
# OPENWAKEWORD INITIALIZATION
# ============================================================

print("\nLoading OpenWakeWord...")

model = Model(
    wakeword_models=[WAKE_MODEL]
)

print("OpenWakeWord loaded successfully.")
print(f"Listening for: {WAKE_MODEL}")
print(f"Sample rate: {SAMPLE_RATE} Hz")
print(f"Channels: {CHANNELS}")
print(f"Threshold: {WAKE_THRESHOLD}")
print("\nSay: Hey Jarvis\n")


# ============================================================
# AUDIO CALLBACK
# ============================================================

last_detection_time = 0.0


def audio_callback(indata, frames, time_info, status):
    """
    Receives microphone audio continuously.
    """

    global last_detection_time

    if status:
        print(f"Audio status: {status}", file=sys.stderr)

    # Convert float32 microphone samples to int16.
    audio = indata[:, 0]

    audio_int16 = (
        np.clip(audio, -1.0, 1.0) * 32767
    ).astype(np.int16)

    # Run wake-word prediction.
    prediction = model.predict(audio_int16)

    # Get confidence for Hey Jarvis.
    score = prediction.get(WAKE_MODEL, 0.0)

    current_time = time.time()

    # Print meaningful confidence values.
    if score > 0.10:
        print(
            f"\rWake confidence: {score:.3f}",
            end="",
            flush=True,
        )

    # Wake detected.
    if (
        score >= WAKE_THRESHOLD
        and
        current_time - last_detection_time
        >= COOLDOWN_SECONDS
    ):

        last_detection_time = current_time

        print("\n")
        print("=" * 50)
        print("WAKE WORD DETECTED!")
        print("HEY JARVIS")
        print("=" * 50)
        print()


# ============================================================
# MAIN
# ============================================================

def main():

    print("Starting microphone...")
    print("Press Ctrl+C to stop.\n")

    try:

        with sd.InputStream(
            device=DEVICE,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            callback=audio_callback,
        ):

            while True:
                time.sleep(0.1)

    except KeyboardInterrupt:

        print("\n\nStopping wake-word detector...")

    except Exception as error:

        print("\nWake-word test failed:")
        print(error)

        raise


if __name__ == "__main__":
    main()