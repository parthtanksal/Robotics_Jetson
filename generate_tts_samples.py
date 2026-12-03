"""
generate_tts_samples.py
========================
Generates WAV files for all language/style combinations + interactive mode.

Run:
    python3 generate_tts_samples.py           # generate all samples
    python3 generate_tts_samples.py --interactive  # type text, get WAV

Output folder: tts_samples/
"""

import os
import sys
import argparse
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── patch sounddevice BEFORE importing TextToSpeech ──────────────────────────
import sounddevice as sd

_captured = {"audio": None}

def _fake_play(data, *a, **kw):
    _captured["audio"] = np.array(data)
def _fake_wait(): pass
def _fake_stop(): pass

sd.play = _fake_play
sd.wait = _fake_wait
sd.stop = _fake_stop

# ── import TTS ────────────────────────────────────────────────────────────────
from audio.text_to_speech import TextToSpeech

OUT_DIR = "tts_samples"
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLES = [
    ("english_normal",  "Hello! I am your robot assistant. How can I help you today?", "english", "normal"),
    ("english_excited", "Great news! The task is complete!",                            "english", "excited"),
    ("english_soft",    "I didn't quite catch that, could you repeat?",                 "english", "soft"),
    ("hindi_normal",    "नमस्ते! मैं आपका रोबोट सहायक हूँ।",                            "hindi",   "normal"),
    ("hindi_excited",   "बहुत अच्छा! काम पूरा हो गया!",                                  "hindi",   "excited"),
    ("hindi_soft",      "माफ कीजिए, मुझे समझ नहीं आया।",                                "hindi",   "soft"),
    ("marathi_normal",  "नमस्कार! मी तुमचा रोबो सहाय्यक आहे।",                          "marathi", "normal"),
    ("marathi_excited", "छान! काम झाले!",                                                "marathi", "excited"),
    ("marathi_soft",    "माफ करा, मला समजले नाही.",                                     "marathi", "soft"),
]

def save_wav(filename, lang, style):
    """Save captured audio to WAV. Returns True on success."""
    if _captured["audio"] is None:
        print(f"  ✗ {filename}.wav   FAILED — no audio produced")
        return False
    audio = _captured["audio"]
    if audio.ndim > 1:
        audio = audio.squeeze()
    path = os.path.join(OUT_DIR, f"{filename}.wav")
    sf.write(path, audio, 22050)
    dur = len(audio) / 22050
    print(f"  ✓ {filename}.wav   ({dur:.2f}s)  [{lang}/{style}]")
    return True

def speak_and_save(tts, text, lang, style, filename):
    """Speak text and save resulting audio to WAV file."""
    _captured["audio"] = None
    tts.speak(text, lang=lang, tts_style=style, blocking=True)
    save_wav(filename, lang, style)

def run_interactive(tts):
    """Interactive mode — type text, choose language, get WAV file."""
    print("\nInteractive mode — type text to generate WAV files.")
    print("Language: en=English  hi=Hindi  mr=Marathi  q=Quit\n")
    counter = 1
    while True:
        try:
            text = input("Text: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() == "q":
            break

        lang_input = input("Lang (en/hi/mr) [en]: ").strip().lower() or "en"
        lang_map = {"en": "english", "hi": "hindi", "mr": "marathi"}
        lang = lang_map.get(lang_input, "english")

        style_input = input("Style (normal/excited/soft/slow/fast) [normal]: ").strip().lower() or "normal"
        style = style_input if style_input in ("normal","excited","soft","slow","fast") else "normal"

        filename = f"custom_{counter:03d}_{lang}_{style}"
        speak_and_save(tts, text, lang, style, filename)
        print(f"  → saved as {OUT_DIR}/{filename}.wav\n")
        counter += 1

def run_batch(tts):
    """Generate all predefined samples."""
    print(f"Generating {len(SAMPLES)} sample files...\n")
    for filename, text, lang, style in SAMPLES:
        speak_and_save(tts, text, lang, style, filename)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode: type text to generate WAV")
    args = parser.parse_args()

    config = {
        "AUDIO_SAMPLE_RATE": 22050,
        "TTS_USE_KOKORO": True,
        "TTS_USE_PARLER": True,
        "TTS_USE_PIPER":  False,
        "TTS_USE_EDGE":   True,
    }

    print("Loading TTS engines (may take 30–90s first time)...")
    tts = TextToSpeech(config)
    tts.warmup()
    print(f"Ready. WAV files will be saved to ./{OUT_DIR}/\n")

    if args.interactive:
        run_interactive(tts)
    else:
        run_batch(tts)
        if input("\nAlso run interactive mode? (y/n): ").strip().lower() == "y":
            run_interactive(tts)

    tts.shutdown()
    print(f"\nDone! Copy files to your PC:")
    print(f"  scp -r robo_core@<jetson-ip>:/home/robo_core/Desktop/test/{OUT_DIR} ./")

if __name__ == "__main__":
    main()