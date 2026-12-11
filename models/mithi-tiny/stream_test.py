#added sahil

import re
import time
import queue
import threading

import numpy as np
import sounddevice as sd
import torch

from run import Mithi


SAMPLE_RATE = 24000
GAP_SECONDS = 0.15
START_BUFFER_SENTENCES = 2
LANG = "mr"  

device = "cuda" if torch.cuda.is_available() else "cpu"
tts = Mithi(device=device)

text = (
    "नमस्कार! माझं नाव काइरो आहे. "
    "मी तुम्हाला माहिती शोधण्यात आणि प्रश्नांची उत्तरं देण्यात मदत करू शकतो. "
    "आज तुम्हाला कोणत्या विषयाबद्दल बोलायचं आहे? "
    "तुम्ही एखादा प्रश्न विचारू शकता किंवा एखादं काम सांगू शकता. "
    "मी शक्य तितक्या सोप्या आणि स्पष्ट भाषेत उत्तर देण्याचा प्रयत्न करेन. "
    "चला, सुरुवात करूया!"
)

audio_queue = queue.Queue()
DONE = object()
start_time = time.perf_counter()


def elapsed():
    return time.perf_counter() - start_time


def split_sentences(text):
    """Split at sentence-ending punctuation, keeping punctuation with each sentence."""
    text = " ".join(text.split())
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?।॥])\s+", text)
        if sentence.strip()
    ]


def producer():
    """Synthesize each complete sentence and queue it when ready."""
    try:
        sentences = split_sentences(text)

        for index, sentence in enumerate(sentences, start=1):
            t0 = time.perf_counter()

            audio = tts.synth_sentence(
                sentence,
                lang=LANG,
                voice="satvik",
                seed=0,
            )
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)

            synthesis_time = time.perf_counter() - t0
            audio_duration = len(audio) / SAMPLE_RATE

            print(
                f"[{elapsed():6.2f}s] Generated sentence {index}: "
                f"synthesis={synthesis_time:.2f}s, "
                f"audio={audio_duration:.2f}s"
            )

            audio_queue.put((index, sentence, audio))

    except Exception as exc:
        audio_queue.put(exc)

    finally:
        audio_queue.put(DONE)


def get_next_item():
    """Get the next queued sentence; raise synthesis errors."""
    item = audio_queue.get()

    if isinstance(item, Exception):
        raise item

    return item


def playback():
    producer_thread = threading.Thread(target=producer, daemon=True)
    producer_thread.start()

    # Wait for the configured startup buffer, but always get at least one sentence.
    target_buffer = max(1, START_BUFFER_SENTENCES)

    ready = []
    producer_finished = False

    while len(ready) < target_buffer and not producer_finished:
        item = get_next_item()

        if item is DONE:
            producer_finished = True
        else:
            ready.append(item)
            print(
                f"[{elapsed():6.2f}s] Startup buffer: "
                f"{len(ready)}/{target_buffer} sentences ready"
            )

    if not ready:
        producer_thread.join()
        print("No sentences to play.")
        return
    
    previous_speech_end = None

    with sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    ) as stream:

        while ready or not producer_finished:
            if ready:
                index, sentence, audio = ready.pop(0)
            else:
                item = get_next_item()

                if item is DONE:
                    producer_finished = True
                    continue

                index, sentence, audio = item

            # Pause only between complete sentences.
            if previous_speech_end is not None and GAP_SECONDS > 0:
                silence = np.zeros(
                    int(SAMPLE_RATE * GAP_SECONDS),
                    dtype=np.float32,
                )
                stream.write(silence.reshape(-1, 1))

            speech_start = elapsed()

            if previous_speech_end is None:
                print(f"[{speech_start:6.2f}s] First sentence starts")
            else:
                print(
                    f"[{speech_start:6.2f}s] "
                    f"Gap between sentences: "
                    f"{speech_start - previous_speech_end:.2f}s"
                )

            print(f"Playing sentence {index}: {sentence}")
            stream.write(audio.reshape(-1, 1))

            previous_speech_end = elapsed()
            print(
                f"[{previous_speech_end:6.2f}s] "
                f"Sentence {index} playback ended"
            )

    producer_thread.join()
    print(f"Finished at {elapsed():.2f}s")


print("Starting sentence-buffered TTS test...")
playback()

print("\nSentences:")
for i, sentence in enumerate(split_sentences(text), start=1):
    print(f"{i}: {sentence}")