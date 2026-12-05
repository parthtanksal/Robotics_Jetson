import time
import torch
from run import Mithi

device = "cuda" if torch.cuda.is_available() else "cpu"

t0 = time.perf_counter()
tts = Mithi(device=device)
if device == "cuda":
    torch.cuda.synchronize()
print(f"Model load: {time.perf_counter() - t0:.2f}s")

tests = [
    ("नमस्ते, मैं काइरो हूँ। आप कैसे हैं?", "hi"),
    ("नमस्कार, मी काइरो आहे. तुम्ही कसे आहात?", "mr"),
    ("Hello, I am Kyro. How can I help?", "en"),
]

for text, lang in tests:
    t0 = time.perf_counter()
    audio = tts.synthesize(text, lang=lang, voice="satvik")
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"{lang}: {len(audio) / 24000:.2f}s audio in {elapsed:.2f}s")