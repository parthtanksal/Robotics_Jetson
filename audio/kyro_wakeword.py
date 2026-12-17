# # import numpy as np
# # import sounddevice as sd

# # from openwakeword.model import Model


# # class KyroWakeWord:

# #     def __init__(
# #         self,
# #         model_path="models/kyro/kyro_wakeword.onnx",
# #         threshold=0.999
# #     ):
# #         self.threshold = threshold

# #         self.model = Model(
# #             wakeword_models=[model_path],
# #             inference_framework="onnx"
# #         )

# #         print("KYRO wake-word model loaded!")

# #     def listen(self):

# #         sample_rate = 16000
# #         chunk_size = 1280  # 80 ms

# #         print("Listening for Hey Kyro...")

# #         self.model.reset()

# #         with sd.InputStream(
# #             samplerate=sample_rate,
# #             channels=1,
# #             dtype="int16",
# #             blocksize=chunk_size
# #         ) as stream:

# #             while True:

# #                 audio, overflowed = stream.read(chunk_size)

# #                 if overflowed:
# #                     print("Warning: microphone buffer overflow")

# #                 audio = audio.reshape(-1)

# #                 prediction = self.model.predict(audio)

# #                 score = prediction.get("kyro_wakeword", 0.0)

# #                 if score >= self.threshold:

# #                     print(
# #                         f"KYRO detected! Score: {score:.4f}"
# #                     )

# #                     self.model.reset()

# #                     return True


# # if __name__ == "__main__":

# #     detector = KyroWakeWord()

# #     while True:
# #         detector.listen()
# #         print("Wake word activated!")


# import sys

# import numpy as np
# import sounddevice as sd

# from openwakeword.model import Model

# # Use the same microphone as the speech-to-text module (the ReSpeaker).
# # Without this the script opens the SYSTEM DEFAULT input, which is often a
# # different (silent) device.
# try:
#     import config
#     _DEFAULT_DEVICE = getattr(config, "MIC_DEVICE_INDEX", None)
# except ImportError:
#     _DEFAULT_DEVICE = None


# class KyroWakeWord:

#     def __init__(
#         self,
#         model_path="models/kyro/kyro_wakeword.onnx",
#         threshold=0.999,
#         device=_DEFAULT_DEVICE,   # mic index / name; None = system default
#         debug=False               # True = print mic level + score every second
#     ):
#         self.threshold = threshold
#         self.device = device
#         self.debug = debug

#         self.model = Model(
#             wakeword_models=[model_path],
#             inference_framework="onnx"
#         )

#         # openWakeWord names every score after the model FILE NAME.  Read the
#         # real name instead of hard-coding "kyro_wakeword": a mismatch used to
#         # make prediction.get(...) silently return 0.0 forever.
#         self.key = list(self.model.models.keys())[0]

#         print(f"KYRO wake-word model loaded! (score key: '{self.key}')")

#     def _mic_name(self):
#         try:
#             info = sd.query_devices(self.device, "input")
#             index = self.device if self.device is not None else "default"
#             return f"[{index}] {info['name']}"
#         except Exception as error:
#             return f"{self.device} ({error})"

#     def listen(self):

#         sample_rate = 16000
#         chunk_size = 1280  # 80 ms

#         print(f"Listening for Hey Kyro on mic {self._mic_name()} ...")

#         self.model.reset()

#         chunks = 0
#         peak = 0
#         best = 0.0

#         with sd.InputStream(
#             samplerate=sample_rate,
#             channels=1,
#             dtype="int16",
#             blocksize=chunk_size,
#             device=self.device
#         ) as stream:

#             while True:

#                 audio, overflowed = stream.read(chunk_size)

#                 if overflowed:
#                     print("Warning: microphone buffer overflow")

#                 audio = audio.reshape(-1)

#                 prediction = self.model.predict(audio)

#                 score = float(prediction.get(self.key, 0.0))

#                 if self.debug:
#                     chunks += 1
#                     peak = max(peak, int(np.abs(audio).max()))
#                     best = max(best, score)

#                     if chunks % 12 == 0:      # about once a second
#                         print(
#                             f"  mic peak {peak:6d}/32768   "
#                             f"best score {best:.4f}"
#                         )
#                         peak = 0
#                         best = 0.0

#                 if score >= self.threshold:

#                     print(
#                         f"KYRO detected! Score: {score:.4f}"
#                     )

#                     self.model.reset()

#                     return True


# if __name__ == "__main__":

#     detector = KyroWakeWord(debug="--debug" in sys.argv)

#     while True:
#         detector.listen()
#         print("Wake word activated!")

import sys

import numpy as np
import sounddevice as sd

from openwakeword.model import Model

# Use the same microphone as the speech-to-text module (the ReSpeaker).
# Without this the script opens the SYSTEM DEFAULT input, which is often a
# different (silent) device.
try:
    import config
    _DEFAULT_DEVICE = getattr(config, "MIC_DEVICE_INDEX", None)
except ImportError:
    _DEFAULT_DEVICE = None


class KyroWakeWord:

    def __init__(
        self,
        model_path="models/kyro/kyro_wakeword.onnx",
        threshold=0.999,
        device=_DEFAULT_DEVICE,   # mic index / name; None = system default
        debug=False               # True = print mic level + score every second
    ):
        self.threshold = threshold
        self.device = device
        self.debug = debug

        self.model = Model(
            wakeword_models=[model_path],
            inference_framework="onnx"
        )

        # openWakeWord names every score after the model FILE NAME.  Read the
        # real name instead of hard-coding "kyro_wakeword": a mismatch used to
        # make prediction.get(...) silently return 0.0 forever.
        self.key = list(self.model.models.keys())[0]

        print(f"KYRO wake-word model loaded! (score key: '{self.key}')")

    def _mic_name(self):
        try:
            info = sd.query_devices(self.device, "input")
            index = self.device if self.device is not None else "default"
            return f"[{index}] {info['name']}"
        except Exception as error:
            return f"{self.device} ({error})"

    def listen(self, should_stop=None):
        """
        Block until the wake word is heard.  Returns True when detected.

        should_stop: optional callable checked every 80 ms; if it returns
        True, listening stops and False is returned (the microphone is
        released either way).
        """

        sample_rate = 16000
        chunk_size = 1280  # 80 ms

        print(f"Listening for Hey Kyro on mic {self._mic_name()} ...")

        self.model.reset()

        chunks = 0
        peak = 0
        best = 0.0

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=chunk_size,
            device=self.device
        ) as stream:

            while True:

                if should_stop is not None and should_stop():
                    return False

                audio, overflowed = stream.read(chunk_size)

                if overflowed:
                    print("Warning: microphone buffer overflow")

                audio = audio.reshape(-1)

                prediction = self.model.predict(audio)

                score = float(prediction.get(self.key, 0.0))

                if self.debug:
                    chunks += 1
                    peak = max(peak, int(np.abs(audio).max()))
                    best = max(best, score)

                    if chunks % 12 == 0:      # about once a second
                        print(
                            f"  mic peak {peak:6d}/32768   "
                            f"best score {best:.4f}"
                        )
                        peak = 0
                        best = 0.0

                if score >= self.threshold:

                    print(
                        f"KYRO detected! Score: {score:.4f}"
                    )

                    self.model.reset()

                    return True


if __name__ == "__main__":

    detector = KyroWakeWord(debug="--debug" in sys.argv)

    while True:
        detector.listen()
        print("Wake word activated!")