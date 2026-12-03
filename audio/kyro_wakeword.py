import numpy as np
import sounddevice as sd

from openwakeword.model import Model


class KyroWakeWord:

    def __init__(
        self,
        model_path="models/kyro/kyro_wakeword.onnx",
        threshold=0.999
    ):
        self.threshold = threshold

        self.model = Model(
            wakeword_models=[model_path],
            inference_framework="onnx"
        )

        print("KYRO wake-word model loaded!")

    def listen(self):

        sample_rate = 16000
        chunk_size = 1280  # 80 ms

        print("Listening for Hey Kyro...")

        self.model.reset()

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=chunk_size
        ) as stream:

            while True:

                audio, overflowed = stream.read(chunk_size)

                if overflowed:
                    print("Warning: microphone buffer overflow")

                audio = audio.reshape(-1)

                prediction = self.model.predict(audio)

                score = prediction.get("kyro_wakeword", 0.0)

                if score >= self.threshold:

                    print(
                        f"KYRO detected! Score: {score:.4f}"
                    )

                    self.model.reset()

                    return True


if __name__ == "__main__":

    detector = KyroWakeWord()

    while True:
        detector.listen()
        print("Wake word activated!")