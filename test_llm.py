# from core.api_client import health_check, ask_llm, get_status, clear_cache

# # print('health',health_check())
# # print('Status',get_status())
# # clear_cache()
# # print('EN:', ask_llm("my name is Tanish","english"))
# # print('HI:', ask_llm('Aap kaun hain?', lang='hindi'))
# # print('MR:', ask_llm('Tu kaye kaye karu shaktes?', lang='marathi'))


# while True:
#     q = input("Type:")
    
#     if q == "q":
#         break
#     else:
#         ans = ask_llm(q,lang="english")

#     print(ans)




import os
import sys
import speech_recognition as sr
import pyttsx3

from contextlib import contextmanager
from core.api_client import health_check, ask_llm


# =========================================================
# CONFIGURATION
# =========================================================

MIC_DEVICE_INDEX = 24       # KT USB Audio microphone
LANGUAGE = "en-IN"

MIC_TIMEOUT = 8
PHRASE_TIME_LIMIT = 15

SPEECH_RATE = 155
SPEECH_VOLUME = 1.0

EXIT_WORDS = [
    "exit",
    "quit",
    "goodbye",
    "bye",
    "stop",
    "stop listening"
]


# =========================================================
# SUPPRESS ALSA WARNINGS
# =========================================================

@contextmanager
def suppress_alsa():
    sys.stderr.flush()

    stderr_fd = os.dup(2)

    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)

        yield

    finally:
        sys.stderr.flush()
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)


# =========================================================
# INITIALIZE MICROPHONE
# =========================================================

recognizer = sr.Recognizer()

recognizer.energy_threshold = 300
recognizer.dynamic_energy_threshold = True
recognizer.pause_threshold = 0.8
recognizer.non_speaking_duration = 0.5

with suppress_alsa():
    mic = sr.Microphone(
        device_index=MIC_DEVICE_INDEX
    )


# =========================================================
# INITIALIZE SPEAKER / TTS
# =========================================================

with suppress_alsa():
    tts = pyttsx3.init()

tts.setProperty("rate", SPEECH_RATE)
tts.setProperty("volume", SPEECH_VOLUME)


# =========================================================
# SPEAK
# =========================================================

def speak(text):

    if not text:
        return

    print("\nRobot:", text)

    try:
        with suppress_alsa():
            tts.say(text)
            tts.runAndWait()

    except Exception as e:
        print("TTS Error:", e)


# =========================================================
# LISTEN
# =========================================================

def listen():

    try:

        with suppress_alsa():

            with mic as source:

                print("\nListening...")

                audio = recognizer.listen(
                    source,
                    timeout=MIC_TIMEOUT,
                    phrase_time_limit=PHRASE_TIME_LIMIT
                )

        print("Recognizing...")

        text = recognizer.recognize_google(
            audio,
            language=LANGUAGE
        )

        text = text.strip()

        if text:
            print("You:", text)
            return text

        return None

    except sr.WaitTimeoutError:

        print("No speech detected.")
        return None

    except sr.UnknownValueError:

        print("Sorry, I couldn't understand that.")
        return None

    except sr.RequestError as e:

        print("Speech recognition error:", e)
        return None

    except Exception as e:

        print("Microphone error:", e)
        return None


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():

    print("\n===================================")
    print("       COLLEGE ROBOT ASSISTANT")
    print("===================================")

    # Check Ollama connection

    print("\nChecking Ollama...")

    if health_check():
        print("Ollama connected successfully.")
    else:
        print("Warning: Ollama connection failed.")

    # Show selected microphone

    print("\nMicrophone:",
          sr.Microphone.list_microphone_names()[MIC_DEVICE_INDEX])

    # Calibrate microphone

    print("\nCalibrating microphone...")

    try:

        with suppress_alsa():

            with mic as source:

                recognizer.adjust_for_ambient_noise(
                    source,
                    duration=2
                )

        print("Microphone calibrated.")

    except Exception as e:

        print("Calibration error:", e)
        return

    # Initial greeting

    speak(
        "Hello! Welcome to our college. "
        "I am your college assistant. "
        "How can I help you today?"
    )

    # Conversation loop

    try:

        while True:

            # Listen to user

            query = listen()

            if not query:
                continue

            # Check exit commands

            if query.lower().strip() in EXIT_WORDS:

                speak(
                    "It was nice talking with you. "
                    "Thank you for visiting our college. "
                    "Have a wonderful day. Goodbye!"
                )

                break

            # Send query to Ollama

            print("\nThinking...")

            response = ask_llm(
                query,
                lang="english",
                use_cache=False
            )

            # Speak response completely before listening again

            if response:
                speak(response)

            else:
                speak(
                    "Sorry, I am unable to answer that right now."
                )

    except KeyboardInterrupt:

        print("\nStopping assistant...")

        speak("Goodbye! Have a wonderful day.")

    finally:

        tts.stop()

        print("\nAssistant stopped.")


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    main()