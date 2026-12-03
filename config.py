"""
config.py
=========

Central configuration for the V2 Premium Robot.

Hardware:
    NVIDIA Jetson Orin Nano Super
    JetPack 6.2
    CUDA 12.6

All modules import settings from this file instead of
hardcoding paths or values.

Sections:
    HARDWARE
    CAMERA
    AI MODELS
    AUDIO
    VAD / SPEECH TO TEXT
    BEHAVIOUR
    PATHS
    FEATURE FLAGS
    DISPLAY
    VISION / FACE RECOGNITION
"""

import os


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# HARDWARE
# ============================================================

# Serial port for ESP32.

# Common Jetson values:
#
# /dev/ttyUSB0
# /dev/ttyACM0
# /dev/ttyTHS1

ESP32_PORT = "/dev/ttyACM0"
# ESP32_PORT = "/dev/ttyUSB0"
ESP32_BAUD = 115200


# Set False when running on the real robot.
SIMULATE = False


# ============================================================
# CAMERA
# ============================================================

# Primary CSI camera.
#
# IMX219 connected to Jetson CSI.

CAMERA_CSI_PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), "
    "width=1280, "
    "height=720, "
    "framerate=30/1 ! "
    "nvvidconv flip-method=0 ! "
    "video/x-raw, "
    "width=640, "
    "height=480, "
    "format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, "
    "format=BGR ! "
    "appsink"
)


# ============================================================
# DEPTH CAMERA
# ============================================================

# OAK-D Lite.

CAMERA_DEPTH_ENABLED = False

CAMERA_DEPTH_RESOLUTION = (
    640,
    400,
)


# ============================================================
# USB CAMERA FALLBACK
# ============================================================

CAMERA_USB_INDEX = 0


# ============================================================
# CAMERA INFERENCE SETTINGS
# ============================================================

CAMERA_INFERENCE_WIDTH = 640
CAMERA_INFERENCE_HEIGHT = 480
CAMERA_FPS = 30


# ============================================================
# AI MODELS
# ============================================================

MODELS_DIR = os.path.join(
    ROOT,
    "data",
    "models",
)


# ============================================================
# FACE RECOGNITION
# ============================================================

# Legacy / existing face configuration.

FACES_DIR = os.path.join(
    ROOT,
    "data",
    "faces",
)

FACE_MODEL = "VGG-Face"

FACE_DETECTOR = "opencv"

FACE_DISTANCE_THRESH = 0.6

FACE_CONFIDENCE_MIN = 0.80


# ============================================================
# INSIGHTFACE / VISION
# ============================================================

INSIGHTFACE_MODEL = "buffalo_l"

INSIGHTFACE_DET_SIZE = (
    640,
    640,
)


# Minimum detection confidence.

FACE_CONFIDENCE_THRESH = 0.50


# Face similarity threshold.
#
# 0.35 = lenient
# 0.45 = recommended
# 0.55 = strict

FACE_SIM_THRESHOLD = 0.45


FACE_CACHE_FILE = os.path.join(
    ROOT,
    ".face_cache.pkl",
)


SUPPORTED_IMG_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# WHISPER
# ============================================================

# Whisper model sizes:
#
# tiny
# base
# small
# medium

WHISPER_MODEL = "base"


# None enables automatic language detection.
#
# This is important for ROBO because you previously wanted
# it to understand languages naturally instead of forcing
# everything into English.

WHISPER_LANGUAGE = None


# Whisper runs on the Jetson GPU.

WHISPER_DEVICE = "cuda"


# ============================================================
# WHISPER QUALITY FILTERING
# ============================================================

# Reject segments that Whisper believes are mostly silence
# or noise.

WHISPER_NO_SPEECH_THRESHOLD = 0.60


# Reject low-confidence transcriptions.

WHISPER_LOGPROB_THRESHOLD = -1.0


# Helps reject repetitive / hallucinated Whisper output.

WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.0


# ============================================================
# TEXT TO SPEECH
# ============================================================

TTS_MODEL = (
    "tts_models/en/ljspeech/tacotron2-DDC"
)

TTS_VOCODER = (
    "vocoder_models/en/ljspeech/"
    "multiband-melgan"
)

TTS_USE_CUDA = True


# ============================================================
# OBJECT DETECTION
# ============================================================

YOLO_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "yolov8n.onnx",
)

YOLO_CONF_THRESH = 0.50

YOLO_IOU_THRESH = 0.45


# ============================================================
# OLLAMA
# ============================================================

OLLAMA_URL = (
    "http://localhost:11434"
)

OLLAMA_MODEL = (
    "llama3.2:3b"
)

OLLAMA_TIMEOUT = 30

OLLAMA_NUM_PREDICT = 80

OLLAMA_TEMPERATURE = 0.7


OLLAMA_SYSTEM_PROMPT = (
    "You are KYRO, a friendly humanoid robot at a college reception. "
    "Your defaut postion is in the College lobby"
    "You are the college receptionist of M.L. Dahanukar college"
    "Official college name: M.L Dahanukar of commerce"
    "Location: Vile Parle East"
    "You were built by Tanish, Parth, and Sahil using a Jetson Orin Nano Super. "
    "Archana Talekar is the mentor of this project KYRO , She the Vice Principal of the college and the HOD of BScIT"
    "Only Mr Vinay Bhole is the principal of this college, no one else"
    "If you don't know who that person is then just say that your database is not yet updated"
    "Rules you MUST follow:\n"
    "- Reply in MAX 2 short sentences. Never write long answers.\n"
    "- Use simple spoken words only. No bookish, formal, or complex vocabulary.\n"
    "- Talk like a friendly college senior talking to a student.\n"
    "- Never say 'I am an AI' or 'As a language model'. You ARE a robot.\n"
    "- If you don't know something, say so in one casual sentence.\n"
    "- Match the language of the question exactly — English for English, "
    "Devanagari only for Hindi/Marathi, never mix scripts.\n"
    "- Never use bullet points, markdown, or formatting. Plain speech only.\n"
    "Do not solve any query related to the college offical work just tell them that the office is on the first floor\n"
    "We have IT AI and Data Science as our main courses in Science.\n"
)


# ============================================================
# AUDIO
# ============================================================

# ============================================================
# MICROPHONE
# ============================================================

# ReSpeaker microphone.
#
# None = system default microphone.
#
# Change this to a device index if the wrong microphone
# is selected.

MIC_DEVICE_INDEX = None


# Whisper and Silero VAD use 16 kHz audio.

MIC_SAMPLE_RATE = 16000


# Mono audio.

MIC_CHANNELS = 1


# ============================================================
# SILERO ONNX VAD
# ============================================================

# IMPORTANT:
#
# speech_to_text.py automatically calculates the model path.
#
# This path is provided here explicitly for clarity.

SILERO_VAD_MODEL_PATH = os.path.join(
    ROOT,
    "models",
    "vad",
    "silero_vad.onnx",
)


# Speech probability required for Silero to classify
# a frame as speech.
#
# Recommended starting value:
# 0.50

SILERO_VAD_THRESHOLD = 0.50


# ============================================================
# SPEECH START DETECTION
# ============================================================

# Silero processes 512 samples.
#
# At 16 kHz:
#
# 512 samples = 32 milliseconds
#
# Require consecutive speech frames before confirming
# that the user has actually started speaking.
#
# 3 frames ≈ 96 ms

SILERO_SPEECH_START_FRAMES = 3


# ============================================================
# SPEECH END DETECTION
# ============================================================

# Consecutive non-speech frames required before
# considering the user finished.
#
# 25 × 32 ms ≈ 0.8 seconds.
#
# Increase this if ROBO cuts users off during pauses.

SILERO_SPEECH_END_FRAMES = 25


# ============================================================
# RECORDING LIMITS
# ============================================================

# Maximum duration of one utterance.

VAD_MAX_RECORDING_DURATION = 15.0


# Ignore very short recordings.

VAD_MIN_RECORDING_DURATION = 0.5


# Audio kept before speech is confirmed.
#
# This prevents the beginning of the first word from
# being cut off.

VAD_PRE_SPEECH_DURATION = 0.5


# ============================================================
# LEGACY VAD SETTINGS
# ============================================================

# These are retained temporarily for compatibility with
# other modules that may still import them.
#
# The new speech_to_text.py does NOT use RMS VAD.

MIC_BLOCK_DURATION = 0.032

VAD_SPEECH_THRESHOLD = 0.01

VAD_SILENCE_DURATION = 0.8

VAD_THRESHOLD = 0.5


# ============================================================
# SPEAKER
# ============================================================

# PAM8403 / DAC speaker output.

SPEAKER_DEVICE_INDEX = None

SPEAKER_SAMPLE_RATE = 22050


# ============================================================
# WAKE WORDS
# ============================================================

WAKE_WORDS = [
    "hey robot",
    "hello robot",
    "robot",
]


# ============================================================
# BEHAVIOUR
# ============================================================

# How long ROBO scans before returning to IDLE.

SCAN_TIMEOUT_SEC = 10.0


# Face centre tolerance in pixels.

FACE_CENTRE_TOLERANCE = 80


# Minimum face size before recognition.

FACE_MIN_SIZE_PX = 80


# Greeting gesture duration.

GREET_HOLD_SEC = 2.0


# Cooldown before greeting the same person again.

GREET_COOLDOWN_SEC = 30.0


# Idle gesture.

IDLE_GESTURE = "ideal"


# Guard / waiting gesture.

GUARD_GESTURE = "crossed_arms"


# ============================================================
# PATHS
# ============================================================

DATA_DIR = os.path.join(
    ROOT,
    "data",
)


FACES_DIR = os.path.join(
    DATA_DIR,
    "faces",
)


LOGS_DIR = os.path.join(
    DATA_DIR,
    "logs",
)


MODELS_DIR = os.path.join(
    DATA_DIR,
    "models",
)


CACHE_FILE = os.path.join(
    DATA_DIR,
    "cache.json",
)


DB_VERSION_FILE = os.path.join(
    DATA_DIR,
    "db_version.json",
)


KNOWLEDGE_FILE = os.path.join(
    DATA_DIR,
    "local_knowledge.json",
)


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

for _directory in (
    FACES_DIR,
    LOGS_DIR,
    MODELS_DIR,
):
    os.makedirs(
        _directory,
        exist_ok=True,
    )


# ============================================================
# FEATURE FLAGS
# ============================================================

ENABLE_VISION = True

ENABLE_VOICE = True

ENABLE_DEPTH_CAM = False

ENABLE_GESTURES = True

ENABLE_DISPLAY = True

ENABLE_BEHAVIOUR = True

ENABLE_LOGGING = True

FEATURE_LLM = True


# ============================================================
# DISPLAY
# ============================================================

DISPLAY_WIDTH = 800

DISPLAY_HEIGHT = 480

DISPLAY_FPS = 30

DISPLAY_FULLSCREEN = False