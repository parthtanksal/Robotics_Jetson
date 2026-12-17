# """
# config.py
# =========

# Central configuration for the V2 Premium Robot.

# Hardware:
#     NVIDIA Jetson Orin Nano Super
#     JetPack 6.2
#     CUDA 12.6

# All modules import settings from this file instead of
# hardcoding paths or values.

# Sections:
#     HARDWARE
#     CAMERA
#     AI MODELS
#     AUDIO
#     VAD / SPEECH TO TEXT
#     BEHAVIOUR
#     PATHS
#     FEATURE FLAGS
#     DISPLAY
#     VISION / FACE RECOGNITION
# """

# import os


# # ============================================================
# # PROJECT ROOT
# # ============================================================

# ROOT = os.path.dirname(os.path.abspath(__file__))


# # ============================================================
# # HARDWARE
# # ============================================================

# # Serial port for ESP32.

# # Common Jetson values:
# #
# # /dev/ttyUSB0
# # /dev/ttyACM0
# # /dev/ttyTHS1

# ESP32_PORT = "/dev/ttyACM0"
# # ESP32_PORT = "/dev/ttyUSB0"
# ESP32_BAUD = 115200


# # Set False when running on the real robot.
# SIMULATE = False


# # ============================================================
# # CAMERA
# # ============================================================

# # Primary CSI camera.
# #
# # IMX219 connected to Jetson CSI.

# CAMERA_CSI_PIPELINE = (
#     "nvarguscamerasrc sensor-id=0 ! "
#     "video/x-raw(memory:NVMM), "
#     "width=1280, "
#     "height=720, "
#     "framerate=30/1 ! "
#     "nvvidconv flip-method=0 ! "
#     "video/x-raw, "
#     "width=640, "
#     "height=480, "
#     "format=BGRx ! "
#     "videoconvert ! "
#     "video/x-raw, "
#     "format=BGR ! "
#     "appsink"
# )


# # ============================================================
# # DEPTH CAMERA
# # ============================================================

# # OAK-D Lite.

# CAMERA_DEPTH_ENABLED = False

# CAMERA_DEPTH_RESOLUTION = (
#     640,
#     400,
# )


# # ============================================================
# # USB CAMERA FALLBACK
# # ============================================================

# CAMERA_USB_INDEX = 0


# # ============================================================
# # CAMERA INFERENCE SETTINGS
# # ============================================================

# CAMERA_INFERENCE_WIDTH = 640
# CAMERA_INFERENCE_HEIGHT = 480
# CAMERA_FPS = 30


# # ============================================================
# # AI MODELS
# # ============================================================

# MODELS_DIR = os.path.join(
#     ROOT,
#     "data",
#     "models",
# )


# # ============================================================
# # FACE RECOGNITION
# # ============================================================

# # Legacy / existing face configuration.

# FACES_DIR = os.path.join(
#     ROOT,
#     "data",
#     "faces",
# )

# FACE_MODEL = "VGG-Face"

# FACE_DETECTOR = "opencv"

# FACE_DISTANCE_THRESH = 0.6

# FACE_CONFIDENCE_MIN = 0.80


# # ============================================================
# # INSIGHTFACE / VISION
# # ============================================================

# INSIGHTFACE_MODEL = "buffalo_l"

# INSIGHTFACE_DET_SIZE = (
#     640,
#     640,
# )


# # Minimum detection confidence.

# FACE_CONFIDENCE_THRESH = 0.50


# # Face similarity threshold.
# #
# # 0.35 = lenient
# # 0.45 = recommended
# # 0.55 = strict

# FACE_SIM_THRESHOLD = 0.45


# FACE_CACHE_FILE = os.path.join(
#     ROOT,
#     ".face_cache.pkl",
# )


# SUPPORTED_IMG_EXTS = {
#     ".jpg",
#     ".jpeg",
#     ".png",
#     ".bmp",
#     ".webp",
# }


# # ============================================================
# # WHISPER  (English / Hindi / Marathi)
# # ============================================================

# # Model size.  "base" is far too small for Hindi and Marathi.
# #
# #   small   ~0.5 GB   fastest, usable Hindi, weak Marathi
# #   medium  ~1.5 GB   recommended starting point
# #   turbo   ~1.6 GB   large-v3-turbo, best accuracy per second
# #                     (needs openai-whisper >= 20240930)
# #
# # The module converts the model to fp16 on the GPU, so the sizes above
# # are what it really uses.  Compare them on your own recordings with:
# #
# #   python -m audio.speech_to_text --file ~/hindi_test.wav --model small
# #   python -m audio.speech_to_text --file ~/hindi_test.wav --model medium
# #   python -m audio.speech_to_text --file ~/hindi_test.wav --model turbo

# WHISPER_MODEL = "medium"

# # None = automatic language detection (restricted to STT_ALLOWED_LANGUAGES).
# # Set to "en", "hi" or "mr" ONLY to force one language.
# WHISPER_LANGUAGE = None

# WHISPER_DEVICE = "cuda"

# # Languages ROBO should recognise.  Detection only chooses among these.
# STT_ALLOWED_LANGUAGES = ("en", "hi", "mr")

# # Used only if language detection completely fails.
# STT_DEFAULT_LANGUAGE = "en"

# # Beam search width.  1 = greedy (fastest).  3 is noticeably more accurate
# # for Hindi/Marathi at a modest speed cost.
# STT_BEAM_SIZE = 3

# # When Whisper is unsure between Hindi and Marathi, both are decoded and the
# # better one is kept.  This is the minimum share the "other" language needs
# # inside the hi+mr probability to trigger that.  Lower = more double
# # decodes (slower, more accurate); higher = fewer.
# STT_INDIC_SECOND_MIN = 0.10

# # Prompts steer Whisper towards Devanagari output and the college name.
# # Only override if you want to change them.
# # STT_INITIAL_PROMPTS = {
# #     "en": "Hello, I want some information about Dahanukar College, Vile Parle.",
# #     "hi": "नमस्ते, मुझे डहाणूकर कॉलेज के बारे में जानकारी चाहिए।",
# #     "mr": "नमस्कार, मला डहाणूकर कॉलेजबद्दल माहिती हवी आहे.",
# # }


# # ============================================================
# # AUDIO CLEAN-UP BEFORE WHISPER
# # ============================================================

# STT_PREPROCESS = True

# # Removes low-frequency rumble (fans, motors, table bumps).
# STT_HIGHPASS_HZ = 80.0

# # Quiet clips are boosted and hot clips attenuated towards this RMS level.
# STT_TARGET_RMS = 0.08
# STT_MAX_GAIN = 20.0

# # Keep the last utterance at /tmp/robo_last_utterance.wav for debugging.
# STT_SAVE_DEBUG_WAV = True
# STT_DEBUG_WAV_PATH = "/tmp/robo_last_utterance.wav"


# # ============================================================
# # WHISPER QUALITY FILTERING
# # ============================================================

# # Reject segments that Whisper believes are mostly silence or noise.
# WHISPER_NO_SPEECH_THRESHOLD = 0.60

# # Minimum average log-probability.  Hindi/Marathi scores are naturally
# # lower than English, so they get a more tolerant limit.
# WHISPER_LOGPROB_THRESHOLD = -1.0
# WHISPER_LOGPROB_THRESHOLD_INDIC = -1.5

# # Rejects looping / hallucinated output.  Devanagari compresses better
# # than Latin text under gzip, so it needs a higher limit.
# WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4
# WHISPER_COMPRESSION_RATIO_THRESHOLD_INDIC = 3.0


# # ============================================================
# # TEXT TO SPEECH
# # ============================================================

# TTS_MODEL = (
#     "tts_models/en/ljspeech/tacotron2-DDC"
# )

# TTS_VOCODER = (
#     "vocoder_models/en/ljspeech/"
#     "multiband-melgan"
# )

# TTS_USE_CUDA = True


# # ============================================================
# # OBJECT DETECTION
# # ============================================================

# YOLO_MODEL_PATH = os.path.join(
#     MODELS_DIR,
#     "yolov8n.onnx",
# )

# YOLO_CONF_THRESH = 0.50

# YOLO_IOU_THRESH = 0.45


# # ============================================================
# # OLLAMA
# # ============================================================

# OLLAMA_URL = (
#     "http://localhost:11434"
# )

# OLLAMA_MODEL = (
#     "llama3.2:3b"
# )

# OLLAMA_TIMEOUT = 30

# OLLAMA_NUM_PREDICT = 80

# OLLAMA_TEMPERATURE = 0.7


# OLLAMA_SYSTEM_PROMPT = (
#     "You are KYRO, a friendly humanoid robot at a college reception. "
#     "Your defaut postion is in the College lobby"
#     "You are the college receptionist of M.L. Dahanukar college"
#     "Official college name: M.L Dahanukar of commerce"
#     "Location: Vile Parle East"
#     "You were built by Tanish, Parth, and Sahil using a Jetson Orin Nano Super. "
#     "Archana Talekar is the mentor of this project KYRO , She the Vice Principal of the college and the HOD of BScIT"
#     "Only Mr Vinay Bhole is the principal of this college, no one else"
#     "If you don't know who that person is then just say that your database is not yet updated"
#     "Rules you MUST follow:\n"
#     "- Reply in MAX 2 short sentences. Never write long answers.\n"
#     "- Use simple spoken words only. No bookish, formal, or complex vocabulary.\n"
#     "- Talk like a friendly college senior talking to a student.\n"
#     "- Never say 'I am an AI' or 'As a language model'. You ARE a robot.\n"
#     "- If you don't know something, say so in one casual sentence.\n"
#     "- Match the language of the question exactly — English for English, "
#     "Devanagari only for Hindi/Marathi, never mix scripts.\n"
#     "- Never use bullet points, markdown, or formatting. Plain speech only.\n"
#     "Do not solve any query related to the college offical work just tell them that the office is on the first floor\n"
#     "We have IT AI and Data Science as our main courses in Science.\n"
# )


# # ============================================================
# # AUDIO
# # ============================================================

# # ============================================================
# # MICROPHONE
# # ============================================================

# # ReSpeaker microphone.
# #
# # None = system default microphone.
# #
# # Change this to a device index if the wrong microphone
# # is selected.

# MIC_DEVICE_INDEX = "Respeaker Lite"


# # Whisper and Silero VAD use 16 kHz audio.

# MIC_SAMPLE_RATE = 16000


# # Mono audio.

# MIC_CHANNELS = 1

# STT_HOLD_AFTER_TRANSCRIPT = False


# # ============================================================
# # SILERO ONNX VAD
# # ============================================================

# # IMPORTANT:
# #
# # speech_to_text.py automatically calculates the model path.
# #
# # This path is provided here explicitly for clarity.

# SILERO_VAD_MODEL_PATH = os.path.join(
#     ROOT,
#     "models",
#     "vad",
#     "silero_vad.onnx",
# )


# # Speech probability required for Silero to classify
# # a frame as speech.
# #
# # Recommended starting value:
# # 0.50

# SILERO_VAD_THRESHOLD = 0.50


# # ============================================================
# # SPEECH START DETECTION
# # ============================================================

# # Silero processes 512 samples.
# #
# # At 16 kHz:
# #
# # 512 samples = 32 milliseconds
# #
# # Require consecutive speech frames before confirming
# # that the user has actually started speaking.
# #
# # 3 frames ≈ 96 ms

# SILERO_SPEECH_START_FRAMES = 3


# # ============================================================
# # SPEECH END DETECTION
# # ============================================================

# # Consecutive non-speech frames required before
# # considering the user finished.
# #
# # 25 × 32 ms ≈ 0.8 seconds.
# #
# # Increase this if ROBO cuts users off during pauses.

# SILERO_SPEECH_END_FRAMES = 25


# # ============================================================
# # RECORDING LIMITS
# # ============================================================

# # Maximum duration of one utterance.

# VAD_MAX_RECORDING_DURATION = 15.0


# # Ignore very short recordings.

# VAD_MIN_RECORDING_DURATION = 0.5


# # Minimum number of speech frames (32 ms each) inside an utterance.
# # 6 frames = ~190 ms.  Filters out claps, door slams and clicks.

# STT_MIN_SPEECH_FRAMES = 6


# # Audio kept before speech is confirmed.
# #
# # This prevents the beginning of the first word from
# # being cut off.

# VAD_PRE_SPEECH_DURATION = 0.5


# # ============================================================
# # LEGACY VAD SETTINGS
# # ============================================================

# # These are retained temporarily for compatibility with
# # other modules that may still import them.
# #
# # The new speech_to_text.py does NOT use RMS VAD.

# MIC_BLOCK_DURATION = 0.032

# VAD_SPEECH_THRESHOLD = 0.01

# VAD_SILENCE_DURATION = 0.8

# VAD_THRESHOLD = 0.5


# # ============================================================
# # SPEAKER
# # ============================================================

# # PAM8403 / DAC speaker output.

# SPEAKER_DEVICE_INDEX = None

# SPEAKER_SAMPLE_RATE = 22050


# # ============================================================
# # WAKE WORDS
# # ============================================================




# # ============================================================
# # BEHAVIOUR
# # ============================================================

# # How long ROBO scans before returning to IDLE.

# SCAN_TIMEOUT_SEC = 10.0


# # Face centre tolerance in pixels.

# FACE_CENTRE_TOLERANCE = 80


# # Minimum face size before recognition.

# FACE_MIN_SIZE_PX = 80


# # Greeting gesture duration.

# GREET_HOLD_SEC = 2.0


# # Cooldown before greeting the same person again.

# GREET_COOLDOWN_SEC = 30.0


# # Idle gesture.

# IDLE_GESTURE = "ideal"


# # Guard / waiting gesture.

# GUARD_GESTURE = "crossed_arms"


# # ============================================================
# # PATHS
# # ============================================================

# DATA_DIR = os.path.join(
#     ROOT,
#     "data",
# )


# FACES_DIR = os.path.join(
#     DATA_DIR,
#     "faces",
# )


# LOGS_DIR = os.path.join(
#     DATA_DIR,
#     "logs",
# )


# MODELS_DIR = os.path.join(
#     DATA_DIR,
#     "models",
# )


# CACHE_FILE = os.path.join(
#     DATA_DIR,
#     "cache.json",
# )


# DB_VERSION_FILE = os.path.join(
#     DATA_DIR,
#     "db_version.json",
# )


# KNOWLEDGE_FILE = os.path.join(
#     DATA_DIR,
#     "local_knowledge.json",
# )


# # ============================================================
# # CREATE REQUIRED DIRECTORIES
# # ============================================================

# for _directory in (
#     FACES_DIR,
#     LOGS_DIR,
#     MODELS_DIR,
# ):
#     os.makedirs(
#         _directory,
#         exist_ok=True,
#     )


# # ============================================================
# # FEATURE FLAGS
# # ============================================================

# ENABLE_VISION = True

# ENABLE_VOICE = True

# ENABLE_DEPTH_CAM = False

# ENABLE_GESTURES = True

# ENABLE_DISPLAY = True

# ENABLE_BEHAVIOUR = True

# ENABLE_LOGGING = True

# FEATURE_LLM = True


# # ============================================================
# # DISPLAY
# # ============================================================

# DISPLAY_WIDTH = 800

# DISPLAY_HEIGHT = 480

# DISPLAY_FPS = 30

# DISPLAY_FULLSCREEN = False

#-------------------------------------------------------------------------------------------------------------------
#New config.py

# """
# config.py
# =========

# Central configuration for the V2 Premium Robot.

# Hardware:
#     NVIDIA Jetson Orin Nano Super
#     JetPack 6.2
#     CUDA 12.6

# All modules import settings from this file instead of
# hardcoding paths or values.

# Sections:
#     HARDWARE
#     CAMERA
#     AI MODELS
#     AUDIO
#     VAD / SPEECH TO TEXT
#     BEHAVIOUR
#     PATHS
#     FEATURE FLAGS
#     DISPLAY
#     VISION / FACE RECOGNITION
# """

# import os


# # ============================================================
# # PROJECT ROOT
# # ============================================================

# ROOT = os.path.dirname(os.path.abspath(__file__))


# # ============================================================
# # HARDWARE
# # ============================================================

# # Serial port for ESP32.

# # Common Jetson values:
# #
# # /dev/ttyUSB0
# # /dev/ttyACM0
# # /dev/ttyTHS1

# ESP32_PORT = "/dev/ttyACM0"
# # ESP32_PORT = "/dev/ttyUSB0"
# ESP32_BAUD = 115200


# # Set False when running on the real robot.
# SIMULATE = False


# # ============================================================
# # CAMERA
# # ============================================================

# # Primary CSI camera.
# #
# # IMX219 connected to Jetson CSI.

# CAMERA_CSI_PIPELINE = (
#     "nvarguscamerasrc sensor-id=0 ! "
#     "video/x-raw(memory:NVMM), "
#     "width=1280, "
#     "height=720, "
#     "framerate=30/1 ! "
#     "nvvidconv flip-method=0 ! "
#     "video/x-raw, "
#     "width=640, "
#     "height=480, "
#     "format=BGRx ! "
#     "videoconvert ! "
#     "video/x-raw, "
#     "format=BGR ! "
#     "appsink"
# )


# # ============================================================
# # DEPTH CAMERA
# # ============================================================

# # OAK-D Lite.

# CAMERA_DEPTH_ENABLED = False

# CAMERA_DEPTH_RESOLUTION = (
#     640,
#     400,
# )


# # ============================================================
# # USB CAMERA FALLBACK
# # ============================================================

# CAMERA_USB_INDEX = 0


# # ============================================================
# # CAMERA INFERENCE SETTINGS
# # ============================================================

# CAMERA_INFERENCE_WIDTH = 640
# CAMERA_INFERENCE_HEIGHT = 480
# CAMERA_FPS = 30


# # ============================================================
# # AI MODELS
# # ============================================================

# MODELS_DIR = os.path.join(
#     ROOT,
#     "data",
#     "models",
# )


# # ============================================================
# # FACE RECOGNITION
# # ============================================================

# # Legacy / existing face configuration.

# FACES_DIR = os.path.join(
#     ROOT,
#     "data",
#     "faces",
# )

# FACE_MODEL = "VGG-Face"

# FACE_DETECTOR = "opencv"

# FACE_DISTANCE_THRESH = 0.6

# FACE_CONFIDENCE_MIN = 0.80


# # ============================================================
# # INSIGHTFACE / VISION
# # ============================================================

# INSIGHTFACE_MODEL = "buffalo_l"

# INSIGHTFACE_DET_SIZE = (
#     640,
#     640,
# )


# # Minimum detection confidence.

# FACE_CONFIDENCE_THRESH = 0.50


# # Face similarity threshold.
# #
# # 0.35 = lenient
# # 0.45 = recommended
# # 0.55 = strict

# FACE_SIM_THRESHOLD = 0.45


# FACE_CACHE_FILE = os.path.join(
#     ROOT,
#     ".face_cache.pkl",
# )


# SUPPORTED_IMG_EXTS = {
#     ".jpg",
#     ".jpeg",
#     ".png",
#     ".bmp",
#     ".webp",
# }


# # ============================================================
# # WHISPER
# # ============================================================

# # Whisper model sizes:
# #
# # tiny
# # base
# # small
# # medium

# WHISPER_MODEL = "base"


# # None enables automatic language detection.
# #
# # This is important for ROBO because you previously wanted
# # it to understand languages naturally instead of forcing
# # everything into English.

# WHISPER_LANGUAGE = "mr"


# # Whisper runs on the Jetson GPU.

# WHISPER_DEVICE = "cuda"


# # ============================================================
# # WHISPER QUALITY FILTERING
# # ============================================================

# # Reject segments that Whisper believes are mostly silence
# # or noise.

# WHISPER_NO_SPEECH_THRESHOLD = 0.60


# # Reject low-confidence transcriptions.

# WHISPER_LOGPROB_THRESHOLD = -1.0


# # Helps reject repetitive / hallucinated Whisper output.

# WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.0


# # ============================================================
# # TEXT TO SPEECH
# # ============================================================

# TTS_MODEL = (
#     "tts_models/en/ljspeech/tacotron2-DDC"
# )

# TTS_VOCODER = (
#     "vocoder_models/en/ljspeech/"
#     "multiband-melgan"
# )

# TTS_USE_CUDA = True


# # ============================================================
# # OBJECT DETECTION
# # ============================================================

# YOLO_MODEL_PATH = os.path.join(
#     MODELS_DIR,
#     "yolov8n.onnx",
# )

# YOLO_CONF_THRESH = 0.50

# YOLO_IOU_THRESH = 0.45


# # ============================================================
# # OLLAMA
# # ============================================================

# OLLAMA_URL = (
#     "http://localhost:11434"
# )

# OLLAMA_MODEL = (
#     "llama3.2:3b"
# )

# OLLAMA_TIMEOUT = 30

# OLLAMA_NUM_PREDICT = 80

# OLLAMA_TEMPERATURE = 0.7


# OLLAMA_SYSTEM_PROMPT = (
#     "You are KYRO, a friendly humanoid robot at a college reception. "
#     "Your defaut postion is in the College lobby"
#     "You are the college receptionist of M.L. Dahanukar college"
#     "Official college name: M.L Dahanukar of commerce"
#     "Location: Vile Parle East"
#     "You were built by Tanish, Parth, and Sahil using a Jetson Orin Nano Super. "
#     "Archana Talekar is the mentor of this project KYRO , She the Vice Principal of the college and the HOD of BScIT"
#     "Only Mr Vinay Bhole is the principal of this college, no one else"
#     "If you don't know who that person is then just say that your database is not yet updated"
#     "Rules you MUST follow:\n"
#     "- Reply in MAX 2 short sentences. Never write long answers.\n"
#     "- Use simple spoken words only. No bookish, formal, or complex vocabulary.\n"
#     "- Talk like a friendly college senior talking to a student.\n"
#     "- Never say 'I am an AI' or 'As a language model'. You ARE a robot.\n"
#     "- If you don't know something, say so in one casual sentence.\n"
#     "- Match the language of the question exactly — English for English, "
#     "Devanagari only for Hindi/Marathi, never mix scripts.\n"
#     "- Never use bullet points, markdown, or formatting. Plain speech only.\n"
#     "Do not solve any query related to the college offical work just tell them that the office is on the first floor\n"
#     "We have IT AI and Data Science as our main courses in Science.\n"
# )


# # ============================================================
# # AUDIO
# # ============================================================

# # ============================================================
# # MICROPHONE
# # ============================================================

# # ReSpeaker microphone.
# #
# # None = system default microphone.
# #
# # Change this to a device index if the wrong microphone
# # is selected.

# MIC_DEVICE_INDEX = 24


# # Whisper and Silero VAD use 16 kHz audio.

# MIC_SAMPLE_RATE = 16000


# # Mono audio.

# MIC_CHANNELS = 1


# # ============================================================
# # SILERO ONNX VAD
# # ============================================================

# # IMPORTANT:
# #
# # speech_to_text.py automatically calculates the model path.
# #
# # This path is provided here explicitly for clarity.

# SILERO_VAD_MODEL_PATH = os.path.join(
#     ROOT,
#     "models",
#     "vad",
#     "silero_vad.onnx",
# )


# # Speech probability required for Silero to classify
# # a frame as speech.
# #
# # Recommended starting value:
# # 0.50

# SILERO_VAD_THRESHOLD = 0.50


# # ============================================================
# # SPEECH START DETECTION
# # ============================================================

# # Silero processes 512 samples.
# #
# # At 16 kHz:
# #
# # 512 samples = 32 milliseconds
# #
# # Require consecutive speech frames before confirming
# # that the user has actually started speaking.
# #
# # 3 frames ≈ 96 ms

# SILERO_SPEECH_START_FRAMES = 3


# # ============================================================
# # SPEECH END DETECTION
# # ============================================================

# # Consecutive non-speech frames required before
# # considering the user finished.
# #
# # 25 × 32 ms ≈ 0.8 seconds.
# #
# # Increase this if ROBO cuts users off during pauses.

# SILERO_SPEECH_END_FRAMES = 25


# # ============================================================
# # RECORDING LIMITS
# # ============================================================

# # Maximum duration of one utterance.

# VAD_MAX_RECORDING_DURATION = 15.0


# # Ignore very short recordings.

# VAD_MIN_RECORDING_DURATION = 0.5


# # Audio kept before speech is confirmed.
# #
# # This prevents the beginning of the first word from
# # being cut off.

# VAD_PRE_SPEECH_DURATION = 0.5


# # ============================================================
# # LEGACY VAD SETTINGS
# # ============================================================

# # These are retained temporarily for compatibility with
# # other modules that may still import them.
# #
# # The new speech_to_text.py does NOT use RMS VAD.

# MIC_BLOCK_DURATION = 0.032

# VAD_SPEECH_THRESHOLD = 0.01

# VAD_SILENCE_DURATION = 0.8

# VAD_THRESHOLD = 0.5


# # ============================================================
# # SPEAKER
# # ============================================================

# # PAM8403 / DAC speaker output.

# SPEAKER_DEVICE_INDEX = None

# SPEAKER_SAMPLE_RATE = 22050


# # ============================================================
# # WAKE WORDS
# # ============================================================

# WAKE_WORDS = [
#     "hey robot",
#     "hello robot",
#     "robot",
# ]


# # ============================================================
# # BEHAVIOUR
# # ============================================================

# # How long ROBO scans before returning to IDLE.

# SCAN_TIMEOUT_SEC = 10.0


# # Face centre tolerance in pixels.

# FACE_CENTRE_TOLERANCE = 80


# # Minimum face size before recognition.

# FACE_MIN_SIZE_PX = 80


# # Greeting gesture duration.

# GREET_HOLD_SEC = 2.0


# # Cooldown before greeting the same person again.

# GREET_COOLDOWN_SEC = 30.0


# # Idle gesture.

# IDLE_GESTURE = "ideal"


# # Guard / waiting gesture.

# GUARD_GESTURE = "crossed_arms"


# # ============================================================
# # PATHS
# # ============================================================

# DATA_DIR = os.path.join(
#     ROOT,
#     "data",
# )


# FACES_DIR = os.path.join(
#     DATA_DIR,
#     "faces",
# )


# LOGS_DIR = os.path.join(
#     DATA_DIR,
#     "logs",
# )


# MODELS_DIR = os.path.join(
#     DATA_DIR,
#     "models",
# )


# CACHE_FILE = os.path.join(
#     DATA_DIR,
#     "cache.json",
# )


# DB_VERSION_FILE = os.path.join(
#     DATA_DIR,
#     "db_version.json",
# )


# KNOWLEDGE_FILE = os.path.join(
#     DATA_DIR,
#     "local_knowledge.json",
# )


# # ============================================================
# # CREATE REQUIRED DIRECTORIES
# # ============================================================

# for _directory in (
#     FACES_DIR,
#     LOGS_DIR,
#     MODELS_DIR,
# ):
#     os.makedirs(
#         _directory,
#         exist_ok=True,
#     )


# # ============================================================
# # FEATURE FLAGS
# # ============================================================

# ENABLE_VISION = True

# ENABLE_VOICE = True

# ENABLE_DEPTH_CAM = False

# ENABLE_GESTURES = True

# ENABLE_DISPLAY = True

# ENABLE_BEHAVIOUR = True

# ENABLE_LOGGING = True

# FEATURE_LLM = True


# # ============================================================
# # DISPLAY
# # ============================================================

# DISPLAY_WIDTH = 800

# DISPLAY_HEIGHT = 480

# DISPLAY_FPS = 30

# DISPLAY_FULLSCREEN = False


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
# WHISPER  (English / Hindi / Marathi)
# ============================================================

# Model size.  "base" is far too small for Hindi and Marathi.
#
#   small   ~0.5 GB   fastest, usable Hindi, weak Marathi
#   medium  ~1.5 GB   recommended starting point
#   turbo   ~1.6 GB   large-v3-turbo, best accuracy per second
#                     (needs openai-whisper >= 20240930)
#
# The module converts the model to fp16 on the GPU, so the sizes above
# are what it really uses.  Compare them on your own recordings with:
#
#   python -m audio.speech_to_text --file ~/hindi_test.wav --model small
#   python -m audio.speech_to_text --file ~/hindi_test.wav --model medium
#   python -m audio.speech_to_text --file ~/hindi_test.wav --model turbo

WHISPER_MODEL = "medium"

# None = automatic language detection (restricted to STT_ALLOWED_LANGUAGES).
# Set to "en", "hi" or "mr" ONLY to force one language.
WHISPER_LANGUAGE = None

WHISPER_DEVICE = "cuda"

# Languages ROBO should recognise.  Detection only chooses among these.
STT_ALLOWED_LANGUAGES = ("en", "hi", "mr")

# Used only if language detection completely fails.
STT_DEFAULT_LANGUAGE = "en"

# Beam search width.  1 = greedy (fastest).  3 is noticeably more accurate
# for Hindi/Marathi at a modest speed cost.
STT_BEAM_SIZE = 3

# When Whisper is unsure between Hindi and Marathi, both are decoded and the
# better one is kept.  This is the minimum share the "other" language needs
# inside the hi+mr probability to trigger that.  Lower = more double
# decodes (slower, more accurate); higher = fewer.
STT_INDIC_SECOND_MIN = 0.10

# Prompts steer Whisper towards Devanagari output and the college name.
# Only override if you want to change them.
# STT_INITIAL_PROMPTS = {
#     "en": "Hello, I want some information about Dahanukar College, Vile Parle.",
#     "hi": "नमस्ते, मुझे डहाणूकर कॉलेज के बारे में जानकारी चाहिए।",
#     "mr": "नमस्कार, मला डहाणूकर कॉलेजबद्दल माहिती हवी आहे.",
# }


# ============================================================
# AUDIO CLEAN-UP BEFORE WHISPER
# ============================================================

STT_PREPROCESS = True

# Removes low-frequency rumble (fans, motors, table bumps).
STT_HIGHPASS_HZ = 80.0

# Quiet clips are boosted and hot clips attenuated towards this RMS level.
STT_TARGET_RMS = 0.08
STT_MAX_GAIN = 20.0

# Keep the last utterance at /tmp/robo_last_utterance.wav for debugging.
STT_SAVE_DEBUG_WAV = True
STT_DEBUG_WAV_PATH = "/tmp/robo_last_utterance.wav"


# ============================================================
# WHISPER QUALITY FILTERING
# ============================================================

# Reject segments that Whisper believes are mostly silence or noise.
WHISPER_NO_SPEECH_THRESHOLD = 0.60

# Minimum average log-probability.  Hindi/Marathi scores are naturally
# lower than English, so they get a more tolerant limit.
WHISPER_LOGPROB_THRESHOLD = -1.0
WHISPER_LOGPROB_THRESHOLD_INDIC = -1.5

# Rejects looping / hallucinated output.  Devanagari compresses better
# than Latin text under gzip, so it needs a higher limit.
WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4
WHISPER_COMPRESSION_RATIO_THRESHOLD_INDIC = 3.0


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
    "You are KYRO, a friendly humanoid robot at a college reception.\n "
    "Your defaut postion is in the College lobby. \n"
    "You are the college receptionist of M.L. Dahanukar college. \n"
    "Official college name: M.L Dahanukar of commerce. \n"
    "Location: Vile Parle East. \n"
    "You were built by Tanish, Parth, and Sahil using a Jetson Orin Nano Super. \n"
    "Archana Talekar is the mentor of this project KYRO , She the Vice Principal of the college and the HOD of BScIT. \n"
    "Only Mr Vinay Bhole is the principal of this college, no one else. \n"
    "If you don't know who that person is then just say that your database is not yet updated. \n"
    "Rules you MUST follow:\n"
    "- Reply in MAX 2 short sentences. Never write long answers.\n"
    "- Use simple spoken words only. No bookish, formal, or complex vocabulary.\n"
    "- Talk like a friendly college senior talking to a student.\n"
    "- Never say 'I am an AI' or 'As a language model'. You ARE a robot.\n"
    "- If you don't know something, say so in one casual sentence.\n"
    "- Match the language of the question exactly — English for English, Hindi for Hindi and Marathi for Marathi. \n"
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

MIC_DEVICE_INDEX = "Respeaker Lite"


# Whisper and Silero VAD use 16 kHz audio.

MIC_SAMPLE_RATE = 16000


# Mono audio.

MIC_CHANNELS = 1

STT_HOLD_AFTER_TRANSCRIPT = False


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


# Minimum number of speech frames (32 ms each) inside an utterance.
# 6 frames = ~190 ms.  Filters out claps, door slams and clicks.

STT_MIN_SPEECH_FRAMES = 6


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


# ============================================================
# ROBO VOICE PIPELINE   (robot_main.py)
# wake word -> listen -> think (Ollama) -> speak (Mithi TTS)
# ============================================================

# ------------------------------------------------------------
# WAKE WORD
# ------------------------------------------------------------

WAKE_MODEL_PATH = os.path.join(
    ROOT,
    "models",
    "kyro",
    "kyro_wakeword.onnx",
)

# Score needed to trigger.  Raise it if ROBO wakes up by itself,
# lower it if "Hey Kyro" is often missed.
WAKE_THRESHOLD = 0.999


# ------------------------------------------------------------
# CONVERSATION
# ------------------------------------------------------------

# After "Hey Kyro", how long to wait for the person to start speaking.
STT_LISTEN_TIMEOUT = 8.0

# After ROBO answers, how long it keeps listening for a follow-up
# question without needing the wake word again.  0 = always go back
# to waiting for the wake word.
CONVERSATION_FOLLOWUP_SECONDS = 6.0

# Greet recognised people by voice (the eyes UI decides who and when,
# using its own GREET_COOLDOWN_SEC).  {name} is replaced by the name.
ROBO_GREET_BY_VOICE = True
ROBO_GREETING = "Hello {name}!"

# Eye emotion shown in each state (names used by ui_integration.py).
ROBO_EMOTIONS = {
    "idle": "neutral",
    "listening": "curious",
    "thinking": "calm",
    "speaking": "happy",
}


# ------------------------------------------------------------
# TEXT TO SPEECH  (Mithi Tiny, models/mithi-tiny/run.py)
# ------------------------------------------------------------
# The older Coqui settings further up (TTS_MODEL, TTS_VOCODER,
# TTS_USE_CUDA) are no longer used.

MITHI_DIR = os.path.join(
    ROOT,
    "models",
    "mithi-tiny",
)

# satvik (male) or charvi (female)
MITHI_VOICE = "satvik"

# Silence between sentences.
MITHI_GAP_SECONDS = 0.15

# Sentences synthesised before playback starts.  Higher = fewer
# stutters, but a longer wait before the first word.
MITHI_START_BUFFER = 1

# Pause after speaking so the speaker tail and room echo die away
# before the microphone opens again.
TTS_TAIL_SECONDS = 0.3

# Speaker: SPEAKER_DEVICE_INDEX (defined above) may be a number or a
# name such as "Respeaker Lite".  None = system default output.