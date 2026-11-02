"""
vision/camera.py
----------------
CSI Camera interface for Waveshare IMX219-160 8MP on Jetson Orin Nano Super (JetPack 6.x / L4T 36.x).

Uses GStreamer nvarguscamerasrc pipeline for hardware-accelerated ISP processing.
Singleton pattern — safe to import from multiple modules without reopening the camera.

Usage:
    from vision.camera import Camera

    cam = Camera.get_instance()
    frame = cam.get_frame()   # numpy BGR frame, or None on failure
    cam.release()

recomendation
One thing I'd recommend before moving on:
grep -R "VideoCapture(" .grep -R "Camera.get_instance" .
Make sure the entire robot codebase uses only your singleton Camera.get_instance() and that there are no stray cv2.VideoCapture(...) calls elsewhere competing for the CSI camera.
"""

import cv2
import threading
import logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# GStreamer pipeline helpers
# ──────────────────────────────────────────────

# def _build_gstreamer_pipeline(
#     sensor_id: int = 0,
#     capture_width: int = 1280,
#     capture_height: int = 720,
#     display_width: int = 1280,
#     display_height: int = 720,
#     framerate: int = 30,
#     flip_method: int = 0,          # 0 = no flip; 2 = 180° (if camera is mounted upside-down)
# ) -> str:
#     """
#     Build a GStreamer pipeline string for the IMX219 CSI camera.

#     flip_method values:
#         0  – none
#         1  – counterclockwise
#         2  – rotate-180
#         3  – clockwise
#         4  – horizontal flip
#         5  – upper-right diagonal flip
#         6  – vertical flip
#         7  – upper-left diagonal flip

#     The IMX219-160 has a 160° FOV lens with IR-cut filter.
#     1280×720 @ 30fps is the recommended balance between FOV coverage
#     and inference speed for face detection on Jetson Orin Nano Super.
#     """
#     return (
#         f"nvarguscamerasrc sensor-id={sensor_id} ! "
#         f"video/x-raw(memory:NVMM), "
#         f"width=(int){capture_width}, height=(int){capture_height}, "
#         f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
#         f"nvvidconv flip-method={flip_method} ! "
#         f"video/x-raw, width=(int){display_width}, height=(int){display_height}, "
#         f"format=(string)BGRx ! "
#         f"videoconvert ! "
#         f"video/x-raw, format=(string)BGR ! "
#         f"appsink drop=1"
#     )

def _build_gstreamer_pipeline(
    sensor_id: int = 0,
    capture_width: int = 1280,
    capture_height: int = 720,
    display_width: int = 1280,
    display_height: int = 720,
    framerate: int = 30,
    flip_method: int = 0,
) -> str:
    """
    Build a robust GStreamer pipeline string optimized for OpenCV's cv2.VideoCapture
    on Jetson Orin series boards.
    """
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=(string)BGR ! "
        f"appsink drop=True sync=False emit-signals=True max-buffers=1"
    )


# ──────────────────────────────────────────────
# Camera class
# ──────────────────────────────────────────────

class Camera:
    """
    Thread-safe singleton CSI camera wrapper.

    Reads frames in a background thread and caches the latest one,
    so callers always get the most recent frame without blocking on I/O.

    Also exported as CameraStream for compatibility with controller.py
    and behavior_manager.py (see bottom of file).
    """

    _instance = None
    _lock = threading.Lock()

    # ── Constructor ──────────────────────────────

    def __init__(
        self,
        sensor_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        flip_method: int = 0,
        display_width: int = None,
        display_height: int = None,
    ):
        # width/height      = sensor capture mode (must be a real sensor mode)
        # display_w/h       = size of the frames you receive. If smaller than the
        #                     capture size, nvvidconv downscales on the Jetson's
        #                     hardware (VIC) so the CPU never touches 720p pixels.
        display_width = display_width or width
        display_height = display_height or height
        self._width = display_width
        self._height = display_height
        self._fps = fps

        pipeline = _build_gstreamer_pipeline(
            sensor_id=sensor_id,
            capture_width=width,
            capture_height=height,
            display_width=display_width,
            display_height=display_height,
            framerate=fps,
            flip_method=flip_method,
        )

        logger.info(f"[Camera] Opening GStreamer pipeline:\n  {pipeline}")

        self._cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        if not self._cap.isOpened():
            raise RuntimeError(
                "[Camera] Failed to open CSI camera via GStreamer. "
                "Check: (1) camera ribbon is seated, (2) nvarguscamerasrc is available, "
                "(3) no other process is using the camera."
            )

        # Background reader state
        self._frame = None
        self._frame_id = 0
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

        logger.info(f"[Camera] Initialized — {width}×{height} @ {fps}fps (sensor_id={sensor_id})")

    # ── Singleton accessor ───────────────────────

    @classmethod
    def get_instance(
        cls,
        sensor_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        flip_method: int = 0,
        display_width: int = None,
        display_height: int = None,
    ) -> "Camera":
        """
        Return the shared Camera instance, creating it on first call.
        All subsequent calls return the same object regardless of arguments.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(
                        sensor_id=sensor_id,
                        width=width,
                        height=height,
                        fps=fps,
                        flip_method=flip_method,
                        display_width=display_width,
                        display_height=display_height,
                    )
        return cls._instance

    # ── Background reader ────────────────────────

    def _reader_loop(self):
        """Continuously grab frames from the camera into a cached slot."""
        while self._running:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                with self._frame_cond:
                    self._frame = frame
                    self._frame_id += 1
                    self._frame_cond.notify_all()
            # No sleep — grab as fast as the pipeline delivers

    # ── Public API ───────────────────────────────

    def get_frame(self):
        """
        Return the latest BGR frame as a numpy array (H, W, 3), or None
        if no frame has been captured yet.

        This call never blocks on camera I/O.
        """
        with self._frame_lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def get_new_frame(self, last_id: int = 0, timeout: float = 0.2):
        """
        Block until a frame NEWER than `last_id` arrives (or timeout), then
        return (frame_id, frame_copy). On timeout returns (last_id, None).

        Use this in processing loops instead of polling get_frame(): you never
        process the same frame twice and you never wait longer than one frame
        interval, so latency is minimal and no CPU is wasted on duplicates.
        """
        with self._frame_cond:
            if self._frame_id <= last_id:
                self._frame_cond.wait(timeout)
            if self._frame is None or self._frame_id <= last_id:
                return last_id, None
            return self._frame_id, self._frame.copy()

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> int:
        return self._fps

    def is_open(self) -> bool:
        return self._cap.isOpened() and self._running

    def set_doze(self, dozing: bool) -> None:
        """
        Hint to the camera that the robot is entering or leaving DOZE mode.
        In DOZE the background reader keeps running (camera stays open) but
        we simply note the mode so callers can query it if needed.
        Heavy throttling is handled by FPSController in behavior_manager —
        no GStreamer changes needed here.
        """
        self._dozing = dozing
        logger.info(f"[Camera] doze={'ON' if dozing else 'OFF'}")

    @property
    def is_dozing(self) -> bool:
        return getattr(self, "_dozing", False)

    def stop(self) -> None:
        """Alias for release() — for backwards compatibility."""
        self.release()

    def release(self):
        """
        Stop the reader thread and release the camera device.
        Safe to call multiple times — subsequent calls are no-ops.
        Includes a short sleep after cap.release() so GStreamer/Argus
        can drain its internal objects before Python tears down,
        preventing the 'client objects still exist' segfault on Jetson.
        """
        if not self._running:
            return   # already released — prevent double-release segfault
        self._running = False
        self._thread.join(timeout=2.0)
        if self._cap.isOpened():
            self._cap.release()
        import time
        time.sleep(0.5)   # let Argus drain — prevents segfault on Jetson
        logger.info("[Camera] Released.")

        # Reset singleton so it can be re-opened if needed
        with Camera._lock:
            Camera._instance = None


# ──────────────────────────────────────────────
# Compatibility alias
# controller.py and behavior_manager.py import CameraStream.
# Camera and CameraStream are the same class — use either name.
# ──────────────────────────────────────────────
CameraStream = Camera

# """
# vision/camera.py
# ----------------
# CSI Camera interface for Waveshare IMX219-160 8MP on Jetson Orin Nano Super (JetPack 6.x / L4T 36.x).

# Uses GStreamer nvarguscamerasrc pipeline for hardware-accelerated ISP processing.
# Singleton pattern — safe to import from multiple modules without reopening the camera.

# Usage:
#     from vision.camera import Camera

#     cam = Camera.get_instance()
#     frame = cam.get_frame()   # numpy BGR frame, or None on failure
#     cam.release()
# """

# import cv2
# import threading
# import logging

# logger = logging.getLogger(__name__)


# # ──────────────────────────────────────────────
# # GStreamer pipeline helpers
# # ──────────────────────────────────────────────

# def _build_gstreamer_pipeline(
#     sensor_id: int = 0,
#     capture_width: int = 1280,
#     capture_height: int = 720,
#     display_width: int = 1280,
#     display_height: int = 720,
#     framerate: int = 30,
#     flip_method: int = 0,          # 0 = no flip; 2 = 180° (if camera is mounted upside-down)
# ) -> str:
#     """
#     Build a GStreamer pipeline string for the IMX219 CSI camera.

#     flip_method values:
#         0  – none
#         1  – counterclockwise
#         2  – rotate-180
#         3  – clockwise
#         4  – horizontal flip
#         5  – upper-right diagonal flip
#         6  – vertical flip
#         7  – upper-left diagonal flip

#     The IMX219-160 has a 160° FOV lens with IR-cut filter.
#     1280×720 @ 30fps is the recommended balance between FOV coverage
#     and inference speed for face detection on Jetson Orin Nano Super.
#     """
#     return (
#         f"nvarguscamerasrc sensor-id={sensor_id} ! "
#         f"video/x-raw(memory:NVMM), "
#         f"width=(int){capture_width}, height=(int){capture_height}, "
#         f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
#         f"nvvidconv flip-method={flip_method} ! "
#         f"video/x-raw, width=(int){display_width}, height=(int){display_height}, "
#         f"format=(string)BGRx ! "
#         f"videoconvert ! "
#         f"video/x-raw, format=(string)BGR ! "
#         f"appsink drop=1"
#     )


# # ──────────────────────────────────────────────
# # Camera class
# # ──────────────────────────────────────────────

# class Camera:
#     """
#     Thread-safe singleton CSI camera wrapper.

#     Reads frames in a background thread and caches the latest one,
#     so callers always get the most recent frame without blocking on I/O.

#     Also exported as CameraStream for compatibility with controller.py
#     and behavior_manager.py (see bottom of file).
#     """

#     _instance = None
#     _lock = threading.Lock()

#     # ── Constructor ──────────────────────────────

#     def __init__(
#         self,
#         sensor_id: int = 0,
#         width: int = 1280,
#         height: int = 720,
#         fps: int = 30,
#         flip_method: int = 0,
#     ):
#         self._width = width
#         self._height = height
#         self._fps = fps

#         pipeline = _build_gstreamer_pipeline(
#             sensor_id=sensor_id,
#             capture_width=width,
#             capture_height=height,
#             display_width=width,
#             display_height=height,
#             framerate=fps,
#             flip_method=flip_method,
#         )

#         logger.info(f"[Camera] Opening GStreamer pipeline:\n  {pipeline}")

#         self._cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

#         if not self._cap.isOpened():
#             raise RuntimeError(
#                 "[Camera] Failed to open CSI camera via GStreamer. "
#                 "Check: (1) camera ribbon is seated, (2) nvarguscamerasrc is available, "
#                 "(3) no other process is using the camera."
#             )

#         # Background reader state
#         self._frame = None
#         self._frame_lock = threading.Lock()
#         self._running = True
#         self._thread = threading.Thread(target=self._reader_loop, daemon=True)
#         self._thread.start()

#         logger.info(f"[Camera] Initialized — {width}×{height} @ {fps}fps (sensor_id={sensor_id})")

#     # ── Singleton accessor ───────────────────────

#     @classmethod
#     def get_instance(
#         cls,
#         sensor_id: int = 0,
#         width: int = 1280,
#         height: int = 720,
#         fps: int = 30,
#         flip_method: int = 0,
#     ) -> "Camera":
#         """
#         Return the shared Camera instance, creating it on first call.
#         All subsequent calls return the same object regardless of arguments.
#         """
#         if cls._instance is None:
#             with cls._lock:
#                 if cls._instance is None:
#                     cls._instance = cls(
#                         sensor_id=sensor_id,
#                         width=width,
#                         height=height,
#                         fps=fps,
#                         flip_method=flip_method,
#                     )
#         return cls._instance

#     # ── Background reader ────────────────────────

#     def _reader_loop(self):
#         """Continuously grab frames from the camera into a cached slot."""
#         while self._running:
#             ret, frame = self._cap.read()
#             if ret and frame is not None:
#                 with self._frame_lock:
#                     self._frame = frame
#             # No sleep — grab as fast as the pipeline delivers

#     # ── Public API ───────────────────────────────

#     def get_frame(self):
#         """
#         Return the latest BGR frame as a numpy array (H, W, 3), or None
#         if no frame has been captured yet.

#         This call never blocks on camera I/O.
#         """
#         with self._frame_lock:
#             if self._frame is None:
#                 return None
#             return self._frame.copy()

#     @property
#     def width(self) -> int:
#         return self._width

#     @property
#     def height(self) -> int:
#         return self._height

#     @property
#     def fps(self) -> int:
#         return self._fps

#     def is_open(self) -> bool:
#         return self._cap.isOpened() and self._running

#     def set_doze(self, dozing: bool) -> None:
#         """
#         Hint to the camera that the robot is entering or leaving DOZE mode.
#         In DOZE the background reader keeps running (camera stays open) but
#         we simply note the mode so callers can query it if needed.
#         Heavy throttling is handled by FPSController in behavior_manager —
#         no GStreamer changes needed here.
#         """
#         self._dozing = dozing
#         logger.info(f"[Camera] doze={'ON' if dozing else 'OFF'}")

#     @property
#     def is_dozing(self) -> bool:
#         return getattr(self, "_dozing", False)

#     def stop(self) -> None:
#         """Alias for release() — for backwards compatibility."""
#         self.release()

#     def release(self):
#         """Stop the reader thread and release the camera device."""
#         self._running = False
#         self._thread.join(timeout=2.0)
#         if self._cap.isOpened():
#             self._cap.release()
#         logger.info("[Camera] Released.")

#         # Reset singleton so it can be re-opened if needed
#         with Camera._lock:
#             Camera._instance = None


# # ──────────────────────────────────────────────
# # Compatibility alias
# # controller.py and behavior_manager.py import CameraStream.
# # Camera and CameraStream are the same class — use either name.
# # ──────────────────────────────────────────────
# CameraStream = Camera