"""
vision/object_detect.py
-----------------------
Object detection stub — ready for YOLOv8 / YOLOv11 integration.

This file is intentionally a skeleton. Nothing here runs inference yet.
Drop in your YOLO implementation where the TODO comments indicate.

Recommended approach for Jetson Orin Nano Super (JetPack 6.x):
    • Use Ultralytics YOLOv8 or YOLOv11 with TensorRT export for best performance.
    • Export the model once:
        yolo export model=yolov8n.pt format=engine device=0   # creates yolov8n.engine
    • Then load the .engine file here for ~5–10× faster inference vs ONNX.

Install when ready:
    pip install ultralytics

Usage (once implemented):
    from vision.object_detect import ObjectDetector, Detection

    detector = ObjectDetector(model_path="data/models/yolov8n.engine")
    detections = detector.detect(frame)
    for d in detections:
        print(d.label, d.confidence, d.bbox)
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class Detection:
    """
    A single detected object.

    Attributes:
        label       : COCO class label string (e.g. "person", "chair", "bottle").
        confidence  : Detection confidence in [0, 1].
        bbox        : [x1, y1, x2, y2] in pixel coordinates.
        class_id    : Integer COCO class ID.
    """
    label: str
    confidence: float
    bbox: List[int]          # [x1, y1, x2, y2]
    class_id: int = -1


# ──────────────────────────────────────────────
# Detector stub
# ──────────────────────────────────────────────

class ObjectDetector:
    """
    YOLO object detector — stub implementation.

    This class compiles and is importable now, but detect() returns an empty
    list until the YOLO backend is wired in (see TODO sections below).

    Args:
        model_path   : Path to the YOLO model file.
                       Supported formats: .pt (PyTorch), .onnx, .engine (TensorRT).
                       Recommended for Jetson: TensorRT .engine file.
        conf_thresh  : Minimum confidence threshold (default 0.4).
        iou_thresh   : NMS IoU threshold (default 0.45).
        device       : Inference device — "cuda:0", "cpu", or "0" (GPU index string).
        img_size     : Inference input resolution. 640 is standard YOLOv8 default.
    """

    def __init__(
        self,
        model_path: str = "data/models/yolov8n.engine",
        conf_thresh: float = 0.4,
        iou_thresh: float = 0.45,
        device: str = "0",         # "0" = first GPU on Jetson
        img_size: int = 640,
    ):
        self._model_path = model_path
        self._conf = conf_thresh
        self._iou = iou_thresh
        self._device = device
        self._img_size = img_size

        self._model = None         # Populated in _load_model() when implemented
        self._is_ready = False

        # ── TODO: Uncomment and call _load_model() once YOLO is installed ──
        # self._load_model()

        logger.info(
            f"[ObjectDetector] Stub initialised — model_path='{model_path}'. "
            "Implement _load_model() to activate inference."
        )

    # ── Model loading (implement this) ───────────

    def _load_model(self):
        """
        TODO: Load the YOLO model.

        Recommended implementation (Ultralytics YOLOv8 / YOLOv11):

            from ultralytics import YOLO
            self._model = YOLO(self._model_path)
            self._model.to(self._device)
            self._is_ready = True
            logger.info(f"[ObjectDetector] Model loaded from {self._model_path}")

        For TensorRT .engine files, Ultralytics handles them transparently —
        just pass the .engine path as model_path.
        """
        raise NotImplementedError(
            "[ObjectDetector] _load_model() is not yet implemented. "
            "See the docstring for instructions."
        )

    # ── Public API ───────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run object detection on a BGR frame.

        Args:
            frame : BGR numpy array from camera.get_frame().

        Returns:
            List of Detection objects sorted by confidence (highest first).
            Returns empty list while the model is not yet loaded.

        TODO: Implement inference below once _load_model() is done.

        Recommended implementation (Ultralytics):

            if not self._is_ready or frame is None:
                return []

            results = self._model.predict(
                source=frame,
                conf=self._conf,
                iou=self._iou,
                imgsz=self._img_size,
                device=self._device,
                verbose=False,
            )

            detections = []
            for r in results:
                for box in r.boxes:
                    detections.append(Detection(
                        label=self._model.names[int(box.cls)],
                        confidence=float(box.conf),
                        bbox=[int(v) for v in box.xyxy[0]],
                        class_id=int(box.cls),
                    ))
            detections.sort(key=lambda d: d.confidence, reverse=True)
            return detections
        """
        if not self._is_ready:
            # Stub: silently return nothing until implemented
            return []

        # ── Inference goes here (see docstring above) ──
        return []

    def draw(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        color: tuple = (255, 165, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on a copy of frame.

        Works independently of whether the model is loaded —
        useful for testing with manually constructed Detection objects.
        """
        import cv2
        out = frame.copy()
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            label = f"{d.label} {d.confidence:.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                out, label, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness,
            )
        return out

    @property
    def is_ready(self) -> bool:
        """True once the YOLO model is loaded and ready for inference."""
        return self._is_ready

    @property
    def model_path(self) -> str:
        return self._model_path