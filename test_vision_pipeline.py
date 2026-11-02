"""
test_vision_pipeline.py
=======================
Live integration test for:
    Camera -> FaceDetector -> FaceRecogniser

Run from the Robotics_Jetson project root:
    python3 test_vision_pipeline.py

Press Q or ESC to quit.
Press R to reload the enrolled face database/cache.
"""

import sys
import time
import logging

import cv2
import config

from vision.camera import Camera
from vision.face_detect import FaceDetector
from vision.face_recognition import FaceRecogniser


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    camera = None
    detector = None
    recogniser = None

    try:
        print("\n[TEST] Initializing camera...")
        camera = Camera.get_instance()
        print("[OK] Camera initialized.")

        print("\n[TEST] Loading face detector / InsightFace...")
        detector = FaceDetector(config)
        print("[OK] Face detector initialized.")

        print("\n[TEST] Loading enrolled-face recogniser...")
        # Share the detector's InsightFace app; do not load a second model.
        recogniser = FaceRecogniser(config, detector)
        print("[OK] Face recogniser initialized.")
        print(f"[INFO] Enrolled people: {recogniser.known_people}")
        print(f"[INFO] Stored face encodings: {recogniser.encoding_count}")

        if recogniser.encoding_count == 0:
            print(
                "\n[WARNING] No enrolled face encodings were loaded. "
                "Check the faces/ directory and config.FACES_DIR."
            )

        print("\n[TEST] Starting live pipeline. Press Q or ESC to quit; R to reload.")
        window_name = "Vision Pipeline Test"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        previous_time = time.time()
        fps = 0.0
        frame_number = 0
        last_status_time = 0.0

        while True:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            frame_number += 1
            display = frame.copy()

            # Detector performs face detection and supplies each face embedding.
            faces = detector.detect(frame)

            for face_box in faces:
                result = recogniser.identify(face_box)

                x, y, w, h = face_box.bbox
                x = max(0, int(x))
                y = max(0, int(y))
                w = max(1, int(w))
                h = max(1, int(h))

                label = (
                    f"{result.name} | sim={result.confidence:.3f}"
                    if result.is_known
                    else f"Unknown | sim={result.confidence:.3f}"
                )

                # Green = recognized, red = unknown.
                box_color = (0, 200, 0) if result.is_known else (0, 0, 255)
                cv2.rectangle(display, (x, y), (x + w, y + h), box_color, 2)

                text_y = max(25, y - 10)
                cv2.putText(
                    display,
                    label,
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    box_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    f"det={face_box.confidence:.2f}",
                    (x, min(display.shape[0] - 8, y + h + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 200, 0),
                    1,
                    cv2.LINE_AA,
                )

            now = time.time()
            elapsed = now - previous_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0 else (0.85 * fps + 0.15 * instant_fps)
            previous_time = now

            cv2.putText(
                display,
                f"Faces: {len(faces)}  FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, display)

            # Periodic terminal status so the test is observable even if
            # the OpenCV window is not being inspected closely.
            if now - last_status_time >= 3.0:
                print(
                    f"[LIVE] frame={frame_number}, faces={len(faces)}, "
                    f"fps={fps:.1f}"
                )
                last_status_time = now

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("r"), ord("R")):
                print("[TEST] Reloading enrolled faces...")
                recogniser.reload()
                print(f"[INFO] Enrolled people: {recogniser.known_people}")
                print(f"[INFO] Stored face encodings: {recogniser.encoding_count}")

    except KeyboardInterrupt:
        print("\n[TEST] Interrupted by user.")
    except Exception as exc:
        print(f"\n[ERROR] Vision pipeline test failed: {exc}", file=sys.stderr)
        raise
    finally:
        cv2.destroyAllWindows()

        # Release the camera wrapper. FaceDetector.release() clears its app
        # reference; no separate model is loaded by FaceRecogniser.
        if detector is not None:
            try:
                detector.release()
            except Exception as exc:
                print(f"[WARN] Detector cleanup issue: {exc}")

        if camera is not None:
            try:
                camera.release()
            except Exception as exc:
                print(f"[WARN] Camera cleanup issue: {exc}")

        print("[TEST] Cleanup complete.")


if __name__ == "__main__":
    main()