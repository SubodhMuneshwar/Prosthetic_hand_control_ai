"""
Dataset Collection Utility (MediaPipe Tasks API).
Automatically downloads the task model, tracks hand landmarks,
and logs 73-dimensional features into data/gesture_data.csv.
"""
import os
import cv2
import csv
import time
import urllib.request
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import config
from feature_extraction import HandFeatureExtractor

# Skeletal connections for visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm Base
]

def ensure_model_file():
    """Downloads Google's official Hand Landmarker model if not present."""
    model_path = os.path.join(config.MODEL_DIR, "hand_landmarker.task")
    if not os.path.exists(model_path):
        print("[System] Downloading hand_landmarker.task model file...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print(f"[System] Model downloaded successfully to: {model_path}")
    return model_path

def draw_custom_landmarks(frame, landmarks):
    """Draws hand skeleton and landmark points on the frame using OpenCV."""
    h, w, _ = frame.shape
    coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connection lines
    for p1, p2 in HAND_CONNECTIONS:
        cv2.line(frame, coords[p1], coords[p2], (0, 255, 0), 2)

    # Draw landmark joints
    for pt in coords:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)

def initialize_csv(file_path: str, feature_dim: int):
    """Creates the CSV file with headers if it does not exist."""
    if not os.path.exists(file_path):
        headers = [f"feat_{i}" for i in range(feature_dim)] + ["label"]
        with open(file_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

def main():
    model_path = ensure_model_file()
    extractor = HandFeatureExtractor()

    # Initialize MediaPipe Tasks Hand Landmarker
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=config.MAX_NUM_HANDS,
        min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=config.MIN_TRACKING_CONFIDENCE
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    initialize_csv(config.CSV_PATH, feature_dim=73)

    current_label = 0
    samples_collected = {k: 0 for k in config.GESTURE_LABELS.keys()}
    recording = False

    # Read existing sample counts if dataset already exists
    if os.path.exists(config.CSV_PATH):
        try:
            data = np.genfromtxt(config.CSV_PATH, delimiter=",", skip_header=1)
            if data.ndim > 1 and data.shape[0] > 0:
                labels = data[:, -1].astype(int)
                for lbl in config.GESTURE_LABELS.keys():
                    samples_collected[lbl] = int(np.sum(labels == lbl))
        except Exception:
            pass

    print("\n=== Data Collector Active ===")
    print("Press SPACE to toggle recording | Keys [0-4] to select gesture | 'Q' to exit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("[Error] Camera frame capture failed.")
            break

        # Mirror image for intuitive feedback
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        hand_detected = False
        features = None

        if detection_result.hand_landmarks:
            hand_detected = True
            landmarks = detection_result.hand_landmarks[0]
            draw_custom_landmarks(frame, landmarks)
            features = extractor.extract_features(landmarks)

        # Save features when recording is active
        if recording and hand_detected and features is not None:
            with open(config.CSV_PATH, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(list(features) + [current_label])
            samples_collected[current_label] += 1
            time.sleep(0.04)  # ~25 samples per second

        # --- UI Telemetry Overlay ---
        status_color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(frame, f"STATUS: {'RECORDING' if recording else 'STANDBY'}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Active Class: [{current_label}] {config.GESTURE_LABELS[current_label]}", 
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        y_offset = 90
        for k, name in config.GESTURE_LABELS.items():
            cv2.putText(frame, f"Key {k}: {name:<6} -> {samples_collected[k]} samples", 
                        (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y_offset += 22

        cv2.putText(frame, "Controls: [0-4]: Select Class | [SPACE]: Toggle Record | [Q]: Quit", 
                    (15, config.FRAME_HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("Prosthetic Dataset Collection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == 32:  # SPACEBAR
            recording = not recording
        elif key in [ord(str(i)) for i in config.GESTURE_LABELS.keys()]:
            current_label = int(chr(key))

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Finished] Dataset updated at: {config.CSV_PATH}")

if __name__ == "__main__":
    main()