"""
Main Execution Script for Intelligent Prosthetic Hand Control System.
Compatible with MediaPipe 1.0+ Tasks Vision API.
"""
import cv2
import time
import os
import urllib.request
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import config
from feature_extraction import HandFeatureExtractor
from intent_engine import IntentPredictor
from serial_controller import ArduinoSerialController

# Skeletal connections for hand landmark rendering
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm base
]


def ensure_model_asset():
    """Downloads Google's official Hand Landmarker task bundle if not present."""
    model_path = os.path.join(config.MODEL_DIR, "hand_landmarker.task")
    if not os.path.exists(model_path):
        print("[MediaPipe] Downloading hand_landmarker.task asset...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print("[MediaPipe] Download complete.")
    return model_path


def draw_hand_mesh(frame, landmarks):
    """Draws hand joints and skeletal connections onto OpenCV frame."""
    h, w, _ = frame.shape
    pixel_points = []

    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        pixel_points.append((cx, cy))
        cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    for p1, p2 in HAND_CONNECTIONS:
        cv2.line(frame, pixel_points[p1], pixel_points[p2], (255, 255, 255), 2)


def draw_hud(frame, current_gesture, confidence, velocity, tx_status, fps):
    """Renders real-time telemetry diagnostics overlay."""
    h, w, _ = frame.shape
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    status_color = (0, 255, 0) if confidence >= config.CONFIDENCE_THRESHOLD else (0, 165, 255)

    cv2.putText(frame, f"PREDICTED INTENT: {current_gesture}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(frame, f"Confidence: {confidence * 100:.1f}% | Velocity: {velocity:.2f} | FPS: {fps:.0f}", 
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    hw_color = (0, 255, 0) if "SENT" in tx_status or "ONLINE" in tx_status else (150, 150, 150)
    cv2.putText(frame, f"STATUS: {tx_status}", (w - 260, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hw_color, 2)
    
    # Progress bar
    bar_x, bar_y, bar_w, bar_h = 15, 70, 200, 8
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_w = int(bar_w * min(max(confidence, 0.0), 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), status_color, -1)


def main():
    if not os.path.exists(config.MODEL_PATH) or not os.path.exists(config.SCALER_PATH):
        print("[Error] Model or Scaler missing. Run train_model.py first.")
        return

    print("[System] Loading machine learning artifacts...")
    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)

    # Initialize MediaPipe Tasks Landmarker
    model_asset_path = ensure_model_asset()
    base_options = mp_python.BaseOptions(model_asset_path=model_asset_path)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=config.MAX_NUM_HANDS,
        min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=config.MIN_TRACKING_CONFIDENCE
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    extractor = HandFeatureExtractor()
    intent_engine = IntentPredictor(
        model=model,
        scaler=scaler,
        window_size=config.TEMPORAL_WINDOW_SIZE,
        confidence_threshold=config.CONFIDENCE_THRESHOLD
    )
    serial_manager = ArduinoSerialController(
        port=config.SERIAL_PORT,
        baud_rate=config.BAUD_RATE,
        enabled=config.ENABLE_SERIAL
    )

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    prev_time = time.time()
    tx_status = "IDLE"

    print("[System] Real-time pipeline active. Press 'q' to quit, 'e' for emergency stop.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Wrap frame in MediaPipe Image format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        gesture_name = "NO HAND"
        confidence = 0.0
        velocity = 0.0

        if detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            hand_lms = detection_result.hand_landmarks[0]
            draw_hand_mesh(frame, hand_lms)

            # 1. Feature extraction (73D)
            features = extractor.extract_features(hand_lms)

            # 2. Intent decoding
            decision = intent_engine.process_frame(features)
            class_id = decision["class_id"]
            confidence = decision["confidence"]
            velocity = decision["feature_velocity"]
            gesture_name = config.GESTURE_LABELS.get(class_id, "UNKNOWN")

            # 3. Hardware dispatch
            if decision["intent_triggered"]:
                dispatched = serial_manager.send_command(
                    gesture_name, 
                    debounce_sec=config.DEBOUNCE_TIME_SEC
                )
                tx_status = f"SENT: {gesture_name}" if dispatched else "HOLD (DEBOUNCE)"
            else:
                tx_status = "ANALYZING INTENT"
        else:
            intent_engine.reset()
            tx_status = "STANDBY"

        draw_hud(frame, gesture_name, confidence, velocity, tx_status, fps)
        cv2.imshow("Intelligent Prosthetic Hand Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('e'):
            serial_manager.send_command("STOP", debounce_sec=0.0)
            tx_status = "EMERGENCY STOP"

    cap.release()
    cv2.destroyAllWindows()
    serial_manager.close()
    print("[System] Perception pipeline shut down cleanly.")


if __name__ == "__main__":
    main()