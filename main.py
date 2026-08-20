"""
Main Execution Script for Intelligent Prosthetic Hand Control System.
Cybernetic AI HUD Interface with Real-Time Oscilloscope, Holographic Scanlines, and Dynamic Reticles.
"""
import cv2
import time
import os
import urllib.request
import joblib
import numpy as np
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import config
from feature_extraction import HandFeatureExtractor
from intent_engine import IntentPredictor
from serial_controller import ArduinoSerialController
from visualizer import ProstheticVisualizer

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Waveform history buffer for real-time velocity oscilloscope
velocity_history = deque([0.0] * 70, maxlen=70)
scanline_y = 0


def ensure_model_asset():
    model_path = os.path.join(config.MODEL_DIR, "hand_landmarker.task")
    if not os.path.exists(model_path):
        print("[MediaPipe] Downloading hand_landmarker.task asset...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print("[MediaPipe] Download complete.")
    return model_path


def apply_holographic_scanlines(frame):
    """Draws a subtle animated radar scanline sweep across the viewport."""
    global scanline_y
    h, w, _ = frame.shape
    scanline_y = (scanline_y + 4) % h
    
    # Faint scanline overlay
    overlay = frame.copy()
    cv2.line(overlay, (0, scanline_y), (w, scanline_y), (0, 240, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)


def draw_ai_hud(frame, current_gesture, confidence, velocity, tx_status, fps, latency_ms):
    """Renders cybernetic tactical HUD with real-time waveform oscilloscope."""
    h, w, _ = frame.shape
    
    # 1. Top Glassmorphic Banner
    header_h = 78
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 10), (w - 12, header_h), (10, 14, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (12, 10), (w - 12, header_h), (35, 48, 68), 1, cv2.LINE_AA)

    # Corner cyber accents
    cv2.line(frame, (12, 10), (32, 10), (0, 240, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (12, 10), (12, 30), (0, 240, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (w - 32, 10), (w - 12, 10), (0, 240, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (w - 12, 10), (w - 12, 30), (0, 240, 255), 2, cv2.LINE_AA)

    # Core Telemetry Readouts
    cv2.putText(frame, "AI NEURAL CORE // RBF-SVM [73-D EMBEDDING]", (24, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.36, (0, 240, 255), 1, cv2.LINE_AA)
    
    intent_color = (0, 255, 136) if confidence >= config.CONFIDENCE_THRESHOLD else (0, 180, 255)
    cv2.putText(frame, current_gesture, (24, 56),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, intent_color, 2, cv2.LINE_AA)

    # Confidence Segmented Gauge
    bar_x, bar_y = 195, 40
    cv2.putText(frame, f"CONF: {confidence * 100:.1f}%", (bar_x, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 200, 220), 1, cv2.LINE_AA)
    for b in range(10):
        bx = bar_x + b * 11
        filled = (b / 10.0) <= confidence
        b_col = intent_color if filled else (25, 35, 48)
        cv2.rectangle(frame, (bx, bar_y), (bx + 8, bar_y + 12), b_col, -1)

    # Execution Latency & FPS Matrix
    tx_col = (0, 255, 136) if "SENT" in tx_status or "ONLINE" in tx_status else (160, 180, 200)
    cv2.putText(frame, f"SERIAL: {tx_status}", (w - 250, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, tx_col, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.0f} | LATENCY: {latency_ms:.2f}ms", (w - 250, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 185, 210), 1, cv2.LINE_AA)
    cv2.putText(frame, f"TENSOR: [1, 73] | WIN: N={config.TEMPORAL_WINDOW_SIZE}", (w - 250, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 140, 165), 1, cv2.LINE_AA)

    # 2. Bottom Waveform Oscilloscope (Kinematic Velocity Vt)
    velocity_history.append(velocity)
    osc_x, osc_y, osc_w, osc_h = 16, h - 65, 180, 45
    
    cv2.rectangle(frame, (osc_x, osc_y), (osc_x + osc_w, osc_y + osc_h), (12, 16, 22), -1)
    cv2.rectangle(frame, (osc_x, osc_y), (osc_x + osc_w, osc_y + osc_h), (35, 48, 68), 1, cv2.LINE_AA)
    cv2.putText(frame, f"KINEMATIC VELOCITY: {velocity:.2f}", (osc_x + 8, osc_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 240, 255), 1, cv2.LINE_AA)

    # Draw Oscilloscope Wave
    pts = []
    for i, v in enumerate(velocity_history):
        px = int(osc_x + (i / len(velocity_history)) * osc_w)
        norm_v = min(max(v / 4.0, 0.0), 1.0)
        py = int((osc_y + osc_h - 4) - norm_v * (osc_h - 18))
        pts.append((px, py))
    
    for i in range(len(pts) - 1):
        cv2.line(frame, pts[i], pts[i+1], (0, 255, 136), 1, cv2.LINE_AA)

    # Bottom Right Interaction Hint
    cv2.putText(frame, "[Q] ABORT CORE  |  [E] EMERGENCY SERVO KILL", (w - 290, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 140, 165), 1, cv2.LINE_AA)


def draw_ai_cyber_mesh(frame, landmarks):
    """Draws glowing neural synapses and an animated target reticle."""
    h, w, _ = frame.shape
    pixel_pts = []
    xs, ys = [], []

    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        pixel_pts.append((cx, cy))
        xs.append(cx)
        ys.append(cy)

    # Draw Synaptic Skeletal Connections
    for p1, p2 in HAND_CONNECTIONS:
        cv2.line(frame, pixel_pts[p1], pixel_pts[p2], (0, 240, 255), 2, cv2.LINE_AA)

    # Draw Landmark Glowing Nodes
    for i, (cx, cy) in enumerate(pixel_pts):
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 6, (0, 240, 255), 1, cv2.LINE_AA)
        if i in [4, 8, 12, 16, 20]:  # Fingertip glowing halos
            cv2.circle(frame, (cx, cy), 9, (0, 255, 136), 1, cv2.LINE_AA)

    # Tactical Target Reticle
    pad = 24
    min_x, max_x = max(0, min(xs) - pad), min(w, max(xs) + pad)
    min_y, max_y = max(0, min(ys) - pad), min(h, max(ys) + pad)
    c_len = 18
    c_col = (0, 240, 255)

    # Brackets
    cv2.line(frame, (min_x, min_y), (min_x + c_len, min_y), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (min_x, min_y), (min_x, min_y + c_len), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (max_x, min_y), (max_x - c_len, min_y), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (max_x, min_y), (max_x, min_y + c_len), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (min_x, max_y), (min_x + c_len, max_y), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (min_x, max_y), (min_x, max_y - c_len), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (max_x, max_y), (max_x - c_len, max_y), c_col, 2, cv2.LINE_AA)
    cv2.line(frame, (max_x, max_y), (max_x, max_y - c_len), c_col, 2, cv2.LINE_AA)

    # Tactical metadata tags
    cv2.putText(frame, "TARGET LOCK // TRACKING ACTIVE", (min_x, min_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, c_col, 1, cv2.LINE_AA)
    cv2.putText(frame, f"BBOX: [{min_x}, {min_y}, {max_x}, {max_y}]", (min_x, max_y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (140, 165, 190), 1, cv2.LINE_AA)


def main():
    if not os.path.exists(config.MODEL_PATH) or not os.path.exists(config.SCALER_PATH):
        print("[Error] Model or Scaler missing. Run train_model.py first.")
        return

    print("[System] Initializing AI perception artifacts...")
    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)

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
    
    frame_h, frame_w = 540, 720
    hand_visualizer = ProstheticVisualizer(width=460, height=frame_h)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()
    tx_status = "STANDBY"

    print("[System] Cybernetic AI Perception Interface active. Press 'q' to quit.")

    while cap.isOpened():
        t_start = time.perf_counter()
        success, frame = cap.read()
        if not success:
            break

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (frame_w, frame_h))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        gesture_name = "NO HAND"
        confidence = 0.0
        velocity = 0.0

        if detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            hand_lms = detection_result.hand_landmarks[0]
            draw_ai_cyber_mesh(frame, hand_lms)

            # Feature extraction & Intent prediction
            features = extractor.extract_features(hand_lms)
            decision = intent_engine.process_frame(features)
            class_id = decision["class_id"]
            confidence = decision["confidence"]
            velocity = decision["feature_velocity"]
            gesture_name = config.GESTURE_LABELS.get(class_id, "UNKNOWN")

            scaled_feat = scaler.transform(features.reshape(1, -1))
            probs = model.predict_proba(scaled_feat)[0]
            hand_visualizer.set_probabilities(probs)

            if decision["intent_triggered"]:
                hand_visualizer.set_target_gesture(gesture_name)
                dispatched = serial_manager.send_command(
                    gesture_name, 
                    debounce_sec=config.DEBOUNCE_TIME_SEC
                )
                tx_status = f"SENT: {gesture_name}" if dispatched else "HOLD (DEBOUNCE)"
            else:
                tx_status = "ANALYZING"
        else:
            intent_engine.reset()
            hand_visualizer.set_probabilities([0.0] * 5)
            tx_status = "STANDBY"

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        # Draw Animated Scanlines & AI HUD
        apply_holographic_scanlines(frame)
        draw_ai_hud(frame, gesture_name, confidence, velocity, tx_status, fps, latency_ms)
        
        # Merge Viewports
        sim_canvas = hand_visualizer.render(active_gesture=gesture_name, tx_status=tx_status)
        combined_view = np.hstack((frame, sim_canvas))

        cv2.imshow("CYBERNETIC PROSTHETIC AI // COGNITIVE CONTROL MATRIX", combined_view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('e'):
            serial_manager.send_command("STOP", debounce_sec=0.0)
            hand_visualizer.set_target_gesture("STOP")
            tx_status = "EMERGENCY STOP"

    cap.release()
    cv2.destroyAllWindows()
    serial_manager.close()
    print("[System] Perception engine terminated.")


if __name__ == "__main__":
    main()