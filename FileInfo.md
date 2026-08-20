### Core Pipeline Architecture

```
[Camera Stream] ──> config.py / main.py
                         │
                         ▼
               feature_extraction.py ───> 73D Invariant Vector
                         │
                         ▼
                 intent_engine.py ──────> Sliding Window (N=8) + Velocity Filter
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
   visualizer.py (Digital Twin)   serial_controller.py
                                      │ (115200 Baud)
                                      ▼
                           arduino/prosthetic_control.ino ──> 5x Servos

```

---

### File Breakdown & Technical Operations

#### 1. `config.py` (Centralized Configuration Hub)

Stores all global system parameters, directory paths, and operational thresholds in a single file to eliminate hardcoded values across modules.

- **Vision & Capture Parameters:** Defines `FRAME_WIDTH = 1280`, `FRAME_HEIGHT = 720`, `CAMERA_INDEX = 0`, and tracking confidence thresholds (`0.5`).
- **Feature & Intent Settings:** Defines `NUM_FEATURES = 73`, temporal sliding window size (`TEMPORAL_WINDOW_SIZE = 8`), intent confidence cutoff (`0.80`), and debounce cooldown (`DEBOUNCE_TIME_SEC = 0.5`).
- **Gesture Label Dictionary:** Maps integer class IDs to strings (`0: "OPEN"`, `1: "CLOSE"`, `2: "PINCH"`, `3: "POINT"`, `4: "STOP"`).
- **Hardware & Communication:** Configures `SERIAL_PORT = "COM3"`, `BAUD_RATE = 115200`, and `ENABLE_SERIAL = False/True`.
- **Path Management:** Standardizes paths for `data/gesture_data.csv`, `models/gesture_model.pkl`, `models/scaler.pkl`, and `models/hand_landmarker.task`.

---

#### 2. `feature_extraction.py` (Geometric Invariance Engine)

Transforms raw, camera-dependent 3D coordinates into a normalized, deterministic **73-dimensional feature vector**.

- **Translation Invariance:** Centers the coordinate system on the wrist ($\mathbf{P}_0$) by subtracting wrist coordinates from all 21 landmarks ($\mathbf{P}_i^{\text{trans}} = \mathbf{P}_i - \mathbf{P}_0$).
- **Scale Invariance:** Divides all translated coordinates by the Euclidean palm reference length ($S = \Vert{}\mathbf{P}_9 - \mathbf{P}_0\Vert{}_2$), normalizing for user hand size and distance from the camera. This generates the first **63 coordinate features**.
- **Euclidean Distance Embeddings:** Computes **10 explicit geometric distances** (5 fingertip-to-wrist extension distances, 4 thumb-to-fingertip grasp distances, and 1 finger-spread distance) to boost classification separation for flexion and precision pinches.

---

#### 3. `collect_data.py` (Interactive Dataset Generator)

Interactive CLI and computer vision tool for building custom labeled gesture datasets.

- **Live Data Harvesting:** Streams webcam frames, extracts the 73D invariant vector per frame, and writes timestamped, labeled numerical records directly to `data/gesture_data.csv`.
- **Controls:**
- `0` to `4`: Select target gesture class.
- `SPACE`: Start/pause recording continuous feature vectors (at ~25 samples/sec).
- `q`: Save records and exit cleanly.

---

#### 4. `train_model.py` (Machine Learning Training & Benchmarking)

Loads the dataset, trains classifiers, evaluates performance metrics, and exports deployable model artifacts.

- **Preprocessing:** Scales the 73D vectors using `StandardScaler` ($\mu = 0, \sigma = 1$).
- **Model Benchmarking:** Trains and benchmarks:

1. **K-Nearest Neighbors (KNN):** $k=5$, distance-weighted.
2. **Support Vector Machine (SVM):** RBF Kernel ($C=10.0$).

- **Validation Suite:** Runs 5-Fold Stratified Cross-Validation, prints Precision, Recall, and F1-Scores per class, and plots the confusion matrix to `models/confusion_matrix.png`.
- **Artifact Export:** Serializes the trained SVM model to `models/gesture_model.pkl` and the fitted scaler to `models/scaler.pkl`.

---

#### 5. `intent_engine.py` (Temporal Intent Predictor)

Eliminates single-frame noise, optical occlusion glitches, and transition false-positives by analyzing temporal trajectory dynamics.

- **Sliding Window Buffer ($N=8$):** Maintains a FIFO queue of the latest 8 frames' class probability distributions and calculates the rolling mean confidence score $\bar{P}(c)$.
- **Kinematic Feature Velocity ($V_t$):** Calculates the rate of spatial feature movement between consecutive frames: $V_t = \Vert{}\mathbf{X}_t - \mathbf{X}_{t-1}\Vert{}_2$.
- **Dual-Condition Trigger Rule:** Emits an actuation command only when:

$$\bar{P}(c) \ge 0.80 \quad \text{AND} \quad V_t < 2.0$$

This activates grips during the deceleration phase of hand movement rather than waiting for a completely static hand.

---

#### 6. `serial_controller.py` (Hardware Abstraction Layer)

Manages low-level bidirectional communication between the Python AI application and the physical microcontroller over USB serial.

- **Non-Blocking Serial Dispatch:** Sends newline-terminated ASCII packets (e.g., `CLOSE\n`) at 115200 baud.
- **Software Debounce Guard:** Implements a 500 ms cooldown timer that prevents re-sending duplicate commands, protecting servo motors from overheating or gear chatter.
- **Software-in-the-Loop (SIL) Emulation:** When `ENABLE_SERIAL = False`, it logs commands to the console (`[Emulated TX] CLOSE`) without crashing or raising port errors.

---

#### 7. `visualizer.py` (Kinematic Digital Twin & UI Engine)

Renders a 2D cybernetic visualizer and telemetry HUD inside the OpenCV display.

- **Forward Kinematics & Articulation:** Simulates 5 mechanical fingers with multi-phalanx curling geometry driven by interpolated servo angles ($15^\circ$ open to $165^\circ$ closed).
- **Tendon Mechanics & Chassis:** Displays fiber-optic tendon tracks connected to a central wrist hub.
- **Telemetry Panels:**
- **Servo Actuation Vectors:** 6-segment LED-style progress gauges showing real-time joint angles for Thumb, Index, Middle, Ring, and Pinky.
- **Neural Softmax Distribution:** Visualizes active synaptic weights and horizontal probability bars for all 5 gesture classes.

---

#### 8. `main.py` (Master Execution Orchestrator)

The core application runtime that synchronizes all subsystems into an asynchronous pipeline.

- **Perception Loop:** Captures camera frames, feeds RGB arrays into the MediaPipe Tasks Landmarker, and renders skeletal connections with target-lock reticles.
- **Inference Pipeline:** Coordinates `HandFeatureExtractor`, `IntentPredictor`, and `ArduinoSerialController`.
- **Cyberpunk HUD Overlay:** Renders a real-time kinematic velocity ($V_t$) oscilloscope waveform, animated holographic scanlines, an FPS meter, and pipeline latency readouts.
- **Dual Viewport:** Merges the processed camera stream ($720\times540$) and the robotic digital twin ($460\times540$) into a single window.

---

#### 9. `evaluate_system.py` (Quantitative Latency Benchmark Suite)

Performs system profiling to validate real-time cyber-physical performance for academic documentation.

- **Stage Profiling (1000 Iterations):** Measures execution time (Mean, Std, p50, p95, p99) across:

1. 73D Feature Extraction (~$0.07\text{ ms}$)
2. SVM Probability Estimation (~$0.39\text{ ms}$)
3. Intent Prediction Engine (~$0.40\text{ ms}$)
4. 2D Visualizer Render (~$1.13\text{ ms}$)

- **Total Cycle Time:** Quantifies total pipeline processing time (~$1.99\text{ ms} \to \approx 500\text{ FPS}$).
- **Figure Generation:** Exports a boxplot distribution to `models/latency_benchmark.png`.

---

#### 10. `test_servos.py` (Hardware Diagnostics CLI)

A standalone terminal tool for mechanical testing without running computer vision or ML inference.

- **COM Port Auto-Discovery:** Scans and lists all active USB serial devices.
- **Individual Gesture Sweeps:** Lets you manually send `OPEN`, `CLOSE`, `PINCH`, `POINT`, or `STOP` to verify servo horn alignment, tendon travel, and range limits.
- **Automated Stress Cycle:** Automatically runs through all gestures with a 2-second delay to check for mechanical binding or power supply brownouts.

---

#### 11. `arduino/prosthetic_control.ino` (Microcontroller Firmware)

Embedded C++ firmware running on the Arduino UNO R4 WiFi.

- **Non-Blocking Serial Parser:** Buffers incoming characters until a newline (`\n`) is encountered, preventing CPU lockup.
- **Kinematic Bounds Mapping:** Maps high-level intent labels (`OPEN`, `CLOSE`, `PINCH`, `POINT`, `STOP`) to target joint angles ($15^\circ - 165^\circ$).
- **Slew-Rate Motion Interpolator (`interpolateMotion`):** Increments or decrements each servo by $1^\circ$ every $10\text{ ms}$ toward its target angle. This avoids sudden current draw spikes and protects mechanical finger linkages.

---

### Supporting Artifacts & Data Files

- **`data/gesture_data.csv`:** Stores tabular training data (73 feature columns + 1 integer label column).
- **`models/hand_landmarker.task`:** Google's quantized float16 hand landmark detection model asset.
- **`models/gesture_model.pkl`:** Serialized RBF-kernel SVM classifier.
- **`models/scaler.pkl`:** Serialized `StandardScaler` mean and variance vectors.
- **`models/confusion_matrix.png`:** Visual classification matrix showing 100% test accuracy across all 5 classes.
- **`models/latency_benchmark.png`:** Statistical boxplot visualizing sub-$2\text{ ms}$ execution latencies.
- **`requirements.txt`:** Python package dependencies (`opencv-python`, `mediapipe`, `scikit-learn`, `pyserial`, `joblib`, `matplotlib`, `pandas`, `numpy`).
- **`README.md`:** Comprehensive engineering documentation, mathematical derivations, wiring diagrams, and setup instructions.
