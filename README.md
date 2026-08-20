# Design and Implementation of an Intelligent Prosthetic Hand Control System with Intent Prediction

An end-to-end cyber-physical system that captures user hand kinematics via monocular computer vision, extracts translation- and scale-invariant geometric feature vectors, predicts user grasp intent using machine learning and temporal trajectory filtering, and actuates a 5-degree-of-freedom (5-DOF) robotic prosthetic hand through an Arduino UNO R4 microcontroller.

---

## 1. System Architecture

```
                       PERCEPTION LAYER (Python / OpenCV / MediaPipe)
                     ┌────────────────────────────────────────────────┐
                     │          Monocular Webcam Video Stream         │
                     │                 (30 FPS / 720p)                │
                     └───────────────────────┬────────────────────────┘
                                             │
                                             ▼
                     ┌────────────────────────────────────────────────┐
                     │         MediaPipe Hand Landmarker Task         │
                     │          (21 3D Skeletal Joints: x,y,z)        │
                     └───────────────────────┬────────────────────────┘
                                             │
                                             ▼
                     ┌────────────────────────────────────────────────┐
                     │     Invariant Feature Extraction Pipeline      │
                     │  - Wrist Origin Translation Invariance         │
                     │  - MCP-Scale Normalization                     │
                     │  - 10x Euclidean Distance Embeddings           │
                     │          => 73-Dimensional Feature Vector      │
                     └───────────────────────┬────────────────────────┘
                                             │
                                             ▼
                     ┌────────────────────────────────────────────────┐
                     │            Intent Prediction Engine            │
                     │  - Standardized Feature Scaling (Z-score)      │
                     │  - RBF-Kernel SVM Probability Estimation       │
                     │  - Temporal Sliding Window Filtering (N = 8)   │
                     │  - Kinematic Feature Velocity Check (V < 2.0)  │
                     └───────────────────────┬────────────────────────┘
                                             │ Confirmed Intent Trigger
                                             ▼
                     ┌────────────────────────────────────────────────┐
                     │           Serial Controller Module             │
                     │  - Software Debounce Filter (500 ms Cooldown)  │
                     │  - ASCII Packet Serialization (115200 Baud)    │
                     └───────────────────────┬────────────────────────┘
                                             │ USB-C / CDC Serial
                                             ▼
                      ACTUATION LAYER (Arduino UNO R4 WiFi / C++)
                     ┌────────────────────────────────────────────────┐
                     │          Hardware Serial Ring Buffer           │
                     │           (Non-blocking ASCII Parser)          │
                     └───────────────────────┬────────────────────────┘
                                             │
                                             ▼
                     ┌────────────────────────────────────────────────┐
                     │     Motion Profiling & Joint Interpolator      │
                     │  - Independent Target Angle Mapping (0 - 180°) │
                     │  - Multi-rate Non-blocking Slew Profiler       │
                     └───────────────────────┬────────────────────────┘
                                             │ PWM Outputs (D5, D6, D9, D10, D11)
                                             ▼
                     ┌────────────────────────────────────────────────┐
                     │            5x Servomotor Actuators             │
                     │   [Thumb]   [Index]   [Middle]   [Ring]   [Pinky]  │
                     └────────────────────────────────────────────────┘

```

---

## 2. Repository Structure & File Breakdown

```
PROSTHETIC_HAND_CONTROL/
├── config.py
├── feature_extraction.py
├── collect_data.py
├── train_model.py
├── intent_engine.py
├── serial_controller.py
├── main.py
├── requirements.txt
├── README.md
├── data/
│   └── gesture_data.csv
├── models/
│   ├── gesture_model.pkl
│   ├── scaler.pkl
│   ├── confusion_matrix.png
│   └── hand_landmarker.task
└── arduino/
    └── prosthetic_control.ino

```

### File-by-File Technical Operation

- **`config.py`**
  Centralized system configuration module. Defines video capture resolution, camera index, tracking confidence thresholds, gesture label dictionaries, temporal sliding window hyperparameters, serial communication ports, and baud rates.
- **`feature_extraction.py`**
  Implements the `HandFeatureExtractor` class. Accepts raw 21-landmark 3D coordinate arrays from MediaPipe, applies rigid coordinate frame transformations (translation invariance relative to the wrist, scale normalization relative to palm length), and concatenates 10 Euclidean inter-landmark distance metrics to output a deterministic **73-dimensional feature vector**.
- **`collect_data.py`**
  Interactive data collection application. Streams webcam frames, extracts 73D vectors, and appends timestamped, labeled numerical records directly into `data/gesture_data.csv` at 25 Hz. Supports live keyboard class switching and recording toggles.
- **`train_model.py`**
  Model training and validation pipeline. Ingests `gesture_data.csv`, stratifies the dataset into 80/20 train/test splits, computes zero-mean unit-variance scaling parameters (`StandardScaler`), trains and benchmarks K-Nearest Neighbors (KNN) versus Support Vector Machines (SVM with Radial Basis Function kernel), performs 5-fold cross-validation, generates high-resolution confusion matrix plots, and exports serialized pipeline artifacts (`models/gesture_model.pkl`, `models/scaler.pkl`).
- **`intent_engine.py`**
  Implements the `IntentPredictor` class for temporal smoothing and early intent detection. Maintains ring buffers of scaled feature vectors and class probabilities, calculates rolling soft confidence scores, computes spatial-feature velocity to detect trajectory stabilization, and issues trigger pulses to prevent actuator jitter.
- **`serial_controller.py`**
  Hardware abstraction layer for microcontroller interfacing. Manages serial port auto-discovery, connects at 115200 baud, enforces temporal command debouncing to protect servo gears from rapid reversal stresses, and seamlessly switches to an internal software emulation mode when running without physical hardware.
- **`main.py`**
  Primary execution orchestrator. Integrates the camera stream, MediaPipe Tasks vision inference, feature extraction, intent decoding, telemetry HUD rendering, and serial transmission into an asynchronous real-time execution loop.
- **`arduino/prosthetic_control.ino`**
  Microcontroller firmware targeting the Arduino UNO R4 WiFi. Features an asynchronous non-blocking serial character parser, maps high-level intent labels to 5-DOF joint target angles, and implements a time-sliced linear interpolation engine (`interpolateMotion`) for smooth, natural finger flexion without blocking the microcontroller clock.

---

## 3. Mathematical Formulation & Feature Extraction

Raw pixel coordinates $(u, v)$ fluctuate based on user distance from the lens, user hand size, and hand location in the camera frame. To achieve robust classification, we engineer a **73-dimensional invariant feature vector** from the 21 MediaPipe hand landmarks.

```
       [8] Tip      [12] Tip      [16] Tip      [20] Tip
        │             │             │             │
       [7] DIP      [11] DIP      [15] DIP      [19] DIP
        │             │             │             │
       [6] PIP      [10] PIP      [14] PIP      [18] PIP
        │             │             │             │
 [4]   [5] MCP ──── [9] MCP ───── [13] MCP ──── [17] MCP
  │     │             │             │             │
 [3]    └─────────────┼─────────────┴─────────────┘
  │                   │
 [2]                  │ Palm Base
  │                   │
 [1] ─────────────────┘
  │
 [0] Wrist (Coordinate Origin)

```

### Step 1: Translation Invariance (Wrist Origin Alignment)

Let $\mathbf{P}_i = (x_i, y_i, z_i)$ represent the raw 3D coordinate of landmark $i \in \{0, 1, \dots, 20\}$, where $\mathbf{P}_0$ is the wrist joint. The translation-invariant coordinate $\mathbf{P}_i^{\text{trans}}$ is defined as:

$$\mathbf{P}_i^{\text{trans}} = \mathbf{P}_i - \mathbf{P}_0$$

This shifts the origin $(0, 0, 0)$ directly to the wrist joint.

### Step 2: Scale Invariance (Palm Metric Normalization)

To normalize for hand size and camera distance, we compute the Euclidean scale factor $S$ defined by the distance between the wrist joint ($\mathbf{P}_0$) and the middle finger metacarpophalangeal joint ($\mathbf{P}_9$):

$$S = \Vert{}\mathbf{P}_9 - \mathbf{P}_0\Vert{}_2 = \sqrt{(x_9 - x_0)^2 + (y_9 - y_0)^2 + (z_9 - z_0)^2}$$

Every translated landmark is scaled:

$$\mathbf{P}_i^{\text{norm}} = \frac{\mathbf{P}_i^{\text{trans}}}{S} = \left( \frac{x_i^{\text{trans}}}{S}, \frac{y_i^{\text{trans}}}{S}, \frac{z_i^{\text{trans}}}{S} \right)$$

Flattening $\mathbf{P}_0^{\text{norm}}$ through $\mathbf{P}_{20}^{\text{norm}}$ yields the first **63 features** of the representation:

$$\mathbf{f}_{\text{coords}} = \left[ x_0^{\text{norm}}, y_0^{\text{norm}}, z_0^{\text{norm}}, \dots, x_{20}^{\text{norm}}, y_{20}^{\text{norm}}, z_{20}^{\text{norm}} \right] \in \mathbb{R}^{63}$$

### Step 3: Explicit Euclidean Distance Embeddings

To assist the classifier in capturing finger flexion and precision grasps, we calculate **10 explicit Euclidean distances** from the normalized coordinates:

1. **Fingertip Extension / Flexion Metrics (Distances to Wrist Origin):**

$$d_1 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Thumb Tip})$$

$$d_2 = \Vert{}\mathbf{P}_8^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Index Tip})$$

$$d_3 = \Vert{}\mathbf{P}_{12}^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Middle Tip})$$

$$d_4 = \Vert{}\mathbf{P}_{16}^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Ring Tip})$$

$$d_5 = \Vert{}\mathbf{P}_{20}^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Pinky Tip})$$

2. **Grasp & Pinch Embeddings (Distances from Thumb Tip to Remaining Tips):**

$$d_6 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_8^{\text{norm}}\Vert{}_2 \quad (\text{Thumb to Index Pinch})$$

$$d_7 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_{12}^{\text{norm}}\Vert{}_2 \quad (\text{Thumb to Middle})$$

$$d_8 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_{16}^{\text{norm}}\Vert{}_2 \quad (\text{Thumb to Ring})$$

$$d_9 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_{20}^{\text{norm}}\Vert{}_2 \quad (\text{Thumb to Pinky})$$

3. **Finger Abduction / Adduction Metric:**

$$d_{10} = \Vert{}\mathbf{P}_8^{\text{norm}} - \mathbf{P}_{12}^{\text{norm}}\Vert{}_2 \quad (\text{Index to Middle Spread})$$

The complete feature vector is the concatenation of coordinate and distance representations:

$$\mathbf{X} = \left[ \mathbf{f}_{\text{coords}} \;\Vert\; d_1, d_2, \dots, d_{10} \right] \in \mathbb{R}^{73}$$

---

## 4. Machine Learning Models & Intent Prediction

```
Raw Frame -> Extract 73D Vector -> StandardScaler -> SVM (RBF) -> Probabilities P(c)
                                                                        │
┌──────────────────────── Temporal Sliding Window (N = 8) ──────────────┘
│
├── Mean Probability Calculation: P_bar(c) = (1 / N) * sum( P_t(c) )
│
├── Kinematic Feature Velocity:   V_t = || x_t - x_{t-1} ||_2
│
└── Trigger Rule: IF (P_bar(c) >= 0.80) AND (V_t < 2.0) => EMIT COMMAND

```

### Evaluated Model Architectures

Two supervised classification algorithms were trained and benchmarked:

1. **K-Nearest Neighbors (KNN, $k=5$, Distance-Weighted):**

- _Mechanism:_ Measures inverse Euclidean distance in 73D space to the 5 nearest training points.
- _Performance:_ **99.10% Test Accuracy**, **99.55% ($\pm 0.55\%$) 5-Fold Cross-Validation Accuracy**.
- _Limitation:_ High inference latency scaling with dataset size; sensitive to local feature density variations.

2. **Support Vector Classifier (SVC with Radial Basis Function Kernel):**

- _Mechanism:_ Projects the 73D feature space into an infinite-dimensional Hilbert space using the RBF kernel function:

$$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \Vert{}\mathbf{x} - \mathbf{x}'\Vert{}^2\right)$$

- _Hyperparameters:_ Regularization parameter $C = 10.0$, kernel scale $\gamma = \frac{1}{73 \cdot \sigma^2(\mathbf{X})}$.
- _Performance:_ **100.00% Test Accuracy**, **99.55% ($\pm 0.66\%$) 5-Fold Cross-Validation Accuracy**.
- _Selection Rationale:_ Creates smooth, globally optimized maximum-margin decision boundaries with constant-time $\mathcal{O}(N_{\text{support\_vectors}})$ inference latency.

### Temporal Intent Prediction Engine Mechanics

Single-frame classification on video streams suffers from false triggers caused by optical occlusions and intermediate transition hand postures. The `IntentPredictor` engine implements two dynamic filters:

1. **Temporal Probability Averaging:** Maintains a rolling window buffer $W = [f_{t-7}, \dots, f_t]$ of size $N=8$. The smoothed class confidence $\bar{P}(c)$ is calculated as:

$$\bar{P}(c) = \frac{1}{\vert{}W\vert{}}\sum_{\tau \in W} P_\tau(c)$$

2. **Kinematic Feature Velocity ($V_t$):** Measures the rate of structural pose variation across adjacent frames:

$$V_t = \Vert{}\mathbf{x}_t - \mathbf{x}_{t-1}\Vert{}_2$$

A command intent is emitted only when:

$$\bar{P}(c) \ge 0.80 \quad \text{AND} \quad V_t < 2.0$$

This ensures the system triggers early during deliberate grasp deceleration while ignoring transient poses during rapid movement.

---

## 5. Experimental Results & Confusion Matrix Analysis

### Performance Metrics on Held-Out Test Set ($N = 222$)

| Functional Class     | Precision | Recall | F1-Score        | Support |
| -------------------- | --------- | ------ | --------------- | ------- |
| **Class 0: OPEN**    | 1.00      | 1.00   | 1.00            | 42      |
| **Class 1: CLOSE**   | 1.00      | 1.00   | 1.00            | 44      |
| **Class 2: PINCH**   | 1.00      | 1.00   | 1.00            | 42      |
| **Class 3: POINT**   | 1.00      | 1.00   | 1.00            | 44      |
| **Class 4: STOP**    | 1.00      | 1.00   | 1.00            | 50      |
| **Overall Accuracy** | —         | —      | **1.00 (100%)** | **222** |
| **Macro Average**    | 1.00      | 1.00   | 1.00            | 222     |
| **Weighted Average** | 1.00      | 1.00   | 1.00            | 222     |

### Confusion Matrix

```
                      PREDICTED CLASS
                OPEN   CLOSE   PINCH   POINT   STOP
         OPEN  [ 42      0       0       0       0  ]
ACTUAL  CLOSE  [  0     44       0       0       0  ]
CLASS   PINCH  [  0      0      42       0       0  ]
        POINT  [  0      0       0      44       0  ]
         STOP  [  0      0       0       0      50  ]

```

### Why the Classifier Achieves Zero Class Confusion

- **Distinct Geometric Separability:** The engineered distance embeddings provide clear spatial separation across classes:
- `CLOSE` brings all five fingertip-to-wrist metrics ($d_1 - d_5$) to minimum values.
- `PINCH` uniquely isolates the thumb-to-index distance ($d_6 \to 0$) while middle, ring, and pinky metrics ($d_3, d_4, d_5$) remain high.
- `POINT` drives index distance ($d_2$) to a maximum while curling all adjacent digits.
- `OPEN` maximizes all extension metrics concurrently ($d_1 - d_5$).
- `STOP` occupies an intermediate cluster representing a relaxed neutral state.

- **Translation & Scale Invariance:** Standardizing coordinates by the wrist origin and palm scale factor eliminates variance caused by camera distance and hand shifts across the field of view.

---

## 6. Hardware Actuation & Electrical Wiring

```
   ┌────────────────────────────────────────────────────────┐
   │                  Arduino UNO R4 WiFi                   │
   │                                                        │
   │      [D9]       [D10]      [D11]       [D5]      [D6]  │
   │       │           │          │          │         │    │
   │       │ (PWM)     │ (PWM)    │ (PWM)    │ (PWM)   │ (PWM)
   │       │           │          │          │         │    │
   │       │   [GND]   │          │          │         │    │
   └───────┼─────┼─────┼──────────┼──────────┼─────────┼────┘
           │     │     │          │          │         │
   Signal  │     │     │          │          │         │
   Wires   │     │     │          │          │         │
           ▼     │     ▼          ▼          ▼         ▼
        ┌─────┐  │  ┌─────┐    ┌─────┐    ┌─────┐   ┌─────┐
        │Servo│  │  │Servo│    │Servo│    │Servo│   │Servo│
        │Thumb│  │  │Index│    │Middl│    │Ring │   │Pinky│
        └──┬──┘  │  └──┬──┘    └──┬──┘    └──┬──┘   └──┬──┘
      V+ │ │ GND │V+ │ │ GND V+ │ │ GND V+ │ │ GNDV+│  │ GND
         │ └─────┼───┼─┴──────┼───┼─┴──────┼───┼──┴─┼──┘
         │       │   │        │   │        │   │    │
         ▼       ▼   ▼        ▼   ▼        ▼   ▼    ▼
     ┌──────────────────────────────────────────────────┐
     │         External 5V / 3A DC Power Supply         │
     │      (+) Positive (5V)       (-) Ground (GND)    │
     └──────────────────────────────────────────────────┘

```

### Pin Allocation Map

| Prosthetic Finger | Arduino Digital Pin | PWM Support | External Power | Ground Configuration       |
| ----------------- | ------------------- | ----------- | -------------- | -------------------------- |
| **Thumb**         | `D9`                | Yes (`~`)   | +5V DC Rail    | Common GND (PSU + Arduino) |
| **Index**         | `D10`               | Yes (`~`)   | +5V DC Rail    | Common GND (PSU + Arduino) |
| **Middle**        | `D11`               | Yes (`~`)   | +5V DC Rail    | Common GND (PSU + Arduino) |
| **Ring**          | `D5`                | Yes (`~`)   | +5V DC Rail    | Common GND (PSU + Arduino) |
| **Pinky**         | `D6`                | Yes (`~`)   | +5V DC Rail    | Common GND (PSU + Arduino) |

### Electrical Design Rules

- **Power Isolation:** Never drive 5 servomotors directly from the Arduino 5V pin. The stall current of five micro-servos can exceed 3.5 Amps, which will cause voltage dropouts, brownout resets, or permanent damage to the microcontroller's onboard regulator.
- **Common Ground Principle:** The negative terminal of the external power supply must share a solid common connection with an Arduino `GND` pin to maintain a shared voltage reference for the PWM control signals.

### Firmware Motion Interpolator

Instead of driving servos with blocking `delay()` calls, `prosthetic_control.ino` runs a non-blocking linear interpolation loop. At each time interval (`STEP_DELAY_MS = 10`), each servo angle increments or decrements by $1^\circ$ toward its target:

$$\theta_t = \theta_{t-1} + \operatorname{sgn}(\theta_{\text{target}} - \theta_{t-1}) \cdot \Delta\theta$$

This eliminates mechanical jerking and reduces current spikes during rapid transitions.

---

## 7. Setup & Execution Guide

### Prerequisites

- Windows 10/11, macOS, or Linux
- Python 3.10+ (compatible through Python 3.14)
- Arduino IDE (for hardware upload) or a web browser for Wokwi simulation
- Built-in or external USB webcam

### Step 1: Environment Installation

Clone the repository and install required dependencies:

```bash
git clone https://github.com/SubodhMuneshwar/Prosthetic_hand_control_ai.git
cd Prosthetic_hand_control_ai

# Create and activate Python virtual environment
python -m venv venv
venv\Scripts\activate          # On Windows
# source venv/bin/activate     # On Linux / macOS

# Install dependencies
pip install -r requirements.txt

```

### Step 2: Dataset Collection (Optional if CSV Exists)

To record a custom dataset:

```bash
python collect_data.py

```

- Press keys `0`, `1`, `2`, `3`, or `4` to select the target gesture.
- Press `SPACE` to start/pause recording continuous feature vectors (aim for ~200 samples per class).
- Press `q` to save and exit.

### Step 3: Model Training & Benchmarking

Train and evaluate the machine learning models:

```bash
python train_model.py

```

Outputs performance metrics for KNN and SVM, exports `models/gesture_model.pkl` and `models/scaler.pkl`, and writes `models/confusion_matrix.png`.

### Step 4: Run Real-Time Perception Pipeline

Launch the real-time computer vision and intent detection pipeline:

```bash
python main.py

```

- **Controls:** Press `q` to exit; press `e` to trigger an Emergency Stop.
- **Telemetry Overlay:** Displays the recognized gesture intent, real-time probability confidence bar, kinematic velocity, transmission state, and frame rate.

### Step 5: Hardware Deployment

1. Connect the **Arduino UNO R4 WiFi** via USB-C.
2. Open `arduino/prosthetic_control.ino` in the Arduino IDE.
3. Select **Tools > Board > Arduino UNO R4 WiFi** and select the active COM Port.
4. Click **Upload**.
5. Set `ENABLE_SERIAL = True` and set `SERIAL_PORT` to your port (e.g., `"COM3"`) in `config.py`.

---

## 8. Hardware-in-the-Loop Simulation (Wokwi)

To test the complete system without physical hardware:

1. Open the [Wokwi Arduino Uno Simulator](https://wokwi.com/projects/new/arduino-uno).
2. Click the `+` button and add **5 Servos**.
3. Wire the servo PWM pins to Arduino pins `9`, `10`, `11`, `5`, and `6`.
4. Connect all servo `V+` pins to `5V` and all `GND` pins to `GND`.
5. Paste `arduino/prosthetic_control.ino` into `sketch.ino`.
6. Click **Start Simulation**.
7. In the Serial Monitor input at the bottom (115200 baud), type `OPEN`, `CLOSE`, `PINCH`, `POINT`, or `STOP` to inspect the servo motion profiles in real time.
