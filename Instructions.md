# Intelligent Prosthetic Hand Control System with Intent Prediction

An end-to-end AI and robotics system that recognizes hand gestures and predicts user intent from evolving hand trajectories in real time using a standard webcam, dispatching non-blocking kinematic commands to a 5-degree-of-freedom (5-DOF) robotic prosthetic hand via an Arduino UNO R4.

---

## System Architecture

```

Webcam Feed (30 FPS)
│
▼
[ MediaPipe Tasks ] ─────────> 21 3D Hand Landmarks (x, y, z)
│
▼
[ Feature Extraction ] ──────> Translation & Scale Normalization + 10 Euclidean Embeddings (73D Vector)
│
▼
[ Intent Prediction Engine ] ─> Temporal Sliding Window (N=8) + Kinematic Velocity Filter
│
▼
[ Serial Controller ] ───────> Debounced Command Dispatch (115200 Baud)
│ (USB-C)
▼
[ Arduino UNO R4 WiFi ] ─────> Non-blocking Parser -> Linear Smooth Interpolation -> 5x Servos

```

---

## Key Features

- **Invariant Feature Space:** Coordinate normalization relative to the wrist origin and middle metacarpophalangeal (MCP) joint eliminates hand position and camera-distance bias.
- **Early Intent Triggering:** Temporal probability averaging across a rolling sliding window detects and executes intended grips before the physical gesture is statically completed.
- **Actuator Protection:** Kinematic velocity checks and software debouncing prevent rapid servo twitching and mechanical binding.
- **Software-in-the-Loop (SIL) Emulation:** Operates seamlessly with or without physical microcontroller hardware attached.

---

## Machine Learning Benchmark

- **Extracted Features:** 73 Dimensions ($21 \times 3$ normalized coordinates $+ 10$ custom inter-joint distances).
- **Evaluated Classifiers:** K-Nearest Neighbors (KNN, $k=5$) vs. Support Vector Machine (SVM, RBF Kernel).
- **Cross-Validation:** 5-Fold Stratified Cross-Validation ($99.55\%$ mean accuracy on custom dataset).
- **Selected Optimal Model:** SVM with RBF Kernel ($100\%$ test set classification accuracy).

---

## Hardware Pinout (Arduino UNO R4 WiFi)

| Finger Actuator | Arduino Digital Pin (PWM) | External Power Supply |
| :-------------- | :------------------------ | :-------------------- |
| **Thumb**       | `D9`                      | +5V DC (Shared GND)   |
| **Index**       | `D10`                     | +5V DC (Shared GND)   |
| **Middle**      | `D11`                     | +5V DC (Shared GND)   |
| **Ring**        | `D5`                      | +5V DC (Shared GND)   |
| **Pinky**       | `D6`                      | +5V DC (Shared GND)   |

---

## Quickstart Guide

### 1. Environment Setup

```bash
python -m venv venv
venv\Scripts\activate       # On Windows
pip install -r requirements.txt

```

### 2. Dataset Collection & Model Training

```bash
python collect_data.py      # Collect custom gestures (Open, Close, Pinch, Point, Stop)
python train_model.py       # Train and benchmark KNN & SVM models

```

### 3. Run Real-Time Control

```bash
python main.py              # Launch live computer vision & intent decoding pipeline

```

### 4. Firmware Deployment

Open `arduino/prosthetic_control.ino` in Arduino IDE, select **Arduino UNO R4 WiFi**, and upload.

````

Commit and push the README to GitHub:

```powershell
git add README.md
git commit -m "Add comprehensive project documentation and architecture overview"
git push origin main

````

---

**Phase 2: Next Logical Enhancements**

Choose which area you want to focus on next:

1. **Virtual 2D/3D Robotic Hand Visualizer:** Add an animated robotic hand widget directly into the OpenCV video window to see the 5 virtual fingers flex and grip dynamically as you gesture.
2. **Intent Latency Evaluation Script:** Build a benchmarking script to quantitatively measure the response time (in milliseconds) of intent prediction vs. full gesture completion for your dissertation data section.
3. **Dissertation Chapter Outline:** Structure the Methodology and Results chapters detailing your equations, feature extraction pipeline, and confusion matrix.
