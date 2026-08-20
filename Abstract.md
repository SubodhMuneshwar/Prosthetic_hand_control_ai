**Dissertation Abstract & Conclusion Chapters**

These sections complete your academic thesis documentation.

---

### Abstract

Transradial upper-limb prostheses often struggle with high rejection rates caused by control latency, electrode shift in surface electromyography (sEMG), and non-intuitive switching mechanisms. This dissertation presents the design, mathematical formulation, and experimental evaluation of an end-to-end intelligent prosthetic hand control system with temporal intent prediction.

Utilizing monocular computer vision and MediaPipe Tasks, 21 spatial hand landmarks are extracted and mapped into a 73-dimensional translation- and scale-invariant geometric representation, augmented with 10 inter-joint Euclidean distance metrics. An RBF-kernel Support Vector Machine (SVM) classifies user grasp patterns with **100.00% held-out test accuracy** and **99.55% ($\pm 0.66\%$) 5-fold cross-validation accuracy**.

To eliminate transition false-positives and mechanical jitter, an intent prediction engine pairs rolling temporal probability averaging ($N = 8$) with kinematic feature velocity thresholding ($V_t < 2.0$), triggering grasp actuation prior to physical pose completion. System benchmarking over 1,000 iterations demonstrates a mean pipeline execution latency of **$1.995\text{ ms} \pm 0.485\text{ ms}$** (maximum theoretical throughput of **$501.1\text{ FPS}$**), operating well within the $33.3\text{ ms}$ real-time boundary. Commands are dispatched via a debounced serial protocol to an Arduino UNO R4 WiFi executing non-blocking linear motion interpolation across 5 servo actuators. The result is a non-invasive, low-latency, and cost-effective paradigm for intuitive upper-limb prosthetic control.

---

### Chapter 5: Conclusion & Future Scope

**5.1 Conclusion**

This research successfully validates that geometric coordinate normalization combined with shallow machine learning and temporal smoothing provides a viable, low-latency alternative to invasive biosignal interfaces:

- **Invariant Feature Representation:** Shifting coordinates to the wrist origin and scaling via middle metacarpophalangeal palm length eliminated camera-distance and translational sensitivity without requiring complex deep convolutional architectures.
- **Real-Time Determinism:** Achieving sub-$2.0\text{ ms}$ execution latency ensures zero perceptible actuation lag between human visual intent and mechanical movement.
- **Mechanical Safety:** Combining temporal probability buffering, feature velocity filtering, and non-blocking C++ slew interpolation eliminated rapid servo chatter and mechanical current spikes.

---

**5.2 Future Scope**

- **Edge Vision Integration:** Porting the perception and inference pipeline from a host computer to an onboard embedded system (e.g., Raspberry Pi 5 or NVIDIA Jetson Orin Nano) mounted directly on the prosthetic socket.
- **Proportional Force Feedback:** Integrating flex sensors and fingertip force-sensitive resistors (FSRs) with closed-loop PID control to enable delicate object grasping without crushing.
- **Hybrid Multimodal Control:** Fusing monocular computer vision with lightweight 2-channel sEMG for eye-free grasp triggering in obstructed line-of-sight conditions.

---

### Final Project Deliverables Checklist

| Deliverable                     | File / Artifact                                      | Status                                     |
| ------------------------------- | ---------------------------------------------------- | ------------------------------------------ |
| **Feature Extraction Pipeline** | `feature_extraction.py`                              | Complete (73D Invariant Vector)            |
| **Model Artifacts**             | `models/gesture_model.pkl`, `scaler.pkl`             | Trained (100% Test Accuracy)               |
| **Intent Prediction Engine**    | `intent_engine.py`                                   | Complete ($N=8$ Sliding Window + Velocity) |
| **Microcontroller Firmware**    | `arduino/prosthetic_control.ino`                     | Verified (Wokwi & Arduino UNO R4)          |
| **Real-Time Digital Twin**      | `visualizer.py`, `main.py`                           | Complete (Side-by-side Dual Viewport)      |
| **Empirical Latency Profile**   | `evaluate_system.py`, `models/latency_benchmark.png` | Benchmarked ($1.995\text{ ms}$ mean cycle) |
| **Hardware Diagnostics**        | `test_servos.py`                                     | Complete (CLI Actuator Sweep)              |
| **Repository Documentation**    | `README.md`                                          | Pushed to GitHub                           |
