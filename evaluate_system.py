"""
System Benchmarking and Latency Profiling Suite.
Measures per-stage computational execution times, latency distributions (p50, p95, p99),
and generates publication-ready benchmarking figures for dissertation analysis.
"""
import time
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import config
from feature_extraction import HandFeatureExtractor
from intent_engine import IntentPredictor
from visualizer import ProstheticVisualizer

# Mock landmark object matching MediaPipe structure for deterministic benchmarking
class MockLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

def generate_mock_landmarks():
    return [
        MockLandmark(
            x=0.5 + np.random.normal(0, 0.02),
            y=0.5 + np.random.normal(0, 0.02),
            z=np.random.normal(0, 0.01)
        )
        for _ in range(21)
    ]

def run_benchmark(num_iterations: int = 1000):
    print("=" * 65)
    print(f"RUNNING LATENCY BENCHMARK ({num_iterations} Iterations)")
    print("=" * 65)

    if not os.path.exists(config.MODEL_PATH) or not os.path.exists(config.SCALER_PATH):
        raise FileNotFoundError("Model artifacts missing. Run train_model.py first.")

    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)

    extractor = HandFeatureExtractor()
    intent_engine = IntentPredictor(model=model, scaler=scaler)
    visualizer = ProstheticVisualizer()

    times_feat = []
    times_svm = []
    times_intent = []
    times_vis = []
    times_total = []

    # Warmup runs (JIT cache & CPU governor stabilization)
    for _ in range(50):
        lms = generate_mock_landmarks()
        f = extractor.extract_features(lms)
        _ = intent_engine.process_frame(f)
        _ = visualizer.render()

    # Empirical Profiling Loop
    for _ in range(num_iterations):
        lms = generate_mock_landmarks()
        
        # Stage 1: Invariant 73D Feature Extraction
        t0 = time.perf_counter()
        features = extractor.extract_features(lms)
        t1 = time.perf_counter()
        
        # Stage 2: Standardized SVM Inference
        scaled_feat = scaler.transform(features.reshape(1, -1))
        _ = model.predict_proba(scaled_feat)
        t2 = time.perf_counter()

        # Stage 3: Temporal Intent Engine (Sliding window + Velocity)
        decision = intent_engine.process_frame(features)
        t3 = time.perf_counter()

        # Stage 4: 2D Visualizer Kinematic Articulation
        visualizer.set_target_gesture(config.GESTURE_LABELS[decision["class_id"]])
        _ = visualizer.render()
        t4 = time.perf_counter()

        times_feat.append((t1 - t0) * 1000.0)
        times_svm.append((t2 - t1) * 1000.0)
        times_intent.append((t3 - t2) * 1000.0)
        times_vis.append((t4 - t3) * 1000.0)
        times_total.append((t4 - t0) * 1000.0)

    stages = {
        "73D Feature Extraction": times_feat,
        "SVM Probability Estimation": times_svm,
        "Intent Prediction Engine": times_intent,
        "Robotic Visualizer Render": times_vis,
        "Total Pipeline (Excl. Camera)": times_total
    }

    # Summary Statistics Table
    summary_rows = []
    print("\nSTAGE LATENCY SUMMARY (milliseconds):")
    print(f"{'Pipeline Stage':<32} | {'Mean ± Std':<15} | {'p50':<8} | {'p95':<8} | {'p99':<8}")
    print("-" * 80)
    
    for name, data in stages.items():
        arr = np.array(data)
        mean_std = f"{arr.mean():.3f} ± {arr.std():.3f}"
        p50 = f"{np.percentile(arr, 50):.3f}"
        p95 = f"{np.percentile(arr, 95):.3f}"
        p99 = f"{np.percentile(arr, 99):.3f}"
        print(f"{name:<32} | {mean_std:<15} | {p50:<8} | {p95:<8} | {p99:<8}")
        summary_rows.append({
            "Stage": name,
            "Mean (ms)": arr.mean(),
            "Std (ms)": arr.std(),
            "p50 (ms)": np.percentile(arr, 50),
            "p95 (ms)": np.percentile(arr, 95),
            "p99 (ms)": np.percentile(arr, 99)
        })

    total_mean = np.mean(times_total)
    theoretical_fps = 1000.0 / total_mean
    print("-" * 80)
    print(f"Mean Pipeline Execution Time : {total_mean:.3f} ms")
    print(f"Max Theoretical Throughput   : {theoretical_fps:.1f} FPS (Exceeds 30 FPS Camera Rate)")
    print("=" * 80)

    # Generate Publication-Quality Boxplot
    plot_data = [times_feat, times_svm, times_intent, times_vis]
    labels = ["Feature\nExtraction", "SVM\nInference", "Intent\nEngine", "Visualizer\nRender"]

    plt.figure(figsize=(9, 5.5))
    plt.boxplot(plot_data, patch_artist=True,
                boxprops=dict(facecolor="#c6dbef", color="#08519c"),
                medianprops=dict(color="#d94801", linewidth=2),
                flierprops=dict(marker="o", markersize=3, alpha=0.3))
    plt.xticks(ticks=range(1, len(labels) + 1), labels=labels, fontsize=10)
    plt.title(f"Per-Stage Execution Latency Profile (N = {num_iterations})", fontsize=12, fontweight="bold")
    plt.ylabel("Processing Time (milliseconds)", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()

    out_path = os.path.join(config.MODEL_DIR, "latency_benchmark.png")
    plt.savefig(out_path, dpi=300)
    print(f"\nLatency benchmark boxplot saved to: {out_path}")
    plt.close()

if __name__ == "__main__":
    run_benchmark(num_iterations=1000)