"""
Machine Learning Training & Benchmarking Pipeline.
Loads gesture data, normalizes features, trains KNN and SVM classifiers,
evaluates performance metrics, and saves the optimal model and scaler weights.
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import config

def train():
    if not os.path.exists(config.CSV_PATH):
        raise FileNotFoundError(f"Missing dataset! Expected file at {config.CSV_PATH}")

    print(f"Loading dataset from: {config.CSV_PATH}")
    df = pd.read_csv(config.CSV_PATH)

    if df.empty or len(df) < 50:
        raise ValueError("Dataset has too few samples. Ensure data collection ran correctly.")

    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values.astype(int)

    print(f"Dataset shape: Features={X.shape}, Labels={y.shape}")
    print("Class distribution in dataset:")
    for lbl, count in zip(*np.unique(y, return_counts=True)):
        print(f"  Class [{lbl}] {config.GESTURE_LABELS.get(lbl, 'Unknown')}: {count} samples")

    # Split dataset: 80% Training, 20% Testing (stratified to preserve class ratios)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Standardize feature distributions (Zero mean, unit variance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define candidate classifiers
    models = {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "SVM (RBF Kernel)": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
    }

    best_acc = 0.0
    best_model_name = None
    best_model_obj = None

    print("\n--- Model Evaluation & Benchmark ---")
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)

        print(f"\nModel: {name}")
        print(f"  Test Accuracy: {acc * 100:.2f}%")
        print(f"  5-Fold CV Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
        print("  Classification Report:")
        target_names = [config.GESTURE_LABELS[i] for i in sorted(np.unique(y))]
        print(classification_report(y_test, y_pred, target_names=target_names))

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model_obj = clf

    print(f"\nOptimal Model Selected: {best_model_name} (Accuracy: {best_acc * 100:.2f}%)")

    # Serialize model and scaler artifacts
    joblib.dump(best_model_obj, config.MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)
    print(f"Saved model to: {config.MODEL_PATH}")
    print(f"Saved scaler to: {config.SCALER_PATH}")

    # Generate and save Confusion Matrix plot
    y_best_pred = best_model_obj.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_best_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[config.GESTURE_LABELS[i] for i in sorted(np.unique(y))],
                yticklabels=[config.GESTURE_LABELS[i] for i in sorted(np.unique(y))])
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Ground Truth Label")
    plt.tight_layout()
    
    cm_path = os.path.join(config.MODEL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    print(f"Confusion matrix plot saved to: {cm_path}")
    plt.close()

if __name__ == "__main__":
    train()