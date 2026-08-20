"""
Intent Prediction Engine.
Processes real-time feature streams across a temporal sliding window,
computes moving probability distributions, tracks trajectory stability,
and issues early intent triggers before gesture completion.
"""
from collections import deque
import numpy as np

class IntentPredictor:
    def __init__(self, model, scaler, window_size: int = 8, confidence_threshold: float = 0.80):
        self.model = model
        self.scaler = scaler
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        
        # Temporal ring buffers
        self.probability_history = deque(maxlen=window_size)
        self.feature_history = deque(maxlen=window_size)
        
        self.last_confirmed_gesture = "STOP"
        self.confirmed_gesture_id = 4

    def process_frame(self, feature_vector: np.ndarray) -> dict:
        """
        Evaluates current hand pose against temporal history.
        Input: Raw 73D feature vector.
        Output: Dictionary with predicted class, confidence, velocity, and trigger flag.
        """
        # 1. Standardize features
        scaled_feat = self.scaler.transform(feature_vector.reshape(1, -1))
        
        # 2. Extract class probability distribution from SVM/KNN
        probs = self.model.predict_proba(scaled_feat)[0]
        self.probability_history.append(probs)
        self.feature_history.append(scaled_feat[0])

        # 3. Compute temporal moving average across the window
        window_probs = np.array(self.probability_history)
        mean_probs = np.mean(window_probs, axis=0)
        
        predicted_class_idx = int(np.argmax(mean_probs))
        top_confidence = float(mean_probs[predicted_class_idx])

        # 4. Feature-space velocity calculation (Trajectory Stability)
        recent_vel = 0.0
        is_stable = False
        if len(self.feature_history) >= 2:
            recent_vel = float(np.linalg.norm(self.feature_history[-1] - self.feature_history[-2]))
            # Velocity threshold to distinguish between rapid flickers and deliberate poses
            is_stable = recent_vel < 2.0

        # 5. Intent Decision Logic
        intent_triggered = False
        if top_confidence >= self.confidence_threshold and is_stable:
            intent_triggered = True
            self.confirmed_gesture_id = predicted_class_idx

        return {
            "class_id": predicted_class_idx,
            "confidence": top_confidence,
            "all_probabilities": mean_probs,
            "intent_triggered": intent_triggered,
            "feature_velocity": recent_vel
        }

    def reset(self):
        """Flushes history when hand tracking is lost to prevent stale state carryover."""
        self.probability_history.clear()
        self.feature_history.clear()