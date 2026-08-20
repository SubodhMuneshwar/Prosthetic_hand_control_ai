"""
Feature Extraction Pipeline for Hand Gesture Recognition.
Transforms 3D landmark objects into translation-invariant,
scale-invariant, and distance-augmented numerical feature vectors.
"""
import numpy as np

class HandFeatureExtractor:
    def __init__(self):
        # Key landmark indices
        self.WRIST = 0
        self.THUMB_TIP = 4
        self.INDEX_MCP = 5
        self.INDEX_TIP = 8
        self.MIDDLE_MCP = 9
        self.MIDDLE_TIP = 12
        self.RING_TIP = 16
        self.PINKY_TIP = 20

    def extract_features(self, landmarks) -> np.ndarray:
        """
        Extracts 73 invariant features from hand landmarks.
        Accepts either a landmark list or a MediaPipe NormalizedLandmarkList.
        """
        # Unwrap landmarks if wrapped in an object
        if hasattr(landmarks, "landmark"):
            lm_list = landmarks.landmark
        else:
            lm_list = landmarks

        # Convert to raw NumPy coordinate array: shape (21, 3)
        raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)

        # 1. Translation Invariance: Shift coordinates relative to Wrist (origin)
        wrist_coord = raw_coords[self.WRIST]
        relative_coords = raw_coords - wrist_coord

        # 2. Scale Invariance: Scale relative to Wrist -> Middle MCP distance
        scale_ref = np.linalg.norm(raw_coords[self.MIDDLE_MCP] - wrist_coord)
        if scale_ref < 1e-6:
            scale_ref = 1.0  # Prevent division by zero

        normalized_coords = relative_coords / scale_ref
        coord_features = normalized_coords.flatten()  # 21 * 3 = 63 features

        # 3. Explicit Euclidean Distances (10 features)
        dist_features = [
            # Fingertip curling (distances to wrist)
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.WRIST]),
            np.linalg.norm(normalized_coords[self.INDEX_TIP] - normalized_coords[self.WRIST]),
            np.linalg.norm(normalized_coords[self.MIDDLE_TIP] - normalized_coords[self.WRIST]),
            np.linalg.norm(normalized_coords[self.RING_TIP] - normalized_coords[self.WRIST]),
            np.linalg.norm(normalized_coords[self.PINKY_TIP] - normalized_coords[self.WRIST]),

            # Pinch & grasp metrics (distances from thumb tip to other tips)
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.INDEX_TIP]),
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.MIDDLE_TIP]),
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.RING_TIP]),
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.PINKY_TIP]),

            # Finger spread metric
            np.linalg.norm(normalized_coords[self.INDEX_TIP] - normalized_coords[self.MIDDLE_TIP]),
        ]

        return np.hstack([coord_features, np.array(dist_features, dtype=np.float32)])