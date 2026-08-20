"""
Feature Extraction Pipeline for Hand Gesture Recognition.
Transforms raw MediaPipe 3D landmark objects into translation-invariant,
scale-invariant, and distance-augmented numerical feature vectors.
"""
import numpy as np

class HandFeatureExtractor:
    def __init__(self):
        # Key MediaPipe landmark indices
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
        Extracts 73 invariant features from MediaPipe landmarks.
        Input: MediaPipe NormalizedLandmarkList (21 points)
        Output: 1D NumPy array of shape (73,)
        """
        # Convert landmarks to raw array: shape (21, 3)
        raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark], dtype=np.float32)

        # 1. Translation Invariance: Shift all coordinates relative to Wrist (origin)
        wrist_coord = raw_coords[self.WRIST]
        relative_coords = raw_coords - wrist_coord

        # 2. Scale Invariance: Divide by distance between Wrist (0) and Middle MCP (9)
        scale_ref = np.linalg.norm(raw_coords[self.MIDDLE_MCP] - wrist_coord)
        if scale_ref < 1e-6:
            scale_ref = 1.0  # Prevent divide-by-zero errors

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

            # Pinch & Grasp relationships (distances from thumb tip to other tips)
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.INDEX_TIP]),
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.MIDDLE_TIP]),
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.RING_TIP]),
            np.linalg.norm(normalized_coords[self.THUMB_TIP] - normalized_coords[self.PINKY_TIP]),

            # Finger spread relationship
            np.linalg.norm(normalized_coords[self.INDEX_TIP] - normalized_coords[self.MIDDLE_TIP]),
        ]

        # Concatenate 63 coordinates + 10 distances = 73 dimensions
        return np.hstack([coord_features, np.array(dist_features, dtype=np.float32)])