"""
Kinematic Visualizer for 5-DOF Prosthetic Hand.
Renders a real-time articulated robotic hand simulation inside OpenCV.
"""
import cv2
import numpy as np

class ProstheticVisualizer:
    def __init__(self, width: int = 360, height: int = 480):
        self.width = width
        self.height = height
        
        # Joint angles in degrees (Thumb, Index, Middle, Ring, Pinky)
        # 15° = Fully Open/Extended, 165° = Fully Closed/Flexed
        self.current_angles = [15.0, 15.0, 15.0, 15.0, 15.0]
        self.target_angles = [15.0, 15.0, 15.0, 15.0, 15.0]
        
        # Motion interpolation rate (degrees per frame)
        self.interpolation_speed = 6.0

        # Finger base anchor coordinates (x, y) on the canvas
        self.finger_bases = [
            (90, 310),   # Thumb
            (130, 240),  # Index
            (180, 225),  # Middle
            (230, 240),  # Ring
            (275, 260)   # Pinky
        ]
        
        # Segment lengths for proximal, intermediate, and distal phalanges
        self.finger_segments = [
            [35, 30],      # Thumb (2 phalanges)
            [38, 28, 20],  # Index (3 phalanges)
            [42, 32, 22],  # Middle (3 phalanges)
            [38, 28, 20],  # Ring (3 phalanges)
            [32, 22, 16]   # Pinky (3 phalanges)
        ]
        
        # Base resting angles relative to vertical (upward = -90°)
        self.base_orientations = [-140, -95, -90, -85, -70]

    def set_target_gesture(self, gesture_name: str):
        """Maps predicted gesture labels to 5-DOF joint target angles."""
        if gesture_name == "OPEN":
            self.target_angles = [15.0, 15.0, 15.0, 15.0, 15.0]
        elif gesture_name == "CLOSE":
            self.target_angles = [165.0, 165.0, 165.0, 165.0, 165.0]
        elif gesture_name == "PINCH":
            self.target_angles = [165.0, 165.0, 15.0, 15.0, 15.0]
        elif gesture_name == "POINT":
            self.target_angles = [165.0, 15.0, 165.0, 165.0, 165.0]
        elif gesture_name == "STOP":
            self.target_angles = [90.0, 90.0, 90.0, 90.0, 90.0]

    def update(self):
        """Smoothly steps current angles toward target angles (matches Arduino interpolation)."""
        for i in range(5):
            diff = self.target_angles[i] - self.current_angles[i]
            if abs(diff) > self.interpolation_speed:
                self.current_angles[i] += np.sign(diff) * self.interpolation_speed
            else:
                self.current_angles[i] = self.target_angles[i]

    def render(self) -> np.ndarray:
        """Draws the robotic palm and articulated kinematic fingers."""
        self.update()
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = (28, 28, 28)  # Dark metallic background

        # Render Palm Structure
        palm_poly = np.array([
            [80, 330], [120, 250], [180, 235], [240, 250], 
            [290, 275], [270, 390], [130, 410]
        ], np.int32)
        cv2.fillPoly(canvas, [palm_poly], (50, 50, 50))
        cv2.polylines(canvas, [palm_poly], True, (0, 220, 255), 2)

        # Render Palm Center Hub
        cv2.circle(canvas, (180, 340), 28, (70, 70, 70), -1)
        cv2.circle(canvas, (180, 340), 28, (0, 220, 255), 2)
        cv2.putText(canvas, "5-DOF", (160, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Render Articulated Fingers
        finger_names = ["T", "I", "M", "R", "P"]
        for idx in range(5):
            flex_ratio = (self.current_angles[idx] - 15.0) / 150.0  # 0.0 (Open) to 1.0 (Closed)
            start_x, start_y = self.finger_bases[idx]
            current_angle_rad = np.radians(self.base_orientations[idx])

            # Draw MCP base joint
            cv2.circle(canvas, (start_x, start_y), 6, (0, 165, 255), -1)

            segments = self.finger_segments[idx]
            curr_pt = (start_x, start_y)
            
            # Additional bend per phalanx as finger closes
            curl_per_segment = np.radians(flex_ratio * (120.0 / len(segments)))

            for seg_len in segments:
                current_angle_rad += curl_per_segment
                end_x = int(curr_pt[0] + seg_len * np.cos(current_angle_rad))
                end_y = int(curr_pt[1] + seg_len * np.sin(current_angle_rad))

                # Draw finger link and knuckle joint
                cv2.line(canvas, curr_pt, (end_x, end_y), (0, 255, 0) if flex_ratio < 0.5 else (0, 140, 255), 4)
                cv2.circle(canvas, (end_x, end_y), 5, (255, 255, 255), -1)
                curr_pt = (end_x, end_y)

            # Telemetry readout per finger
            cv2.putText(canvas, f"{finger_names[idx]}:{int(self.current_angles[idx])}d", 
                        (20 + idx * 65, self.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Visualizer Title
        cv2.putText(canvas, "ROBOTIC HAND SIMULATOR", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        return canvas