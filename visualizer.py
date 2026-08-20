"""
AI Telemetry & Articulated Digital Twin Engine.
Renders neural network layer activations, synaptic connection weights,
segmented joint telemetry gauges, and an articulated cybernetic hand.
"""
import cv2
import numpy as np

class ProstheticVisualizer:
    def __init__(self, width: int = 460, height: int = 540):
        self.width = width
        self.height = height
        
        # Joint angles in degrees (Thumb, Index, Middle, Ring, Pinky)
        self.current_angles = [15.0, 15.0, 15.0, 15.0, 15.0]
        self.target_angles = [15.0, 15.0, 15.0, 15.0, 15.0]
        self.interpolation_speed = 8.0

        # Anchor coordinates
        self.wrist_center = (230, 295)
        self.finger_bases = [
            (130, 235),  # Thumb
            (175, 170),  # Index
            (230, 155),  # Middle
            (285, 170),  # Ring
            (330, 195)   # Pinky
        ]
        
        # Phalange link lengths
        self.finger_segments = [
            [34, 28],      # Thumb
            [38, 28, 18],  # Index
            [42, 32, 20],  # Middle
            [38, 28, 18],  # Ring
            [32, 22, 16]   # Pinky
        ]
        
        self.base_orientations = [-145, -96, -90, -84, -65]
        self.probabilities = [0.0] * 5
        self.labels = ["OPEN", "CLOSE", "PINCH", "POINT", "STOP"]
        self.anim_tick = 0

    def set_target_gesture(self, gesture_name: str):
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

    def set_probabilities(self, probs):
        if probs is not None and len(probs) == len(self.labels):
            self.probabilities = probs

    def update(self):
        self.anim_tick = (self.anim_tick + 1) % 360
        for i in range(5):
            diff = self.target_angles[i] - self.current_angles[i]
            if abs(diff) > self.interpolation_speed:
                self.current_angles[i] += np.sign(diff) * self.interpolation_speed
            else:
                self.current_angles[i] = self.target_angles[i]

    def _draw_cyber_panel(self, canvas, x, y, w, h, title=""):
        """Draws a tactical cut-corner sci-fi card container."""
        cut = 10
        pts = np.array([
            [x + cut, y], [x + w, y], [x + w, y + h - cut],
            [x + w - cut, y + h], [x, y + h], [x, y + cut]
        ], np.int32)
        cv2.fillPoly(canvas, [pts], (14, 17, 23))
        cv2.polylines(canvas, [pts], True, (35, 48, 68), 1, cv2.LINE_AA)
        
        # Corner accent highlights
        cv2.line(canvas, (x, y + cut), (x + cut, y), (0, 240, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (x + w - cut, y + h), (x + w, y + h - cut), (0, 240, 255), 2, cv2.LINE_AA)

        if title:
            cv2.putText(canvas, title, (x + 14, y + 16),
                        cv2.FONT_HERSHEY_DUPLEX, 0.36, (0, 240, 255), 1, cv2.LINE_AA)

    def render(self, active_gesture="STANDBY", tx_status="IDLE") -> np.ndarray:
        self.update()
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = (8, 10, 14)  # Deep obsidian matte

        # 1. Top HUD Status
        self._draw_cyber_panel(canvas, 10, 10, self.width - 20, 50, title="// COGNITIVE ACTUATION TWIN")
        status_color = (0, 255, 136) if active_gesture not in ["NO HAND", "UNKNOWN", "STANDBY"] else (0, 180, 255)
        cv2.putText(canvas, f"INTENT: {active_gesture}", (24, 46),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, status_color, 1, cv2.LINE_AA)
        
        # Serial Badge
        cv2.rectangle(canvas, (self.width - 140, 22), (self.width - 22, 48), (20, 28, 38), -1)
        cv2.rectangle(canvas, (self.width - 140, 22), (self.width - 22, 48), (40, 60, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, tx_status[:13], (self.width - 132, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 210, 230), 1, cv2.LINE_AA)

        # 2. Articulated Robotic Chassis
        self._draw_cyber_panel(canvas, 10, 68, self.width - 20, 262)

        # Palm Carbon-Weave Backplate
        palm_pts = np.array([
            [110, 250], [155, 180], [230, 165], [305, 180],
            [345, 210], [325, 300], [230, 318], [140, 305]
        ], np.int32)
        cv2.fillPoly(canvas, [palm_pts], (22, 28, 38))
        cv2.polylines(canvas, [palm_pts], True, (45, 65, 90), 1, cv2.LINE_AA)

        # Core Node Matrix
        pulse_r = int(20 + 2 * np.sin(np.radians(self.anim_tick * 4)))
        cv2.circle(canvas, self.wrist_center, pulse_r, (25, 35, 48), -1)
        cv2.circle(canvas, self.wrist_center, 20, (0, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "5-DOF", (214, 299), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)

        # Render Articulated Fingers & Active Tendons
        finger_tags = ["THM", "IDX", "MID", "RNG", "PNK"]
        for idx in range(5):
            flex_ratio = (self.current_angles[idx] - 15.0) / 150.0
            start_x, start_y = self.finger_bases[idx]

            # Fiber Optic Tendon Line
            cv2.line(canvas, self.wrist_center, (start_x, start_y), (40, 60, 80), 1, cv2.LINE_AA)
            cv2.circle(canvas, (start_x, start_y), 4, (0, 240, 255), -1, cv2.LINE_AA)

            current_angle_rad = np.radians(self.base_orientations[idx])
            segments = self.finger_segments[idx]
            curr_pt = (start_x, start_y)
            curl_per_link = np.radians(flex_ratio * (125.0 / len(segments)))

            for seg_len in segments:
                current_angle_rad += curl_per_link
                end_x = int(curr_pt[0] + seg_len * np.cos(current_angle_rad))
                end_y = int(curr_pt[1] + seg_len * np.sin(current_angle_rad))

                # Gradient coloration: Neon Cyan (Open) -> Neon Violet/Orange (Flexed)
                color = (
                    int(255 * (1 - flex_ratio) * 0.9),
                    int(240 * (1 - flex_ratio * 0.6)),
                    int(255 * flex_ratio)
                )
                cv2.line(canvas, curr_pt, (end_x, end_y), color, 4, cv2.LINE_AA)
                cv2.circle(canvas, (end_x, end_y), 3, (255, 255, 255), -1, cv2.LINE_AA)
                curr_pt = (end_x, end_y)

            # Fingertip Target Reticle
            cv2.circle(canvas, curr_pt, 5, (0, 240, 255), 1, cv2.LINE_AA)

        # 3. Segmented Servo Joint Gauges
        self._draw_cyber_panel(canvas, 10, 338, self.width - 20, 78, title="// SERVO ACTUATION VECTORS")
        for i, tag in enumerate(finger_tags):
            bx = 20 + i * 85
            ang = int(self.current_angles[i])
            pct = (ang - 15) / 150.0

            cv2.putText(canvas, f"{tag}: {ang:03d}d", (bx, 368),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 205, 230), 1, cv2.LINE_AA)
            
            # Segmented 6-block Meter
            for b in range(6):
                seg_x = bx + b * 11
                seg_filled = (b / 6.0) <= pct
                seg_color = (0, 240, 255) if seg_filled else (25, 35, 48)
                cv2.rectangle(canvas, (seg_x, 376), (seg_x + 8, 386), seg_color, -1)

        # 4. Neural Network Synapse & Softmax Density
        self._draw_cyber_panel(canvas, 10, 424, self.width - 20, 106, title="// NEURAL SOFTMAX DISTRIBUTION")
        input_node = (36, 480)
        cv2.circle(canvas, input_node, 7, (0, 240, 255), -1, cv2.LINE_AA)

        for i, (lbl, prob) in enumerate(zip(self.labels, self.probabilities)):
            out_y = 444 + i * 15
            out_node = (95, out_y + 4)

            # Synaptic weight intensity
            alpha_b = int(255 * prob)
            syn_color = (alpha_b, int(240 * prob), int(255 * prob)) if prob > 0.1 else (25, 35, 48)
            cv2.line(canvas, input_node, out_node, syn_color, 1, cv2.LINE_AA)
            cv2.circle(canvas, out_node, 4, syn_color, -1, cv2.LINE_AA)

            # Probability Density Bar
            cv2.putText(canvas, f"{lbl:<5}", (110, out_y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (180, 200, 220), 1, cv2.LINE_AA)
            
            bar_start_x = 160
            bar_max_w = self.width - 230
            cv2.rectangle(canvas, (bar_start_x, out_y), (bar_start_x + bar_max_w, out_y + 8), (22, 28, 38), -1)
            fill_w = int(bar_max_w * min(max(prob, 0.0), 1.0))
            p_color = (0, 255, 136) if prob > 0.6 else (0, 240, 255)
            cv2.rectangle(canvas, (bar_start_x, out_y), (bar_start_x + fill_w, out_y + 8), p_color, -1)
            
            cv2.putText(canvas, f"{prob * 100:4.1f}%", (self.width - 60, out_y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 220, 240), 1, cv2.LINE_AA)

        return canvas