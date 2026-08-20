"""
Global Configuration for Prosthetic Hand Control System
Centralizes directories, gesture definitions, and hardware communication parameters.
"""
import os

# --- Path Configurations ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
CSV_PATH = os.path.join(DATA_DIR, "gesture_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "gesture_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Ensure runtime directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Gesture Class Definitions ---
# Modify or expand these according to your physical prosthetic hand capabilities
GESTURE_LABELS = {
    0: "OPEN",      # All fingers extended
    1: "CLOSE",     # Full power grasp / fist
    2: "PINCH",     # Thumb and Index pinch, other fingers open/relaxed
    3: "POINT",     # Index finger extended, others curled
    4: "STOP"       # Neutral / safe resting state
}

# --- Computer Vision Settings ---
CAMERA_INDEX = 0             # 0 = Default built-in laptop webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.70
MIN_TRACKING_CONFIDENCE = 0.60

# --- Intent Prediction & Temporal Filtering ---
TEMPORAL_WINDOW_SIZE = 8     # Number of consecutive frames to evaluate trajectory
CONFIDENCE_THRESHOLD = 0.80  # Minimum mean confidence required to activate a gesture
DEBOUNCE_TIME_SEC = 0.60     # Cooldown period (in seconds) between distinct commands

# --- Serial Hardware Communication ---
# On Windows: 'COM3', 'COM4', etc. | On Linux/macOS: '/dev/ttyUSB0'
SERIAL_PORT = "COM3"
BAUD_RATE = 115200
SERIAL_TIMEOUT = 0.05
ENABLE_SERIAL = False        # Set to True when your physical Arduino is plugged in