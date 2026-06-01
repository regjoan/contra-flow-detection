import numpy as np

# ── Input Video ──
VIDEO_PATH = "Screen Recording 2026-05-28 at 15.11.28.mov"           # Path to your video file

# ── YOLO Settings ──
MODEL_NAME = "yolov8n.pt"          # n=nano (fast), s=small, m=medium (more accurate)
CONFIDENCE_THRESHOLD = 0.40
INPUT_SIZE = 640

# ── ONE-WAY FLOW DIRECTION ──
# Camera is mounted high, looking down Jl. Letjen Suprapto V. Utara.
# Legal direction = vehicles moving TOWARD the camera = moving downward in the frame.
# Image-space: Y increases downward, so legal direction vector is (0, +1).
# Contra-flow violator = moving AWAY from camera = net dy is negative.
LEGAL_FLOW_VECTOR = np.array([0.0, 1.0])   # [dx, dy] – toward camera (+y in image)

# ── Detection ROI (Region of Interest) ──
# Polygon corners as fractions of (frame_width, frame_height), range [0..1].
# Defines the drivable road area; vehicles outside are ignored.
# Tuned for the 3600x2260 fisheye CCTV on this road.
# Adjust by running: python calibrate_roi.py
ROI_POLYGON_FRAC = np.array([
    [0.22, 0.22],   # top-left
    [0.78, 0.22],   # top-right
    [1.00, 1.00],   # bottom-right
    [0.00, 1.00],   # bottom-left
], dtype=np.float32)

# ── Tracking / Motion Settings ──
FRAME_BUFFER = 20           # Compare position now vs N frames ago (≈0.4 s at 50 fps)
MIN_MOVEMENT = 15.0         # Pixels: ignore near-stationary vehicles (high-res video)
SMOOTH_WINDOWS = 3          # Average direction over last N windows to reduce noise

# ── Violation Decision ──
# Cosine similarity between normalized motion vector and LEGAL_FLOW_VECTOR.
# Range: +1 (same dir) … -1 (opposite dir).
# Flag as violation when cos < COSINE_THRESHOLD (vehicle going against the flow).
COSINE_THRESHOLD = -0.40    # ~114° off legal direction → contra-flow

# Number of consecutive FRAME_BUFFER windows a vehicle must score below
# COSINE_THRESHOLD before it is confirmed as a violator (reduces false alarms).
VIOLATION_CONFIRM_FRAMES = 4

# ── Vehicle Classes (COCO IDs) ──
VEHICLE_CLASSES = [2, 3, 5, 7]
CLASS_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# ── Output ──
SAVE_VIOLATIONS = True
OUTPUT_FOLDER = "violations"

# ── Visualization ──
SHOW_TRAILS     = True    # Draw motion trail behind each tracked vehicle
TRAIL_LENGTH    = 30      # Number of past centroids in trail
SHOW_ROI        = True    # Overlay ROI polygon on display
SHOW_FLOW_ARROW = True    # Draw legal-direction arrow on frame
