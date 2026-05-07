import numpy as np

# ── Input Video ──
VIDEO_PATH = "video.mp4"           # Ganti dengan nama video kamu

# ── YOLO Settings ──
MODEL_NAME = "yolov8n.pt"          # n=nano (cepat), s=small, m=medium
CONFIDENCE_THRESHOLD = 0.45
INPUT_SIZE = 640                   # Sesuai proposal

# ── Tracking & Logic ──
FRAME_BUFFER = 12                  # 10-15 frame (proposal)
COSINE_THRESHOLD = -0.7            # cos < -0.7 = pelanggaran
MIN_MOVEMENT = 5.0                 # Filter jitter saat berhenti

# ── Arah Jalan (Legal Flow) ──
# Format: [dx, dy] | panjang harus 1 (normalized)
# Lajur kanan = ke bawah (0, 1) | Lajur kiri = ke atas (0, -1)
FLOW_RIGHT = np.array([0.0, 1.0])
FLOW_LEFT  = np.array([0.0, -1.0])

# Garis pembatas lajur (koordinat x)
# Nanti kalibrasi pakai script bantuan
LANE_DIVIDER_X = 320

# ── Kelas Kendaraan (COCO) ──
# 2=Car, 3=Motorcycle, 5=Bus, 7=Truck
VEHICLE_CLASSES = [2, 3, 5, 7]
CLASS_NAMES = {2: "Mobil", 3: "Motor", 5: "Bus", 7: "Truk"}

# ── Output ──
SAVE_VIOLATIONS = True             # Simpan screenshot pelanggar?
OUTPUT_FOLDER = "violations"       # Folder penyimpanan