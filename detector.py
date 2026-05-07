from ultralytics import YOLO
import supervision as sv
import numpy as np
import cv2
from config import *

class YOLODetector:
    def __init__(self):
        print(f"⏳ Loading YOLO model: {MODEL_NAME} ...")
        self.model = YOLO(MODEL_NAME)
        print("✅ YOLO ready!")
    
    def detect(self, frame):
        """
        Input: frame (gambar dari video)
        Output: detections (kotak-kotak kendaraan)
        """
        # Resize ke 640x640 untuk inference (sesuai proposal)
        resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
        
        # YOLO deteksi
        results = self.model(resized, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Scale bounding box kembali ke ukuran frame asli
        h, w = frame.shape[:2]
        scale_x = w / INPUT_SIZE
        scale_y = h / INPUT_SIZE
        
        if len(detections) > 0:
            detections.xyxy[:, [0, 2]] *= scale_x
            detections.xyxy[:, [1, 3]] *= scale_y
        
        # Filter: hanya kendaraan + confidence cukup tinggi
        mask = (
            (detections.confidence > CONFIDENCE_THRESHOLD) &
            (np.isin(detections.class_id, VEHICLE_CLASSES))
        )
        
        return detections[mask]