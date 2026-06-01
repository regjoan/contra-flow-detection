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

    def _build_roi_mask(self, frame_h: int, frame_w: int) -> np.ndarray:
        """Convert fractional ROI polygon to a pixel-space binary mask."""
        pts = (ROI_POLYGON_FRAC * np.array([frame_w, frame_h])).astype(np.int32)
        mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """
        Run YOLO on frame, scale boxes back to original resolution,
        filter by class / confidence, and remove detections outside the ROI.
        """
        h, w = frame.shape[:2]

        # Resize for inference
        resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
        results = self.model(resized, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Scale bounding boxes back to original frame size
        scale_x = w / INPUT_SIZE
        scale_y = h / INPUT_SIZE
        if len(detections) > 0:
            detections.xyxy[:, [0, 2]] *= scale_x
            detections.xyxy[:, [1, 3]] *= scale_y

        # ── Filter 1: class and confidence ──
        mask_cls = (
            (detections.confidence > CONFIDENCE_THRESHOLD) &
            (np.isin(detections.class_id, VEHICLE_CLASSES))
        )
        detections = detections[mask_cls]

        # ── Filter 2: ROI – keep only vehicles whose centroid is inside ROI ──
        if len(detections) > 0:
            roi_mask = self._build_roi_mask(h, w)
            keep = []
            for xyxy in detections.xyxy:
                cx = int((xyxy[0] + xyxy[2]) / 2)
                cy = int((xyxy[1] + xyxy[3]) / 2)
                # Clamp to frame bounds
                cx = max(0, min(w - 1, cx))
                cy = max(0, min(h - 1, cy))
                keep.append(roi_mask[cy, cx] > 0)
            detections = detections[np.array(keep, dtype=bool)]

        return detections
