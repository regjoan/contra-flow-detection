import cv2
import os
from datetime import datetime
from config import *

# Buat folder violations kalau belum ada
if SAVE_VIOLATIONS and not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

def draw_results(frame, detections, labels, tracker):
    """
    Gambar kotak, tulisan, dan counter di frame
    """
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    
    # Gambar garis pembatas lajur (garis putus-putus)
    cv2.line(annotated, (LANE_DIVIDER_X, 0), (LANE_DIVIDER_X, h), (255, 255, 0), 2)
    
    # Gambar tiap deteksi
    for i, (xyxy, _, _, _, _, _) in enumerate(detections):
        x1, y1, x2, y2 = map(int, xyxy)
        label = labels[i]
        
        # Warna kotak: merah kalau violator, hijau kalau normal
        is_violator = label["track_id"] in tracker.violators
        color = (0, 0, 255) if is_violator else (0, 255, 0)
        thickness = 4 if is_violator else 2
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        
        # Tulis label di atas kotak
        text = label["text"]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        cv2.putText(annotated, text, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Info panel pojok kiri atas
    cv2.rectangle(annotated, (10, 10), (350, 90), (0, 0, 0), -1)
    cv2.putText(annotated, f"Pelanggaran: {tracker.violation_count}",
               (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(annotated, f"Aktif: {len(tracker.history)} kendaraan",
               (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return annotated

def save_violation(frame, track_id):
    """Simpan screenshot pelanggaran"""
    if not SAVE_VIOLATIONS:
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{OUTPUT_FOLDER}/violation_id{track_id}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"📸 Bukti disimpan: {filename}")