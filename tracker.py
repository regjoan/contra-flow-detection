import numpy as np
from collections import defaultdict, deque
from config import *

class ContraFlowTracker:
    def __init__(self):
        # Simpan riwayat posisi tiap ID
        self.history = defaultdict(lambda: deque(maxlen=20))
        self.violators = set()          # ID yang sudah ketahuan
        self.violation_count = 0        # Total pelanggaran unik
    
    def update(self, detections):
        """
        Terima hasil deteksi + tracking, keluarkan label & daftar pelanggar baru
        """
        labels = []
        new_violators = []
        
        for xyxy, mask, conf, class_id, track_id, data in detections:
            if track_id is None:
                continue
            
            # Hitung titik tengah (centroid)
            x1, y1, x2, y2 = xyxy
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            current = np.array([cx, cy])
            
            # Simpan ke riwayat
            self.history[track_id].append(current)
            
            # Default status
            status = "NORMAL"
            color = "GREEN"
            
            # Cek pelanggaran kalau data sudah cukup (12 frame)
            if len(self.history[track_id]) >= FRAME_BUFFER:
                if self._is_violating(track_id, current):
                    status = "VIOLATION"
                    color = "RED"
                    
                    if track_id not in self.violators:
                        self.violators.add(track_id)
                        self.violation_count += 1
                        new_violators.append(track_id)
            
            # Buat teks label
            name = CLASS_NAMES.get(class_id, "Kendaraan")
            labels.append({
                "text": f"ID:{track_id} {name} | {status}",
                "color": color,
                "track_id": track_id
            })
        
        return labels, new_violators
    
    def _is_violating(self, track_id, current_pos):
        """Rumus inti dari proposal"""
        hist = list(self.history[track_id])
        old_pos = hist[-FRAME_BUFFER]  # Posisi 12 frame lalu
        
        # Vector gerak: d = Ct - Ct-12
        d = current_pos - old_pos
        
        # Filter 1: Abaikan kalau hampir gak gerak (jitter)
        magnitude = np.linalg.norm(d)
        if magnitude < MIN_MOVEMENT:
            return False
        
        # Normalisasi vector d
        d_norm = d / magnitude
        
        # Tentukan lajur (kanan/kiri) berdasarkan posisi x
        L = FLOW_RIGHT if current_pos[0] > LANE_DIVIDER_X else FLOW_LEFT
        
        # Rumus Cosine Similarity: cos(θ) = d · L
        cos_theta = np.dot(d_norm, L)
        
        # Filter 2: Pelanggaran kalau cos < -0.7 (sudut > 135°)
        return cos_theta < COSINE_THRESHOLD