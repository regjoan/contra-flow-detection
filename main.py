import cv2
import supervision as sv
from config import *
from detector import YOLODetector
from tracker import ContraFlowTracker
from utils import draw_results, save_violation

def main():
    print("=" * 50)
    print("🚦 CONTRA FLOW DETECTION SYSTEM")
    print("   Jalan Kaliurang KM 4 - KM 5")
    print("=" * 50)
    
    # Inisialisasi komponen
    detector = YOLODetector()
    tracker = ContraFlowTracker()
    byte_track = sv.ByteTrack()
    
    # Buka video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Gagal buka video: {VIDEO_PATH}")
        print("Pastikan file video ada di folder yang sama.")
        return
    
    print(f"▶️  Memproses video: {VIDEO_PATH}")
    print("Tekan 'q' untuk berhenti\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("✅ Video selesai.")
            break
        
        frame_count += 1
        
        # ── STEP 1: DETEKSI (YOLOv8) ──
        detections = detector.detect(frame)
        
        # ── STEP 2: TRACKING (ByteTrack) ──
        detections = byte_track.update_with_detections(detections)
        
        # ── STEP 3: CEK ARAH (Cosine) ──
        labels, new_violators = tracker.update(detections)
        
        # ── STEP 4: VISUALISASI ──
        display = draw_results(frame, detections, labels, tracker)
        
        # Simpan bukti kalau ada pelanggar baru
        for vid in new_violators:
            save_violation(frame, vid)
        
        cv2.imshow("Contra Flow Detection", display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Selesai
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n🏁 SELESAI")
    print(f"   Total frame diproses : {frame_count}")
    print(f"   Total pelanggaran    : {tracker.violation_count}")

if __name__ == "__main__":
    main()