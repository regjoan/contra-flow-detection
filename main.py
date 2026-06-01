import cv2
import supervision as sv
from config import *
from detector import YOLODetector
from tracker import ContraFlowTracker
from utils import draw_results, save_violation
import time


def main():
    print("=" * 55)
    print("🚦  CONTRA-FLOW DETECTION  –  ONE-WAY ROAD MODE")
    print("    Jl. Letjen Suprapto V. Utara, Semarang")
    print("=" * 55)
    print(f"Legal flow  : TOWARD camera (vector {LEGAL_FLOW_VECTOR})")
    print(f"Violation   : cos(θ) < {COSINE_THRESHOLD}  |  confirmed after "
          f"{VIOLATION_CONFIRM_FRAMES} consecutive detections")
    print()

    # ── Initialise components ──
    detector  = YOLODetector()
    tracker   = ContraFlowTracker()
    byte_track = sv.ByteTrack()

    # ── Open video ──
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {VIDEO_PATH}")
        return

    fps_src  = cap.get(cv2.CAP_PROP_FPS) or 30
    total_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"▶  Video  : {VIDEO_PATH}  ({vid_w}×{vid_h}  {fps_src:.1f}fps  "
          f"{total_fr} frames)")
    print("Press 'q' to quit, 's' to save current frame\n")

    # Optional: save annotated output video
    SAVE_OUTPUT_VIDEO = True
    out_writer = None
    if SAVE_OUTPUT_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(
            "output_contraflow.mp4", fourcc, fps_src, (vid_w, vid_h))

    frame_count = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("✅ End of video.")
            break

        frame_count += 1

        # ── 1. Detect ──
        detections = detector.detect(frame)

        # ── 2. Track ──
        detections = byte_track.update_with_detections(detections)

        # ── 3. Analyse direction ──
        labels, new_violators = tracker.update(detections)

        # ── 4. Visualise ──
        display = draw_results(frame, detections, labels, tracker)

        # Overlay processing FPS
        elapsed = time.time() - t0
        proc_fps = frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(display, f"proc {proc_fps:.1f}fps | frame {frame_count}/{total_fr}",
                    (vid_w - 420, vid_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # ── 5. Save evidence for new violators ──
        for vid_id in new_violators:
            print(f"🚨 NEW CONTRAFLOW VIOLATOR  ID:{vid_id}  "
                  f"(frame {frame_count})")
            save_violation(frame, vid_id)

        # ── 6. Display / write ──
        if out_writer:
            out_writer.write(display)

        # Scale display to 1280 wide so it fits on screen
        disp_w = 1280
        disp_h = int(vid_h * disp_w / vid_w)
        display_small = cv2.resize(display, (disp_w, disp_h))
        cv2.imshow("Contra-Flow Detection", display_small)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("⏹  Stopped by user.")
            break
        elif key == ord('s'):
            fname = f"snapshot_frame{frame_count}.jpg"
            cv2.imwrite(fname, frame)
            print(f"📷  Snapshot saved: {fname}")

    # ── Cleanup ──
    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t0
    print(f"\n🏁  DONE")
    print(f"   Frames processed : {frame_count}")
    print(f"   Time elapsed     : {elapsed:.1f}s  ({frame_count/elapsed:.1f} fps)")
    print(f"   Violations found : {tracker.violation_count}")
    if tracker.confirmed_violators:
        print(f"   Violator IDs     : {sorted(tracker.confirmed_violators)}")


if __name__ == "__main__":
    main()
