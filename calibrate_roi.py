"""
calibrate_roi.py
────────────────
Interactive tool to visually set the ROI polygon for your video.
Run BEFORE main.py when using a new camera angle.

Usage:
    python calibrate_roi.py

Controls:
    - LEFT CLICK  → add a polygon vertex
    - RIGHT CLICK → undo last vertex
    - ENTER / 's' → print the ROI_POLYGON_FRAC for config.py
    - 'r'         → reset all points
    - 'q'         → quit without saving
"""

import cv2
import numpy as np
from config import VIDEO_PATH

points: list[tuple[int, int]] = []
frame_orig: np.ndarray | None = None
frame_h: int = 0
frame_w: int = 0


def mouse_cb(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"  + Point {len(points)}: ({x}, {y})  "
              f"→ frac ({x/frame_w:.3f}, {y/frame_h:.3f})")
    elif event == cv2.EVENT_RBUTTONDOWN and points:
        removed = points.pop()
        print(f"  - Removed: {removed}")


def draw(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    if len(points) >= 2:
        for i in range(1, len(points)):
            cv2.line(out, points[i - 1], points[i], (0, 230, 230), 2)
    if len(points) >= 3:
        cv2.line(out, points[-1], points[0], (0, 230, 230), 1)   # close outline
        overlay = out.copy()
        cv2.fillPoly(overlay, [np.array(points, dtype=np.int32)], (200, 200, 0))
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
    for p in points:
        cv2.circle(out, p, 6, (0, 0, 255), -1)
    # Instructions
    cv2.putText(out, "LEFT CLICK=add  RIGHT CLICK=undo  ENTER=save  r=reset  q=quit",
                (10, frame_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2)
    return out


def print_result():
    if len(points) < 3:
        print("⚠  Need at least 3 points to form a polygon.")
        return
    fracs = [(round(x / frame_w, 4), round(y / frame_h, 4)) for x, y in points]
    print("\n" + "=" * 55)
    print("Copy this into config.py → ROI_POLYGON_FRAC:")
    print("=" * 55)
    print("ROI_POLYGON_FRAC = np.array([")
    for f in fracs:
        print(f"    [{f[0]}, {f[1]}],")
    print("], dtype=np.float32)")
    print("=" * 55 + "\n")


def main():
    global points, frame_orig, frame_h, frame_w

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Cannot open: {VIDEO_PATH}")
        return

    ret, frame_orig = cap.read()
    cap.release()
    if not ret:
        print("❌ Could not read first frame.")
        return

    frame_h, frame_w = frame_orig.shape[:2]
    # Downscale for display
    disp_w = 1280
    disp_h = int(frame_h * disp_w / frame_w)
    display_base = cv2.resize(frame_orig, (disp_w, disp_h))
    frame_w_d, frame_h_d = disp_w, disp_h

    # Temporarily override globals for mouse → use display coords
    frame_w, frame_h = frame_w_d, frame_h_d

    cv2.namedWindow("ROI Calibrator")
    cv2.setMouseCallback("ROI Calibrator", mouse_cb)

    print("🖱  Click to place ROI polygon vertices on the road area.")
    print("   Exclude sidewalks, parked cars, sky.")

    while True:
        img = draw(display_base.copy())
        cv2.imshow("ROI Calibrator", img)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key in (13, ord('s')):   # ENTER or 's'
            print_result()
        elif key == ord('r'):
            points = []
            print("  Reset.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
