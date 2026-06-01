import cv2
import os
import numpy as np
from datetime import datetime
from collections import defaultdict, deque
from config import *

# Create output folder if needed
if SAVE_VIOLATIONS and not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# Persistent trail storage (kept here so it survives across frames)
_trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))

# Color palette (BGR)
COLOR = {
    "GREEN":  (50, 220, 50),    # normal
    "ORANGE": (0, 165, 255),    # suspect (building streak)
    "RED":    (0, 40, 255),     # confirmed violator
    "YELLOW": (0, 230, 230),    # ROI border
    "WHITE":  (255, 255, 255),
    "BLACK":  (0, 0, 0),
    "BLUE":   (230, 100, 30),   # flow arrow
}


def draw_results(frame: np.ndarray, detections, labels: list[dict],
                 tracker) -> np.ndarray:
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # ── ROI polygon overlay ──
    if SHOW_ROI:
        pts = (ROI_POLYGON_FRAC * np.array([w, h])).astype(np.int32)
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [pts], (200, 200, 0))
        cv2.addWeighted(overlay, 0.08, annotated, 0.92, 0, annotated)
        cv2.polylines(annotated, [pts], isClosed=True,
                      color=COLOR["YELLOW"], thickness=2)

    # ── Legal flow arrow (bottom-centre → slightly above) ──
    if SHOW_FLOW_ARROW:
        ax, ay = w // 2, int(h * 0.85)
        arrow_len = int(h * 0.12)
        # LEGAL_FLOW_VECTOR = (0, +1) → points downward in image = toward camera
        ex = int(ax + LEGAL_FLOW_VECTOR[0] * arrow_len)
        ey = int(ay + LEGAL_FLOW_VECTOR[1] * arrow_len)
        cv2.arrowedLine(annotated, (ax, ay), (ex, ey),
                        COLOR["BLUE"], 3, tipLength=0.3)
        cv2.putText(annotated, "LEGAL FLOW", (ax - 55, ay - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR["BLUE"], 2)

    # ── Per-vehicle: trails + bounding boxes + labels ──
    for i, (xyxy, _, _, _, track_id, _) in enumerate(detections):
        if track_id is None or i >= len(labels):
            continue

        label = labels[i]
        color_key = label["color"]          # "GREEN" / "ORANGE" / "RED"
        bgr = COLOR[color_key]
        thickness = 4 if color_key == "RED" else (2 if color_key == "ORANGE" else 2)

        cx = int((xyxy[0] + xyxy[2]) / 2)
        cy = int((xyxy[1] + xyxy[3]) / 2)

        # Update trail
        if SHOW_TRAILS:
            _trails[track_id].append((cx, cy))
            pts_trail = list(_trails[track_id])
            for j in range(1, len(pts_trail)):
                alpha = j / len(pts_trail)
                trail_color = tuple(int(c * alpha) for c in bgr)
                cv2.line(annotated, pts_trail[j - 1], pts_trail[j],
                         trail_color, 2)

        # Bounding box
        x1, y1, x2, y2 = map(int, xyxy)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, thickness)

        # Label background + text
        text = label["text"]
        font_scale = 0.55
        font_thick = 2
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        label_y = max(y1 - th - 8, 0)
        cv2.rectangle(annotated,
                      (x1, label_y), (x1 + tw + 4, label_y + th + baseline + 4),
                      bgr, -1)
        cv2.putText(annotated, text,
                    (x1 + 2, label_y + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    COLOR["WHITE"], font_thick)

    # ── HUD panel (top-left) ──
    confirmed = len(tracker.confirmed_violators)
    suspects = len(tracker.suspect_violators - tracker.confirmed_violators)
    active = len(tracker.history)

    panel_lines = [
        (f"CONTRAFLOW DETECTIONS: {confirmed}", COLOR["RED"]),
        (f"Suspects: {suspects}", COLOR["ORANGE"]),
        (f"Tracked vehicles: {active}", COLOR["WHITE"]),
        ("GREEN=Normal  ORANGE=Suspect  RED=Violator", COLOR["YELLOW"]),
    ]
    panel_h = 30 * len(panel_lines) + 15
    cv2.rectangle(annotated, (8, 8), (520, 8 + panel_h), COLOR["BLACK"], -1)
    cv2.rectangle(annotated, (8, 8), (520, 8 + panel_h), COLOR["YELLOW"], 1)
    for idx, (line, col) in enumerate(panel_lines):
        cv2.putText(annotated, line,
                    (16, 35 + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    return annotated


def save_violation(frame: np.ndarray, track_id: int) -> None:
    """Save a screenshot when a vehicle is first confirmed as a violator."""
    if not SAVE_VIOLATIONS:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{OUTPUT_FOLDER}/violation_id{track_id}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"📸 Saved evidence: {filename}")
