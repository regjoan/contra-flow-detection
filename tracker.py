import numpy as np
from collections import defaultdict, deque
from config import *


class ContraFlowTracker:
    """
    Tracks each vehicle's motion history and flags contra-flow violators.

    Key improvements over the original:
    - ONE-WAY logic: compares every vehicle against a single LEGAL_FLOW_VECTOR.
      No lane-divider split, no two-direction assumption.
    - Direction smoothing: averages cosine similarity over SMOOTH_WINDOWS
      consecutive FRAME_BUFFER windows to suppress noise.
    - Confirmation gate: a vehicle must trigger violation for
      VIOLATION_CONFIRM_FRAMES consecutive checks before being confirmed.
    - Separate `confirmed_violators` set so the UI can distinguish
      "under suspicion" vs "confirmed".
    """

    def __init__(self):
        # pos history: track_id → deque of np.array([cx, cy])
        self.history: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=FRAME_BUFFER * (SMOOTH_WINDOWS + 1))
        )
        # Rolling cosine scores for smoothing
        self.cos_history: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=SMOOTH_WINDOWS)
        )
        # Consecutive violation frame counter
        self.violation_streak: dict[int, int] = defaultdict(int)

        self.confirmed_violators: set[int] = set()  # confirmed; shown in red
        self.suspect_violators: set[int] = set()     # building up streak; shown in orange
        self.violation_count: int = 0

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def update(self, detections) -> tuple[list[dict], list[int]]:
        """
        Process one frame's detections.
        Returns:
            labels       – list of annotation dicts for each detection
            new_violators– list of track_ids confirmed as violators this frame
        """
        labels = []
        new_violators = []

        for xyxy, _, conf, class_id, track_id, data in detections:
            if track_id is None:
                continue

            cx = (xyxy[0] + xyxy[2]) / 2
            cy = (xyxy[1] + xyxy[3]) / 2
            self.history[track_id].append(np.array([cx, cy]))

            status = "NORMAL"
            display_color = "GREEN"

            hist = list(self.history[track_id])

            # Only evaluate when we have enough history for one full window
            if len(hist) >= FRAME_BUFFER:
                cos = self._compute_cosine(hist)

                if cos is not None:
                    self.cos_history[track_id].append(cos)

                    # Smooth: average recent cosine scores
                    avg_cos = float(np.mean(list(self.cos_history[track_id])))

                    if avg_cos < COSINE_THRESHOLD:
                        # Moving against legal flow
                        self.violation_streak[track_id] += 1
                        self.suspect_violators.add(track_id)
                        display_color = "ORANGE"
                        status = "SUSPECT"

                        if self.violation_streak[track_id] >= VIOLATION_CONFIRM_FRAMES:
                            display_color = "RED"
                            status = "VIOLATION"
                            if track_id not in self.confirmed_violators:
                                self.confirmed_violators.add(track_id)
                                self.violation_count += 1
                                new_violators.append(track_id)
                    else:
                        # Moving with legal flow (or stationary) – reset streak
                        self.violation_streak[track_id] = max(
                            0, self.violation_streak[track_id] - 1
                        )
                        if track_id not in self.confirmed_violators:
                            self.suspect_violators.discard(track_id)

            name = CLASS_NAMES.get(class_id, "Vehicle")
            labels.append({
                "text": f"ID:{track_id} {name} | {status}",
                "color": display_color,
                "track_id": track_id,
            })

        return labels, new_violators

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _compute_cosine(self, hist: list[np.ndarray]) -> float | None:
        """
        Compute cosine similarity between the vehicle's recent motion vector
        and LEGAL_FLOW_VECTOR.

        Motion vector = centroid_now − centroid_{FRAME_BUFFER frames ago}.
        Returns None if movement is below MIN_MOVEMENT (stationary / jitter).
        """
        current = hist[-1]
        past = hist[-FRAME_BUFFER]
        d = current - past

        magnitude = float(np.linalg.norm(d))
        if magnitude < MIN_MOVEMENT:
            return None  # Too little movement – skip

        d_norm = d / magnitude
        cos = float(np.dot(d_norm, LEGAL_FLOW_VECTOR))
        return cos
