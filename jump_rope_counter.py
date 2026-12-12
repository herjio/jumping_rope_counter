"""
Jump Rope Counter
-----------------
Uses YOLOv8s-pose to count jump rope repetitions from a video file.

iPhone videos filmed in portrait mode are stored rotated 90° — this script
reads the display matrix from the file and auto-corrects the rotation before
running inference, so keypoints are always in the correct orientation.

The jump signal is the mean ankle Y position (normalised 0=top, 1=bottom).
When the person jumps, ankles rise (Y decreases). A state machine counts each
complete up-and-down cycle as one jump.

Usage:
    python3 jump_rope_counter.py --video path/to/video.mp4

Controls:
    q      — quit
    r      — reset count
    space  — pause / resume
"""

import argparse
import collections
import subprocess
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# COCO keypoint indices
# ---------------------------------------------------------------------------
KP_LEFT_ANKLE  = 15
KP_RIGHT_ANKLE = 16

# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
MIN_KP_CONF    = 0.25   # minimum keypoint confidence to accept
PERSON_CONF    = 0.4    # minimum person detection confidence
SMOOTH_WIN     = 5      # moving-average window in frames
BASELINE_FRAMES = 20    # grounded frames before baseline is considered stable

# Ankle must rise this far above its own baseline to count as airborne.
# From the data: standing ~0.83, peak jump ~0.63 → rise of ~0.18.
# Using 0.08 gives plenty of headroom to catch the jump without false triggers.
JUMP_THRESHOLD = 0.08
LAND_MARGIN    = 0.03   # how close to baseline counts as "landed"


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def get_rotation_angle(video_path: str) -> int:
    """
    Read the display matrix rotation from video metadata via ffprobe.
    Returns the clockwise rotation in degrees needed to correct the frame.
    Returns 0 if ffprobe is unavailable or no rotation is found.
    """
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", video_path],
            capture_output=True, text=True, timeout=10
        )
        data = json.loads(result.stdout)
        for stream in data.get("streams", []):
            if stream.get("codec_type") != "video":
                continue
            for sd in stream.get("side_data_list", []):
                if sd.get("side_data_type") == "Display Matrix":
                    rot = sd.get("rotation", 0)
                    # rot is the CCW angle stored; we need CW correction
                    return int(-rot) % 360
    except Exception:
        pass
    return 0


def rotate_frame(frame, angle: int):
    """Rotate frame by angle degrees clockwise."""
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


# ---------------------------------------------------------------------------
# Signal extraction
# ---------------------------------------------------------------------------

def get_ankle_ys(kps, frame_h: int):
    """Return (left_y, right_y) normalised, either may be None."""
    result = {}
    for idx in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE):
        kp   = kps[idx]
        conf = float(kp[2]) if len(kp) >= 3 else 1.0
        if conf >= MIN_KP_CONF:
            result[idx] = float(kp[1]) / frame_h
    return result.get(KP_LEFT_ANKLE), result.get(KP_RIGHT_ANKLE)


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def moving_avg(buf: collections.deque, window: int) -> float:
    vals = list(buf)[-window:]
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Per-ankle state machine
# ---------------------------------------------------------------------------

class AnkleTracker:
    """
    Tracks one ankle's state independently.
    Reports whether this ankle is currently airborne.
    """
    GROUNDED = "grounded"
    AIRBORNE = "airborne"

    def __init__(self, name: str):
        self.name        = name
        self.history:    collections.deque = collections.deque(maxlen=90)
        self.ground_buf: collections.deque = collections.deque(maxlen=BASELINE_FRAMES)
        self.state     = self.GROUNDED
        self.baseline: Optional[float] = None

    def update(self, y: float):
        self.history.append(y)
        if len(self.history) < SMOOTH_WIN:
            return

        smoothed = moving_avg(self.history, SMOOTH_WIN)

        if self.state == self.GROUNDED:
            self.ground_buf.append(smoothed)
            if len(self.ground_buf) >= 5:
                self.baseline = float(np.mean(self.ground_buf))
            if self.baseline is not None and (self.baseline - smoothed) > JUMP_THRESHOLD:
                self.state = self.AIRBORNE
                self.ground_buf.clear()

        elif self.state == self.AIRBORNE:
            if self.baseline is not None and (self.baseline - smoothed) <= LAND_MARGIN:
                self.state = self.GROUNDED
                self.ground_buf.clear()
                self.ground_buf.append(smoothed)
                self.baseline = smoothed

    @property
    def is_airborne(self) -> bool:
        return self.state == self.AIRBORNE

    def reset(self):
        self.history.clear()
        self.ground_buf.clear()
        self.state    = self.GROUNDED
        self.baseline = None


class JumpCounter:
    """
    Counts jumps by watching whether EITHER ankle is airborne.

    Rules:
    - A jump starts when at least one ankle goes airborne.
    - A jump is counted (+1) when ALL airborne ankles have landed.
    - For two-legged jumps both ankles go up and both must come back down
      before the count increments — still scores one jump.
    - For single-leg jumps the one active ankle going up and coming back
      down scores one jump.
    - MIN_FRAMES_BETWEEN prevents double-counting within the same jump cycle.
    """
    MIN_FRAMES_BETWEEN = 10  # ~0.17s at 60fps

    def __init__(self):
        self.left  = AnkleTracker("L")
        self.right = AnkleTracker("R")
        self.count = 0
        self._was_airborne     = False
        self._last_count_frame = -self.MIN_FRAMES_BETWEEN
        self._frame            = 0

    def update(self, left_y: Optional[float], right_y: Optional[float]):
        self._frame += 1

        if left_y  is not None:
            self.left.update(left_y)
        if right_y is not None:
            self.right.update(right_y)

        # Either ankle up = system is airborne
        currently_airborne = self.left.is_airborne or self.right.is_airborne

        if currently_airborne:
            self._was_airborne = True
        elif self._was_airborne:
            # Just landed — count it
            if (self._frame - self._last_count_frame) >= self.MIN_FRAMES_BETWEEN:
                self.count += 1
                self._last_count_frame = self._frame
            self._was_airborne = False

    @property
    def state(self) -> str:
        return "airborne" if (self.left.is_airborne or self.right.is_airborne) else "grounded"

    @property
    def baseline(self) -> Optional[float]:
        return self.left.baseline or self.right.baseline

    def reset(self):
        self.left.reset()
        self.right.reset()
        self.count             = 0
        self._was_airborne     = False
        self._frame            = 0
        self._last_count_frame = -self.MIN_FRAMES_BETWEEN


# ---------------------------------------------------------------------------
# Display overlay
# ---------------------------------------------------------------------------

def draw_overlay(frame, count: int, state: str,
                 left_base: Optional[float], right_base: Optional[float],
                 left_y: Optional[float],   right_y: Optional[float],
                 paused: bool, person_found: bool,
                 threshold: float, graph_buf_l: list, graph_buf_r: list):
    h, w = frame.shape[:2]

    # Top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Jump count
    cv2.putText(frame, f"Jumps: {count}", (20, 58),
                cv2.FONT_HERSHEY_DUPLEX, 1.8, (50, 255, 50), 2, cv2.LINE_AA)

    # State
    state_col = (0, 200, 255) if state == "airborne" else (180, 180, 180)
    cv2.putText(frame, state.upper(), (w - 210, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_col, 2, cv2.LINE_AA)

    # Baseline lines and current ankle dots
    for base, cur, color in [
        (left_base,  left_y,  (100, 220, 100)),   # green  = left
        (right_base, right_y, (100, 100, 255)),    # blue   = right
    ]:
        if base is not None:
            by = int(base * h)
            cv2.line(frame, (0, by), (w, by), color, 1)
            # threshold line (dashed effect via rectangles)
            ty = int((base - threshold) * h)
            for x in range(0, w, 20):
                cv2.line(frame, (x, ty), (min(x+10, w), ty), color, 1)
        if cur is not None:
            cy = int(cur * h)
            cv2.circle(frame, (w // 2, cy), 8, color, -1)

    # Mini ankle-Y graph (bottom strip)
    gh = 80          # graph height in pixels
    gw = w
    gy = h - gh - 30
    cv2.rectangle(frame, (0, gy), (gw, gy + gh), (30, 30, 30), -1)
    for buf, color in [(graph_buf_l, (100, 220, 100)), (graph_buf_r, (100, 100, 255))]:
        if len(buf) < 2:
            continue
        pts = []
        for i, v in enumerate(buf):
            px = int(i * gw / len(buf))
            # Map y value 0.5–1.0 into graph strip (inverted: low Y = high on graph)
            py = gy + gh - int((1.0 - v) * gh * 2)
            py = max(gy, min(gy + gh, py))
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(frame, pts[i-1], pts[i], color, 1)

    # Debug text
    parts = []
    if left_y  is not None and left_base  is not None:
        parts.append(f"L rise:{left_base - left_y:.3f}")
    if right_y is not None and right_base is not None:
        parts.append(f"R rise:{right_base - right_y:.3f}")
    if parts:
        cv2.putText(frame, "  ".join(parts), (10, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 100), 1, cv2.LINE_AA)

    if not person_found:
        cv2.putText(frame, "NO PERSON", (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 60, 255), 2, cv2.LINE_AA)
    if paused:
        cv2.putText(frame, "PAUSED", (w // 2 - 80, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 180, 255), 3, cv2.LINE_AA)

    cv2.putText(frame, "q:quit  r:reset  space:pause",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (140, 140, 140), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",  required=True)
    p.add_argument("--model",  default="yolov8s-pose.pt")
    p.add_argument("--device", default="mps")
    return p.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"[ERROR] Video not found: {video_path}")

    rotation = get_rotation_angle(str(video_path))
    print(f"[INFO] Rotation correction: {rotation}°")

    print(f"[INFO] Loading model: {args.model}  device: {args.device}")
    model = YOLO(args.model)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open: {video_path}")

    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_h = raw_w if rotation in (90, 270) else raw_h

    counter       = JumpCounter()
    paused        = False
    display_frame = None
    left_y:  Optional[float] = None
    right_y: Optional[float] = None

    # Rolling graph buffers (last 120 readings)
    graph_l: collections.deque = collections.deque(maxlen=120)
    graph_r: collections.deque = collections.deque(maxlen=120)

    WIN = "Jump Rope Counter"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 540, 960)

    # Trackbars — values are stored as integers (×1000) then divided back
    # jump_thresh: how far ankle must rise above baseline (default 80 = 0.080)
    # land_margin: how close to baseline counts as landed   (default 30 = 0.030)
    # min_gap:     minimum frames between counts            (default 10)
    cv2.createTrackbar("jump_thresh x1000", WIN, 80,  300, lambda v: None)
    cv2.createTrackbar("land_margin x1000", WIN, 30,  150, lambda v: None)
    cv2.createTrackbar("min_gap frames",    WIN, 10,   60, lambda v: None)

    print("[INFO] Trackbars: jump_thresh, land_margin, min_gap")
    print("[INFO] q=quit  r=reset  space=pause")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video.")
                break

            frame = rotate_frame(frame, rotation)

            # Read trackbar values and apply live
            thresh  = cv2.getTrackbarPos("jump_thresh x1000", WIN) / 1000.0
            margin  = cv2.getTrackbarPos("land_margin x1000", WIN) / 1000.0
            min_gap = cv2.getTrackbarPos("min_gap frames",    WIN)

            # Push updated params into the trackers each frame
            global JUMP_THRESHOLD, LAND_MARGIN
            JUMP_THRESHOLD = thresh
            LAND_MARGIN    = margin
            counter.MIN_FRAMES_BETWEEN = max(1, min_gap)

            results = model(frame, device=args.device, verbose=False,
                            conf=PERSON_CONF, classes=[0])

            person_found = False
            left_y = right_y = None

            if results and results[0].keypoints is not None:
                kps_data = results[0].keypoints.data
                if kps_data.shape[0] > 0:
                    person_found    = True
                    kps             = kps_data[0].cpu().numpy()
                    left_y, right_y = get_ankle_ys(kps, frame_h)
                    counter.update(left_y, right_y)
                    if left_y  is not None: graph_l.append(left_y)
                    if right_y is not None: graph_r.append(right_y)

            display_frame = results[0].plot() if results else frame
            draw_overlay(display_frame, counter.count, counter.state,
                         counter.left.baseline,  counter.right.baseline,
                         left_y, right_y, paused, person_found,
                         thresh, list(graph_l), list(graph_r))
        else:
            if display_frame is not None:
                thresh = cv2.getTrackbarPos("jump_thresh x1000", WIN) / 1000.0
                draw_overlay(display_frame, counter.count, counter.state,
                             counter.left.baseline, counter.right.baseline,
                             left_y, right_y, paused, True,
                             thresh, list(graph_l), list(graph_r))

        if display_frame is not None:
            cv2.imshow(WIN, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            counter.reset()
            left_y = right_y = None
            graph_l.clear(); graph_r.clear()
            print("[INFO] Reset.")
        elif key == ord(" "):
            paused = not paused
            print(f"[INFO] {'Paused' if paused else 'Resumed'}")

    cap.release()
    cv2.destroyAllWindows()
    final_thresh = cv2.getTrackbarPos("jump_thresh x1000", WIN) / 1000.0 if display_frame is not None else JUMP_THRESHOLD
    print(f"[RESULT] Final jump count : {counter.count}")
    print(f"[RESULT] jump_thresh used : {JUMP_THRESHOLD:.3f}")
    print(f"[RESULT] land_margin used : {LAND_MARGIN:.3f}")
    print(f"[RESULT] min_gap used     : {counter.MIN_FRAMES_BETWEEN}")


if __name__ == "__main__":
    main()
