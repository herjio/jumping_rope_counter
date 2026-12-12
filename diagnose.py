"""
Diagnostic script — prints ankle Y values and keypoint confidences frame by frame.
Run this first to understand what the model actually sees in your video.
"""
import sys
import cv2
import numpy as np
from ultralytics import YOLO

KP_LEFT_ANKLE  = 15
KP_RIGHT_ANKLE = 16
KP_LEFT_KNEE   = 13
KP_RIGHT_KNEE  = 14
KP_LEFT_HIP    = 11
KP_RIGHT_HIP   = 12

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "/Users/habdirashid/Downloads/IMG_1642.MOV"
MODEL = "yolov8s-pose.pt"
DEVICE = "mps"
MAX_FRAMES = 300  # print first 300 frames then stop

model = YOLO(MODEL)
cap   = cv2.VideoCapture(VIDEO)
fps   = cap.get(cv2.CAP_PROP_FPS)
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

print(f"Video: {frame_w}x{frame_h} @ {fps:.1f}fps")
print(f"{'Frame':>6}  {'L-ankle-Y':>10} {'L-conf':>7}  {'R-ankle-Y':>10} {'R-conf':>7}  {'hip-Y':>8}")
print("-" * 65)

frame_idx = 0
while frame_idx < MAX_FRAMES:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, device=DEVICE, verbose=False, conf=0.3, classes=[0])

    la_y = la_c = ra_y = ra_c = hip_y = None

    if results and results[0].keypoints is not None:
        kps_data = results[0].keypoints.data
        if kps_data.shape[0] > 0:
            kps = kps_data[0].cpu().numpy()

            def kp(idx):
                return kps[idx][1] / frame_h, kps[idx][2] if len(kps[idx]) >= 3 else 1.0

            la_y, la_c = kp(KP_LEFT_ANKLE)
            ra_y, ra_c = kp(KP_RIGHT_ANKLE)
            lh_y, _    = kp(KP_LEFT_HIP)
            rh_y, _    = kp(KP_RIGHT_HIP)
            hip_y      = (lh_y + rh_y) / 2

    la_str  = f"{la_y:.4f}" if la_y  else "  None "
    la_cs   = f"{la_c:.2f}"  if la_c  else "  N/A"
    ra_str  = f"{ra_y:.4f}" if ra_y  else "  None "
    ra_cs   = f"{ra_c:.2f}"  if ra_c  else "  N/A"
    hip_str = f"{hip_y:.4f}" if hip_y else "  None "

    print(f"{frame_idx:>6}  {la_str:>10} {la_cs:>7}  {ra_str:>10} {ra_cs:>7}  {hip_str:>8}")
    frame_idx += 1

cap.release()
print("\nDone.")
