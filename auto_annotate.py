"""
auto_annotate.py
----------------
Runs yolov8s-pose on every image in dataset/images/ and writes YOLO-format
keypoint labels to dataset/labels/.

YOLO pose label format (one line per person):
    class cx cy w h  kp1x kp1y kp1v  kp2x kp2y kp2v  ... kp17x kp17y kp17v

All values normalised 0–1 relative to image width/height.
kpNv = visibility: 0=not labeled, 1=labeled but occluded, 2=labeled visible

After this runs, open dataset/images/ in a labeling tool to fix bad annotations.
Recommended free tool: https://github.com/ultralytics/labelImg  or  CVAT online.

Usage:
    python3 auto_annotate.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_DIR = Path("dataset/images")
LABEL_DIR = Path("dataset/labels")
MODEL     = "yolov8s-pose.pt"
DEVICE    = "mps"
CONF      = 0.3

def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(IMAGE_DIR.glob("*.jpg")) + sorted(IMAGE_DIR.glob("*.png"))
    if not images:
        sys.exit(f"[ERROR] No images found in {IMAGE_DIR}")

    print(f"[INFO] Loading {MODEL}...")
    model = YOLO(MODEL)
    print(f"[INFO] Annotating {len(images)} images...")

    skipped = 0
    for img_path in images:
        img  = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        results = model(img, device=DEVICE, verbose=False, conf=CONF, classes=[0])

        label_path = LABEL_DIR / (img_path.stem + ".txt")

        if not results or results[0].keypoints is None or results[0].keypoints.data.shape[0] == 0:
            # Write empty label (no person detected)
            label_path.write_text("")
            skipped += 1
            continue

        lines = []
        boxes  = results[0].boxes.xyxy.cpu().numpy()
        confs  = results[0].boxes.conf.cpu().numpy()
        kps    = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)

        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h

            kp_parts = []
            for kp in kps[i]:       # 17 keypoints, each [x, y, conf]
                kpx = float(kp[0]) / w
                kpy = float(kp[1]) / h
                kpv = 2 if float(kp[2]) > 0.5 else (1 if float(kp[2]) > 0.1 else 0)
                kp_parts.append(f"{kpx:.6f} {kpy:.6f} {kpv}")

            line = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} " + " ".join(kp_parts)
            lines.append(line)

        label_path.write_text("\n".join(lines) + "\n")

    print(f"[INFO] Done. {len(images) - skipped} annotated, {skipped} empty.")
    print(f"[INFO] Labels written to {LABEL_DIR}/")
    print()
    print("Next steps:")
    print("  1. Review annotations visually:  python3 review_annotations.py")
    print("  2. Fix bad ones in a label tool (see README for options)")
    print("  3. Run training:                  python3 train.py")

if __name__ == "__main__":
    main()
