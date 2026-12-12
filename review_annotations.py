"""
review_annotations.py
---------------------
Displays each image with its auto-generated keypoint annotations overlaid
so you can visually check quality before training.

Controls:
    d / right arrow  — next image
    a / left arrow   — previous image
    f                — flag this image as needing re-annotation (saves to flagged.txt)
    q                — quit

Usage:
    python3 review_annotations.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_DIR  = Path("dataset/images")
LABEL_DIR  = Path("dataset/labels")
FLAGGED_FILE = Path("dataset/flagged.txt")

# COCO 17-keypoint skeleton connections for drawing
SKELETON = [
    (0,1),(0,2),(1,3),(2,4),          # face
    (5,6),(5,7),(7,9),(6,8),(8,10),   # arms
    (5,11),(6,12),(11,12),            # torso
    (11,13),(13,15),(12,14),(14,16),  # legs
]

KP_NAMES = [
    "nose","L-eye","R-eye","L-ear","R-ear",
    "L-shoulder","R-shoulder","L-elbow","R-elbow","L-wrist","R-wrist",
    "L-hip","R-hip","L-knee","R-knee","L-ankle","R-ankle"
]

def load_label(label_path: Path, img_w: int, img_h: int):
    """Parse YOLO pose label → list of (bbox, keypoints)."""
    if not label_path.exists() or label_path.stat().st_size == 0:
        return []
    persons = []
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = int((cx - bw/2) * img_w)
        y1 = int((cy - bh/2) * img_h)
        x2 = int((cx + bw/2) * img_w)
        y2 = int((cy + bh/2) * img_h)
        bbox = (x1, y1, x2, y2)

        kps = []
        kp_data = parts[5:]
        for i in range(0, len(kp_data), 3):
            if i + 2 < len(kp_data):
                kx = int(float(kp_data[i])   * img_w)
                ky = int(float(kp_data[i+1]) * img_h)
                kv = int(kp_data[i+2])
                kps.append((kx, ky, kv))
        persons.append((bbox, kps))
    return persons

def draw_annotations(img, persons):
    out = img.copy()
    for bbox, kps in persons:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw skeleton
        for a, b in SKELETON:
            if a < len(kps) and b < len(kps):
                ax, ay, av = kps[a]
                bx, by, bv = kps[b]
                if av > 0 and bv > 0:
                    cv2.line(out, (ax, ay), (bx, by), (200, 200, 0), 2)

        # Draw keypoints
        for i, (kx, ky, kv) in enumerate(kps):
            if kv == 0:
                continue
            color = (0, 255, 0) if kv == 2 else (0, 165, 255)
            cv2.circle(out, (kx, ky), 5, color, -1)
            # Label ankles prominently
            if i in (15, 16):
                cv2.circle(out, (kx, ky), 10, (0, 0, 255), 2)
                cv2.putText(out, KP_NAMES[i], (kx + 8, ky),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out

def main():
    images = sorted(IMAGE_DIR.glob("*.jpg")) + sorted(IMAGE_DIR.glob("*.png"))
    if not images:
        sys.exit(f"[ERROR] No images in {IMAGE_DIR}")

    flagged = set()
    if FLAGGED_FILE.exists():
        flagged = set(FLAGGED_FILE.read_text().splitlines())

    print(f"[INFO] {len(images)} images to review")
    print("[INFO] d=next  a=prev  f=flag  q=quit")

    cv2.namedWindow("Review", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Review", 540, 960)

    idx = 0
    while True:
        img_path   = images[idx]
        label_path = LABEL_DIR / (img_path.stem + ".txt")

        img      = cv2.imread(str(img_path))
        h, w     = img.shape[:2]
        persons  = load_label(label_path, w, h)
        annotated = draw_annotations(img, persons)

        is_flagged = str(img_path.name) in flagged
        status = "FLAGGED" if is_flagged else "ok"
        color  = (0, 0, 255) if is_flagged else (0, 200, 0)

        cv2.putText(annotated, f"{idx+1}/{len(images)}  {img_path.name}  [{status}]",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(annotated, f"persons: {len(persons)}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Review", annotated)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key in (ord('d'), 83):   # d or right arrow
            idx = min(idx + 1, len(images) - 1)
        elif key in (ord('a'), 81):   # a or left arrow
            idx = max(idx - 1, 0)
        elif key == ord('f'):
            name = str(img_path.name)
            if name in flagged:
                flagged.discard(name)
                print(f"[INFO] Unflagged: {name}")
            else:
                flagged.add(name)
                print(f"[INFO] Flagged:   {name}")
            FLAGGED_FILE.write_text("\n".join(sorted(flagged)))

    cv2.destroyAllWindows()
    print(f"\n[INFO] {len(flagged)} images flagged for re-annotation → {FLAGGED_FILE}")

if __name__ == "__main__":
    main()
