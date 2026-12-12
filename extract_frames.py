"""
extract_frames.py
-----------------
Extracts frames from the jump rope video, applies rotation correction,
and saves them to dataset/images/.

Samples every N frames to get variety without redundancy.
At 60fps, every 6 frames = 10 frames/sec = ~270 frames from a 27s video.

Usage:
    python3 extract_frames.py --video /path/to/video.MOV
"""

import argparse
import subprocess
import json
import sys
from pathlib import Path

import cv2

def get_rotation_angle(video_path: str) -> int:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", video_path],
            capture_output=True, text=True, timeout=10
        )
        data = json.loads(result.stdout)
        for stream in data.get("streams", []):
            if stream.get("codec_type") != "video":
                continue
            for sd in stream.get("side_data_list", []):
                if sd.get("side_data_type") == "Display Matrix":
                    return int(-sd.get("rotation", 0)) % 360
    except Exception:
        pass
    return 0

def rotate_frame(frame, angle: int):
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video",    required=True)
    p.add_argument("--every",    type=int, default=6,
                   help="Sample every N frames (default 6 → ~10fps from 60fps video)")
    p.add_argument("--out_dir",  default="dataset/images")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rotation = get_rotation_angle(args.video)
    print(f"[INFO] Rotation correction: {rotation}°")

    cap   = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Video: {total} frames @ {fps:.1f}fps")

    saved = 0
    idx   = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % args.every == 0:
            frame = rotate_frame(frame, rotation)
            fname = out_dir / f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        idx += 1

    cap.release()
    print(f"[INFO] Saved {saved} frames to {out_dir}/")
    print(f"[INFO] Next step: run auto_annotate.py")

if __name__ == "__main__":
    main()
