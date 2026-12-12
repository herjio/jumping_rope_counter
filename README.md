# Jumping Rope Counter

A computer vision tool that counts jump rope repetitions in real time using [YOLOv8 pose estimation](https://docs.ultralytics.com/tasks/pose/).

> **Status: Work in progress.** The counter works on existing video. Training a fine-tuned model on custom data is still in progress.

---

## How it works

The main script (`jump_rope_counter.py`) runs YOLOv8s-pose on each video frame and tracks the ankle keypoints. When the mean ankle Y position rises above a configurable threshold, the person is considered airborne. A complete up-and-down cycle increments the count by one.

iPhone videos filmed in portrait mode are stored rotated 90° — the script reads the display matrix from the file metadata via `ffprobe` and auto-corrects the rotation before inference.

---

## Project structure

```
jump_rope_counter.py   # Main script — run inference and count jumps
extract_frames.py      # Sample frames from a video into dataset/images/
auto_annotate.py       # Auto-label frames with YOLOv8 pose keypoints
review_annotations.py  # Visualise annotations to check quality
train.py               # Fine-tune yolov8s-pose on the annotated dataset
diagnose.py            # Debug helpers
dataset/               # Training data (not included in repo)
runs/                  # Training output (not included in repo)
```

---

## Requirements

- Python 3.9+
- [Ultralytics](https://github.com/ultralytics/ultralytics) (`pip install ultralytics`)
- OpenCV (`pip install opencv-python`)
- ffprobe (included with [ffmpeg](https://ffmpeg.org/download.html))

```bash
pip install ultralytics opencv-python pyyaml
```

---

## Usage

### Count jumps from a video

```bash
python3 jump_rope_counter.py --video path/to/video.mp4
```

| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset count |
| `space` | Pause / resume |

Three trackbars let you tune the detection thresholds live without restarting:

- **jump_thresh** — how far the ankle must rise above its baseline to register as airborne (default 0.08)
- **land_margin** — how close to baseline counts as landed (default 0.03)
- **min_gap** — minimum frames between counts to prevent double-counting (default 10)

### Train a custom model

1. Extract frames from your video:
   ```bash
   python3 extract_frames.py --video path/to/video.mp4
   ```

2. Auto-annotate the frames:
   ```bash
   python3 auto_annotate.py
   ```

3. Review and fix annotations visually:
   ```bash
   python3 review_annotations.py
   ```

4. Train:
   ```bash
   python3 train.py
   ```

5. Run the counter with the fine-tuned weights:
   ```bash
   python3 jump_rope_counter.py --video path/to/video.mp4 --model runs/pose/jump_rope/weights/best.pt
   ```

---

## Notes

- Tested on Apple Silicon (MPS). Pass `--device cpu` or `--device cuda` to change.
- The dataset (video frames and annotations) is excluded from this repo.
- Pre-trained weights (`yolov8n-pose.pt`, `yolov8s-pose.pt`) are downloaded automatically by Ultralytics on first run.
