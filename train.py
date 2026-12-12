"""
train.py
--------
Fine-tunes yolov8s-pose.pt on your annotated jump rope frames.

Splits dataset/images + dataset/labels into 80% train / 20% val automatically,
writes the YOLO dataset.yaml, then runs training.

On Apple Silicon (MPS) expect ~2–5 min/epoch for ~250 images.
20 epochs is usually enough for fine-tuning a pre-trained model.

Usage:
    python3 train.py
    python3 train.py --epochs 30 --imgsz 640
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

IMAGE_DIR = Path("dataset/images")
LABEL_DIR = Path("dataset/labels")
TRAIN_DIR = Path("dataset/train")
VAL_DIR   = Path("dataset/val")
YAML_PATH = Path("dataset/dataset.yaml")


def split_dataset(val_ratio: float = 0.2, seed: int = 42):
    images = sorted(IMAGE_DIR.glob("*.jpg")) + sorted(IMAGE_DIR.glob("*.png"))
    if not images:
        sys.exit(f"[ERROR] No images in {IMAGE_DIR}")

    # Only keep images that have a non-empty label
    labeled = []
    for img in images:
        lbl = LABEL_DIR / (img.stem + ".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            labeled.append(img)

    if len(labeled) < 10:
        sys.exit(f"[ERROR] Only {len(labeled)} labeled images — need at least 10.")

    random.seed(seed)
    random.shuffle(labeled)
    split_at  = int(len(labeled) * (1 - val_ratio))
    train_imgs = labeled[:split_at]
    val_imgs   = labeled[split_at:]

    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        (Path("dataset") / split / "images").mkdir(parents=True, exist_ok=True)
        (Path("dataset") / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy(img, Path("dataset") / split / "images" / img.name)
            lbl = LABEL_DIR / (img.stem + ".txt")
            shutil.copy(lbl, Path("dataset") / split / "labels" / lbl.name)

    print(f"[INFO] Split: {len(train_imgs)} train / {len(val_imgs)} val")
    return len(train_imgs), len(val_imgs)


def write_yaml():
    data = {
        "path": str(Path("dataset").resolve()),
        "train": "train/images",
        "val":   "val/images",
        "nc":    1,
        "names": ["person"],
        "kpt_shape": [17, 3],   # 17 keypoints, (x, y, visibility)
        "flip_idx": [           # left-right flip pairs for augmentation
            0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15
        ],
    }
    YAML_PATH.write_text(yaml.dump(data, default_flow_style=False))
    print(f"[INFO] Dataset YAML written to {YAML_PATH}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",  type=int,   default=20)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--batch",   type=int,   default=4,
                   help="Batch size — lower if you run out of memory")
    p.add_argument("--model",   default="yolov8s-pose.pt",
                   help="Base weights to fine-tune from")
    p.add_argument("--device",  default="mps")
    args = p.parse_args()

    n_train, n_val = split_dataset()
    write_yaml()

    print(f"\n[INFO] Fine-tuning {args.model} for {args.epochs} epochs")
    print(f"[INFO] imgsz={args.imgsz}  batch={args.batch}  device={args.device}\n")

    model = YOLO(args.model)
    results = model.train(
        data      = str(YAML_PATH),
        epochs    = args.epochs,
        imgsz     = args.imgsz,
        batch     = args.batch,
        device    = args.device,
        project   = str(Path("runs/pose").resolve()),
        name      = "jump_rope",
        exist_ok  = True,
        patience  = 10,          # early stop if no improvement for 10 epochs
        # Augmentation — conservative since it's a pose task
        degrees   = 5,           # small rotation
        translate = 0.05,
        scale     = 0.3,
        fliplr    = 0.5,
        mosaic    = 0.0,         # off — mosaic breaks pose context
        mixup     = 0.0,
    )

    best = Path("runs/pose/jump_rope/weights/best.pt")
    print(f"\n[INFO] Training complete.")
    print(f"[INFO] Best weights: {best}")
    print(f"\nTo use the fine-tuned model, run:")
    print(f"  python3 jump_rope_counter.py --video YOUR_VIDEO --model {best}")

if __name__ == "__main__":
    main()
