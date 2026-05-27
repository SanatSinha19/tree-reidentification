"""
Fine-tune YOLOv8 on tree detection dataset.
Run: python train.py
"""

import os
import shutil
from ultralytics import YOLO


DATA_YAML  = "datasets/tree-drone/data.yaml"
EPOCHS     = 50
IMG_SIZE   = 640
MODEL_SIZE = "n"          # n=nano (fastest on CPU), s=small (better accuracy)
OUTPUT_DIR = "models/training"
FINAL_DEST = "models/tree_ground.pt"


def train():
    print("=" * 55)
    print("  Tree Detection — Fine-tuning YOLOv8")
    print("=" * 55)
    print(f"  Dataset : {DATA_YAML}")
    print(f"  Model   : YOLOv8{MODEL_SIZE}")
    print(f"  Epochs  : {EPOCHS}")
    print(f"  Device  : CPU")
    print(f"  Est time: 2-4 hours on CPU")
    print("=" * 55 + "\n")

    # Verify dataset exists
    if not os.path.exists(DATA_YAML):
        print(f"[Error] data.yaml not found at: {DATA_YAML}")
        print("  Make sure you extracted the dataset to datasets/tree-detection/")
        return

    # Load pretrained YOLOv8 base weights
    model = YOLO(f"yolov8{MODEL_SIZE}.pt")

    # Train
    results = model.train(
        data      = DATA_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        device    = "cpu",
        batch     = 4,           # small batch size for CPU RAM
        workers   = 2,
        patience  = 15,          # early stop if no improvement for 15 epochs
        save      = True,
        project   = OUTPUT_DIR,
        name      = "tree_detector",
        exist_ok  = True,
        verbose   = True,

        # Augmentation — critical for season/lighting invariance
        hsv_h     = 0.015,       # hue shift  → color variation
        hsv_s     = 0.7,         # saturation → dry vs lush season
        hsv_v     = 0.4,         # brightness → overcast vs sunny
        fliplr    = 0.5,         # horizontal flip
        flipud    = 0.0,         # no vertical flip for ground images
        degrees   = 5.0,         # slight rotation
        translate = 0.1,         # slight shift
        scale     = 0.5,         # zoom in/out → near/far trees
        mosaic    = 1.0,         # mosaic 4 images → handles occlusion
        mixup     = 0.1,         # mix two images → robustness
    )

    # Copy best weights to models/ folder
    best_src = os.path.join(OUTPUT_DIR, "tree_detector", "weights", "best.pt")
    if os.path.exists(best_src):
        shutil.copy(best_src, FINAL_DEST)
        print(f"\n{'='*55}")
        print(f"  Training complete!")
        print(f"  Best weights → {FINAL_DEST}")
        print(f"{'='*55}")
    else:
        print(f"\n[Warning] best.pt not found at expected path.")
        print(f"  Check: {OUTPUT_DIR}/tree_detector/weights/")

    # Print final metrics
    print("\n  Final metrics:")
    metrics = results.results_dict
    print(f"  mAP50       : {metrics.get('metrics/mAP50(B)',    'N/A')}")
    print(f"  mAP50-95    : {metrics.get('metrics/mAP50-95(B)', 'N/A')}")
    print(f"  Precision   : {metrics.get('metrics/precision(B)','N/A')}")
    print(f"  Recall      : {metrics.get('metrics/recall(B)',   'N/A')}")

    return results


if __name__ == "__main__":
    train()