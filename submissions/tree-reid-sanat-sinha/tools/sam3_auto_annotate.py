"""
SAM 3 Auto-Annotator — generates labeled training data automatically.
Give it a folder of unlabeled tree images → get YOLO-format labels out.

Usage:
    python tools/sam3_auto_annotate.py --images path/to/images --output datasets/auto_labeled
"""

import os
import cv2
import json
import argparse
import numpy as np
from PIL import Image
from pathlib import Path


def load_sam3():
    """Load SAM 3 model from Hugging Face."""
    from transformers import AutoProcessor, AutoModelForObjectDetection
    import torch

    print("[SAM3] Loading facebook/sam3 from Hugging Face...")
    processor = AutoProcessor.from_pretrained("facebook/sam3")
    model     = AutoModelForObjectDetection.from_pretrained("facebook/sam3")
    model.eval()
    print("[SAM3] Model loaded.")
    return processor, model


def segment_trees(processor, model, image_path, text_prompt="tree"):
    """
    Run SAM 3 on one image with a text prompt.
    Returns list of bounding boxes in YOLO format.
    """
    import torch

    image  = Image.open(image_path).convert("RGB")
    w, h   = image.size

    # SAM 3 accepts open-vocabulary text prompts
    inputs = processor(
        images=image,
        text=[text_prompt],
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process to get bounding boxes
    results = processor.post_process_object_detection(
        outputs,
        threshold=0.25,
        target_sizes=[(h, w)]
    )[0]

    yolo_boxes = []
    for score, box in zip(results["scores"], results["boxes"]):
        x1, y1, x2, y2 = box.tolist()

        # Convert to YOLO format: class cx cy w h (normalised 0-1)
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        yolo_boxes.append({
            "box_yolo"  : [0, cx, cy, bw, bh],  # class 0 = tree
            "confidence": float(score),
            "box_pixel" : [int(x1), int(y1), int(x2), int(y2)],
        })

    return yolo_boxes, (w, h)


def save_yolo_label(boxes, label_path):
    """Save detections in YOLO label format."""
    with open(label_path, "w") as f:
        for det in boxes:
            cls, cx, cy, bw, bh = det["box_yolo"]
            f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def save_debug_image(image_path, boxes, output_path):
    """Save annotated image for visual verification."""
    img = cv2.imread(image_path)
    for det in boxes:
        x1, y1, x2, y2 = det["box_pixel"]
        conf = det["confidence"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 80), 2)
        cv2.putText(img, f"tree {conf:.2f}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 80), 1)
    cv2.imwrite(output_path, img)


def run(images_folder, output_folder, text_prompt="tree", save_debug=True):
    """
    Auto-annotate all images in a folder using SAM 3.
    """
    processor, model = load_sam3()

    images_out = os.path.join(output_folder, "images")
    labels_out = os.path.join(output_folder, "labels")
    debug_out  = os.path.join(output_folder, "debug")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(labels_out, exist_ok=True)
    if save_debug:
        os.makedirs(debug_out, exist_ok=True)

    image_files = [
        f for f in os.listdir(images_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"\n[SAM3] Processing {len(image_files)} images...")
    print(f"[SAM3] Text prompt: '{text_prompt}'")

    results_summary = []

    for i, fname in enumerate(image_files):
        image_path = os.path.join(images_folder, fname)
        stem       = Path(fname).stem

        try:
            boxes, (w, h) = segment_trees(
                processor, model, image_path, text_prompt
            )

            # Save YOLO label file
            label_path = os.path.join(labels_out, f"{stem}.txt")
            save_yolo_label(boxes, label_path)

            # Copy image to output
            import shutil
            shutil.copy(image_path, os.path.join(images_out, fname))

            # Save debug visualization
            if save_debug:
                debug_path = os.path.join(debug_out, fname)
                save_debug_image(image_path, boxes, debug_path)

            results_summary.append({
                "image": fname,
                "trees_found": len(boxes),
                "status": "ok"
            })
            print(f"  [{i+1}/{len(image_files)}] {fname} → {len(boxes)} trees")

        except Exception as e:
            print(f"  [{i+1}/{len(image_files)}] {fname} → ERROR: {e}")
            results_summary.append({
                "image": fname,
                "trees_found": 0,
                "status": f"error: {e}"
            })

    # Save summary report
    report_path = os.path.join(output_folder, "annotation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_images"   : len(image_files),
            "total_trees"    : sum(r["trees_found"] for r in results_summary),
            "text_prompt"    : text_prompt,
            "results"        : results_summary,
        }, f, indent=2)

    print(f"\n[SAM3] Done.")
    print(f"  Images processed : {len(image_files)}")
    print(f"  Total trees found: {sum(r['trees_found'] for r in results_summary)}")
    print(f"  Labels saved to  : {labels_out}")
    print(f"  Debug images at  : {debug_out}")
    print(f"  Report saved at  : {report_path}")
    print(f"\n  You can now use this data to retrain YOLOv8:")
    print(f"  python train.py --data {output_folder}/data.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM 3 Auto-Annotator for trees")
    parser.add_argument("--images",  required=True, help="Folder of unlabeled images")
    parser.add_argument("--output",  default="datasets/sam3_auto_labeled",
                        help="Output folder for labeled dataset")
    parser.add_argument("--prompt",  default="tree",
                        help="Text prompt for SAM 3 (default: 'tree')")
    parser.add_argument("--prompt-drone", default="tree crown",
                        help="Prompt for drone images (default: 'tree crown')")
    parser.add_argument("--no-debug", action="store_true",
                        help="Skip saving debug images")
    args = parser.parse_args()

    run(
        images_folder = args.images,
        output_folder = args.output,
        text_prompt   = args.prompt,
        save_debug    = not args.no_debug,
    )