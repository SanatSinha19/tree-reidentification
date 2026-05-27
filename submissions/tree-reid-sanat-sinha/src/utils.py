import os
import yaml
import cv2
import json
from datetime import datetime


def load_config(config_path="config/settings.yaml"):
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_image_path(image_path):
    """Check that the image file exists and is a supported format."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    ext = os.path.splitext(image_path)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        raise ValueError(f"Unsupported image format: {ext}")
    return True


def ensure_output_folder(folder_path):
    """Create output folder if it doesn't exist."""
    os.makedirs(folder_path, exist_ok=True)


def generate_output_filename(input_path, output_folder):
    """Generate a timestamped output filename."""
    basename = os.path.splitext(os.path.basename(input_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{basename}_detected_{timestamp}.jpg"
    return os.path.join(output_folder, filename)


def save_detection_report(detections, output_path, tree_count):
    """Save a JSON report alongside the output image."""
    report = {
        "total_trees_detected": tree_count,
        "timestamp": datetime.now().isoformat(),
        "detections": [
            {
                "id": i + 1,
                "confidence": round(float(d["confidence"]), 4),
                "bounding_box": {
                    "x1": int(d["box"][0]),
                    "y1": int(d["box"][1]),
                    "x2": int(d["box"][2]),
                    "y2": int(d["box"][3]),
                },
            }
            for i, d in enumerate(detections)
        ],
    }
    json_path = output_path.replace(".jpg", "_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {json_path}")
    return report


def print_summary(detections, image_path):
    """Print a clean detection summary to the terminal."""
    print("\n" + "=" * 50)
    print("  TREE DETECTION RESULTS")
    print("=" * 50)
    print(f"  Image      : {os.path.basename(image_path)}")
    print(f"  Trees found: {len(detections)}")
    print("-" * 50)
    for i, d in enumerate(detections):
        conf = round(float(d["confidence"]) * 100, 1)
        b = d["box"]
        print(f"  Tree {i+1:02d}  |  Confidence: {conf}%  |  Box: ({int(b[0])},{int(b[1])}) -> ({int(b[2])},{int(b[3])})")
    print("=" * 50 + "\n")
