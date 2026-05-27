"""
Tree Detection System — Phase 1
Run: python main.py --image images/your_photo.jpg
"""

import argparse
import sys

from src.detector import TreeDetector
from src.visualizer import DetectionVisualizer
from src.utils import (
    load_config,
    validate_image_path,
    ensure_output_folder,
    generate_output_filename,
    save_detection_report,
    print_summary,
)


def run_detection(image_path, config_path="config/settings.yaml", show=False, mode="auto"):
    """Full detection pipeline for a single image."""

    # 1. Load config
    config = load_config(config_path)

    # 2. Validate image
    validate_image_path(image_path)

    # 3. Prepare output folder
    ensure_output_folder(config["output"]["output_folder"])

    # 4. Load model and run detection
    detector = TreeDetector(config, mode=mode)          # ← mode passed in cleanly
    print(f"\n[Detection] Running on: {image_path}")
    detections = detector.detect(image_path)

    # 5. Draw bounding boxes
    visualizer = DetectionVisualizer(config)
    annotated_image = visualizer.draw(image_path, detections)

    # 6. Save output
    output_path = generate_output_filename(image_path, config["output"]["output_folder"])
    if config["output"]["save_image"]:
        visualizer.save(annotated_image, output_path)

    # 7. Save JSON report
    save_detection_report(detections, output_path, len(detections))

    # 8. Print terminal summary
    print_summary(detections, image_path)

    # 9. Optionally display
    if show:
        import cv2
        cv2.imshow("Tree Detection", annotated_image)
        print("Press any key to close the preview window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return len(detections), detections


def main():
    parser = argparse.ArgumentParser(description="Tree Detection System — Phase 1")
    parser.add_argument("--image",  required=True,  help="Path to input image")
    parser.add_argument("--config", default="config/settings.yaml", help="Config file path")
    parser.add_argument("--show",   action="store_true", help="Display output in a window")
    parser.add_argument("--mode",   default="auto",       # ← added here
                        choices=["auto", "drone", "ground"],
                        help="Detection mode: auto (default), drone, or ground")
    args = parser.parse_args()

    try:
        tree_count, _ = run_detection(
            args.image,
            args.config,
            args.show,
            args.mode,                                   # ← passed through here
        )
        print(f"Done. {tree_count} tree(s) detected.")
    except FileNotFoundError as e:
        print(f"[Error] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[Error] Unexpected error: {e}")
        raise


if __name__ == "__main__":
    main()