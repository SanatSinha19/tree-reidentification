"""
Phase 3 entry point — cross-image tree re-identification.

Usage:
    # Two images
    python phase3_run.py --images img1.jpg img2.jpg

    # With mode overrides per image
    python phase3_run.py --images drone.png ground.jpg --modes drone ground

    # Three or more images
    python phase3_run.py --images img1.jpg img2.jpg img3.jpg

    # Custom threshold
    python phase3_run.py --images img1.jpg img2.jpg --threshold 0.75
"""

import argparse
import sys
from src.phase3_pipeline import Phase3Pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Tree ReID — Phase 3: Cross-Image Matching"
    )
    parser.add_argument(
        "--images", required=True, nargs="+",
        help="Paths to input images (2 or more)"
    )
    parser.add_argument(
        "--modes", nargs="+", default=None,
        choices=["auto", "drone", "ground"],
        help="Detection mode per image (optional, must match --images count)"
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Similarity threshold override (default from config: 0.80)"
    )
    parser.add_argument(
        "--config", default="config/settings.yaml"
    )
    args = parser.parse_args()

    if len(args.images) < 2:
        print("[Error] Please provide at least 2 images.")
        sys.exit(1)

    try:
        pipeline = Phase3Pipeline(config_path=args.config)

        # Allow CLI threshold override
        if args.threshold is not None:
            pipeline.threshold        = args.threshold
            pipeline.engine.threshold = args.threshold
            pipeline.engine.matcher.threshold = args.threshold
            print(f"[Config] Threshold overridden to: {args.threshold}")

        result = pipeline.run(
            image_paths    = args.images,
            mode_overrides = args.modes,
        )
        print(f"Visualization: {result['vis_path']}")
        print(f"Report       : {result['report_path']}")

    except FileNotFoundError as e:
        print(f"[Error] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[Error] {e}")
        raise


if __name__ == "__main__":
    main()