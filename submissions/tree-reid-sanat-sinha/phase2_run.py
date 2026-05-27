"""
Phase 2 entry point.
Run: python phase2_run.py --image your_image.jpg
"""

import argparse
import sys
from src.phase2_pipeline import Phase2Pipeline


def main():
    parser = argparse.ArgumentParser(description="Tree ReID — Phase 2")
    parser.add_argument("--image",  required=True,
                        help="Path to input image")
    parser.add_argument("--mode",   default="auto",
                        choices=["auto", "drone", "ground"],
                        help="Detection mode")
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()

    try:
        pipeline = Phase2Pipeline(config_path=args.config, mode=args.mode)
        results  = pipeline.run(args.image)
        print(f"Done. {len(results)} tree(s) identified.")
    except FileNotFoundError as e:
        print(f"[Error] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[Error] {e}")
        raise


if __name__ == "__main__":
    main()