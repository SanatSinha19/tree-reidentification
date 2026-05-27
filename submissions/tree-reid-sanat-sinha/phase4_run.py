"""
Phase 4 entry point — video tree tracking.

Usage:
    python phase4_run.py --video path/to/video.mp4
    python phase4_run.py --video drone.mp4 --mode drone
    python phase4_run.py --video ground.mp4 --mode ground
    python phase4_run.py --video drone.mp4 --tracker bytetrack
    python phase4_run.py --video plantation.mp4 --frame-skip 10
    python phase4_run.py --video video.mp4 --no-save-video
"""

import argparse
import sys
from src.phase4_pipeline import Phase4Pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Tree ReID — Phase 4: Video Tracking"
    )
    parser.add_argument("--video",      required=True,
                        help="Path to input video (.mp4, .avi, .mov)")
    parser.add_argument("--tracker",    default="botsort",
                        choices=["botsort", "bytetrack"],
                        help="Tracker to use (default: botsort)")
    parser.add_argument("--mode",       default="auto",
                        choices=["auto", "drone", "ground"],
                        help="Video type: auto, drone, or ground (default: auto)")
    parser.add_argument("--frame-skip", type=int, default=5,
                        help="Process every Nth frame (default: 5)")
    parser.add_argument("--threshold",  type=float, default=None,
                        help="Similarity threshold override")
    parser.add_argument("--no-save-video", action="store_true",
                        help="Skip saving annotated video output")
    parser.add_argument("--config",     default="config/settings.yaml")
    args = parser.parse_args()

    try:
        pipeline = Phase4Pipeline(
            config_path  = args.config,
            tracker_name = args.tracker,
            frame_skip   = args.frame_skip,
            mode         = args.mode,
        )

        if args.threshold:
            pipeline.threshold        = args.threshold
            pipeline.engine.threshold = args.threshold
            print(f"[Config] Threshold: {args.threshold}")

        result = pipeline.run(
            video_path = args.video,
            save_video = not args.no_save_video,
        )
        print(f"Report: {result['report_path']}")

    except FileNotFoundError as e:
        print(f"[Error] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[Error] {e}")
        raise


if __name__ == "__main__":
    main()