"""
Phase 4 Pipeline — video-based tree tracking + re-identification.

Connects VideoProcessor output to the same ReIDEngine
used in Phase 3 for images — unified re-ID across
both modalities.
"""

import os
import json
from datetime import datetime
from typing import List

from src.trackers        import get_tracker
from src.video_processor import VideoProcessor
from src.embedder        import TreeEmbedder
from src.reid_engine     import ReIDEngine
from src.matcher         import TreeEmbeddingRecord
from src.utils           import load_config


class Phase4Pipeline:
    """
    Full Phase 4 video tracking + re-ID pipeline.

    For each video:
    1. Track trees frame-by-frame (BoT-SORT or ByteTrack)
    2. Extract DINOv2 embeddings per track
    3. Compute canonical embedding per track (average across frames)
    4. Match canonical embeddings against existing image database
       using the same ReIDEngine from Phase 3
    5. Assign consistent global tree IDs
    """

    def __init__(self,
                 config_path  : str = "config/settings.yaml",
                 tracker_name : str = "botsort",
                 frame_skip   : int = 5,
                 mode         : str = "auto"):
        self.config        = load_config(config_path)
        self.output_folder = self.config["output"]["output_folder"]
        reid_cfg           = self.config.get("reid", {})
        self.threshold     = reid_cfg.get("similarity_threshold", 0.80)
        self.mode          = mode

        # Pick correct model based on mode
        drone_model  = os.path.join(
            self.config["model"]["path"], "tree_drone.pt"
        )
        ground_model = os.path.join(
            self.config["model"]["path"],
            self.config["model"]["name"]
        )

        if mode == "drone" and os.path.exists(drone_model):
            model_to_use = drone_model
            print(f"[Phase4] Mode: DRONE → using tree_drone.pt")
        elif mode == "ground":
            model_to_use = ground_model
            print(f"[Phase4] Mode: GROUND → using {self.config['model']['name']}")
        else:
            # Auto — prefer drone model if it exists
            if os.path.exists(drone_model):
                model_to_use = drone_model
                print(f"[Phase4] Mode: AUTO → found tree_drone.pt, using drone model")
            else:
                model_to_use = ground_model
                print(f"[Phase4] Mode: AUTO → using ground model")

        print(f"[Phase4] Model: {os.path.basename(model_to_use)}")

        # Components
        self.embedder  = TreeEmbedder()
        self.tracker   = get_tracker(
            tracker_name,
            model_path     = model_to_use,
            conf_threshold = self.config["detection"]["confidence_threshold"],
            iou_threshold  = self.config["detection"]["iou_threshold"],
            img_size       = self.config["detection"]["image_size"],
        )
        self.processor = VideoProcessor(
            tracker    = self.tracker,
            embedder   = self.embedder,
            frame_skip = frame_skip,
        )
        self.engine = ReIDEngine(similarity_threshold=self.threshold)

    def run(self, video_path: str, save_video: bool = True) -> dict:
        print(f"\n{'='*60}")
        print(f"  Phase 4 — Video Tree Tracking")
        print(f"  Video    : {os.path.basename(video_path)}")
        print(f"  Tracker  : {self.tracker.__class__.__name__}")
        print(f"  Mode     : {self.mode.upper()}")
        print(f"  Threshold: {self.threshold}")
        print(f"{'='*60}")

        # Step 1 — Track all trees across frames
        print("\n[1/4] Tracking trees across video frames...")
        track_history = self.processor.process(video_path)

        # Step 2 — Get canonical embedding per track
        print("\n[2/4] Computing canonical embeddings...")
        canonical = self.processor.get_canonical_embeddings(track_history)

        # Step 3 — Convert to TreeEmbeddingRecord for ReIDEngine
        print("\n[3/4] Running re-identification...")
        records = []
        for track_id, embedding in canonical.items():
            appearances = track_history[track_id]
            best        = max(appearances, key=lambda t: t.confidence)
            records.append(TreeEmbeddingRecord(
                local_id   = f"VIDEO_T{track_id:03d}",
                embedding  = embedding,
                image_idx  = 0,
                image_path = video_path,
                box        = best.box,
                confidence = best.confidence,
                source     = best.source,
            ))

        # Assign IDs using same ReIDEngine as Phase 3
        identified = self.engine.process(records)
        print(f"  Unique trees identified: "
              f"{len(set(r.tree_id for r in identified))}")

        # Step 4 — Save outputs
        print("\n[4/4] Saving outputs...")
        os.makedirs(self.output_folder, exist_ok=True)
        os.makedirs(os.path.join(self.output_folder, "videos"), exist_ok=True)

        if save_video:
            ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
            base    = os.path.splitext(os.path.basename(video_path))[0]
            out_vid = os.path.join(
                self.output_folder, "videos", f"{base}_tracked_{ts}.mp4"
            )
            self.processor.save_annotated_video(
                video_path, track_history, out_vid
            )
            print(f"  Video saved: {out_vid}")

        report = self._build_report(video_path, track_history, identified)
        ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
        rpath   = os.path.join(
            self.output_folder, f"phase4_report_{ts}.json"
        )
        with open(rpath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"  Report saved: {rpath}")

        self._print_summary(track_history, identified)
        return {
            "track_history" : track_history,
            "identified"    : identified,
            "report_path"   : rpath,
        }

    def _build_report(self, video_path, track_history, identified):
        return {
            "timestamp"    : datetime.now().isoformat(),
            "video"        : os.path.basename(video_path),
            "mode"         : self.mode,
            "total_tracks" : len(track_history),
            "unique_trees" : len(set(r.tree_id for r in identified)),
            "tracks"       : [
                {
                    "track_id"   : int(tid),
                    "frames_seen": len(apps),
                    "tree_id"    : next(
                        (r.tree_id for r in identified
                         if r.local_id == f"VIDEO_T{tid:03d}"), None
                    ),
                }
                for tid, apps in track_history.items()
            ],
        }

    def _print_summary(self, track_history, identified):
        print(f"\n{'='*60}")
        print(f"  PHASE 4 COMPLETE")
        print(f"  Total tracks : {len(track_history)}")
        print(f"  Unique trees : {len(set(r.tree_id for r in identified))}")
        for rec in identified:
            frames = len(track_history.get(
                int(rec.local_id.replace('VIDEO_T', '')), []
            ))
            print(f"  {rec.tree_id} | "
                  f"Track T-{rec.local_id.replace('VIDEO_T', '')} | "
                  f"Frames: {frames} | Conf: {rec.confidence:.3f}")
        print(f"{'='*60}\n")