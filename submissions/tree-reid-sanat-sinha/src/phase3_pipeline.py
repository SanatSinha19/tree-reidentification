"""
Phase 3 Pipeline — full cross-image tree re-identification.
"""

import json
import os
from datetime import datetime
from typing import List

from src.multi_image       import MultiImageProcessor
from src.reid_engine       import ReIDEngine
from src.phase3_visualizer import save_sidebyside
from src.utils             import load_config


class Phase3Pipeline:
    """
    Full Phase 3 orchestrator.
    Detects, embeds, matches, and counts unique trees
    across multiple images.
    """

    def __init__(self, config_path="config/settings.yaml"):
        self.config        = load_config(config_path)
        reid_cfg           = self.config.get("reid", {})
        self.threshold     = reid_cfg.get("similarity_threshold", 0.80)
        self.top_k         = reid_cfg.get("top_k_matches", 3)
        self.output_folder = self.config["output"]["output_folder"]

        self.processor = MultiImageProcessor(config_path)
        self.engine    = ReIDEngine(
            similarity_threshold=self.threshold,
            top_k=self.top_k
        )

    def run(
        self,
        image_paths   : List[str],
        mode_overrides: List[str] = None
    ) -> dict:
        print(f"\n{'='*60}")
        print(f"  Phase 3 — Cross-Image Tree Re-Identification")
        print(f"  Images    : {len(image_paths)}")
        print(f"  Threshold : {self.threshold}")
        print(f"{'='*60}")

        # Step 1 — Detect + embed all trees in all images
        print("\n[1/4] Detecting and embedding trees in all images...")
        all_records, paths = self.processor.process_all(
            image_paths, mode_overrides
        )

        # Step 2 — Re-ID: assign consistent IDs across images
        print("\n[2/4] Running cross-image re-identification...")
        all_records, summary = self.engine.process_multiple_images(all_records)

        # Step 3 — Pairwise match report for visualization
        print("\n[3/4] Generating match report...")
        matches = []
        if len(all_records) >= 2:
            matches = self.engine.pairwise_report(
                all_records[0], all_records[1]
            )
            matched   = [m for m in matches if m.is_same_tree]
            unmatched = [m for m in matches if not m.is_same_tree]
            print(f"  Matched pairs   : {len(matched)}")
            print(f"  Unmatched pairs : {len(unmatched)}")

        # Step 4 — Save visualization + report
        print("\n[4/4] Saving outputs...")
        vis_path = save_sidebyside(
            image_paths   = paths,
            all_records   = all_records,
            matches       = matches,
            summary       = summary,
            output_folder = self.output_folder,
        )

        report = self._build_report(paths, all_records, matches, summary)
        ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(
            self.output_folder, f"phase3_report_{ts}.json"
        )
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Report] Saved: {report_path}")

        # Final summary
        self._print_summary(summary, matches)

        return {
            "summary"     : summary,
            "all_records" : all_records,
            "matches"     : matches,
            "vis_path"    : vis_path,
            "report_path" : report_path,
        }

    def _build_report(self, paths, all_records, matches, summary):
        report = {
            "timestamp"           : datetime.now().isoformat(),
            "images_processed"    : [os.path.basename(p) for p in paths],
            "total_detections"    : int(summary["total_detections"]),
            "unique_trees"        : int(summary["unique_trees"]),
            "duplicate_trees"     : int(summary["duplicate_trees"]),
            "similarity_threshold": float(summary["similarity_threshold"]),
            "per_image"           : [],
            "matched_pairs"       : [],
        }

        for idx, (path, records) in enumerate(zip(paths, all_records)):
            report["per_image"].append({
                "image" : os.path.basename(path),
                "trees" : [
                    {
                        "tree_id"    : r.tree_id,
                        "box"        : [int(v) for v in r.box],
                        "confidence" : float(r.confidence),
                        "source"     : r.source,
                    }
                    for r in records
                ]
            })

        for m in matches:
            if m.is_same_tree:
                report["matched_pairs"].append({
                    "tree_id_a"  : m.record_a.tree_id,
                    "tree_id_b"  : m.record_b.tree_id,
                    "similarity" : float(m.similarity),
                    "image_a"    : os.path.basename(m.record_a.image_path),
                    "image_b"    : os.path.basename(m.record_b.image_path),
                })

        return report

        for idx, (path, records) in enumerate(zip(paths, all_records)):
            report["per_image"].append({
                "image"     : os.path.basename(path),
                "trees"     : [
                    {
                        "tree_id"   : r.tree_id,
                        "box"       : [int(v) for v in r.box],
                        "confidence": r.confidence,
                        "source"    : r.source,
                    }
                    for r in records
                ]
            })

        for m in matches:
            if m.is_same_tree:
                report["matched_pairs"].append({
                    "tree_id_a"  : m.record_a.tree_id,
                    "tree_id_b"  : m.record_b.tree_id,
                    "similarity" : m.similarity,
                    "image_a"    : os.path.basename(m.record_a.image_path),
                    "image_b"    : os.path.basename(m.record_b.image_path),
                })

        return report

    def _print_summary(self, summary, matches):
        print(f"\n{'='*60}")
        print(f"  PHASE 3 COMPLETE")
        print(f"{'='*60}")
        print(f"  Total detections : {summary['total_detections']}")
        print(f"  Unique trees     : {summary['unique_trees']}")
        print(f"  Duplicates found : {summary['duplicate_trees']}")
        print(f"  Threshold used   : {summary['similarity_threshold']}")
        if summary["duplicate_ids"]:
            print(f"\n  Trees seen in multiple images:")
            for tid, imgs in summary["duplicate_ids"].items():
                print(f"    {tid} → appeared in images {imgs}")
        print(f"{'='*60}\n")