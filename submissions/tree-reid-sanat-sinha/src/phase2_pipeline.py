"""
Phase 2 Pipeline — detection + ID assignment + embedding extraction.
Run: python phase2_pipeline.py --image your_image.jpg
"""

import cv2
import os
import json
from datetime import datetime

from src.detector      import TreeDetector
from src.embedder      import TreeEmbedder
from src.tree_database import TreeDatabase
from src.id_assigner   import TreeIDAssigner
from src.visualizer    import DetectionVisualizer
from src.utils         import load_config, validate_image_path, ensure_output_folder


class Phase2Pipeline:
    """
    Full Phase 2 pipeline:
    1. Detect trees (Gateway A or B)
    2. Crop each detected tree
    3. Extract DINOv2 embedding
    4. Assign unique tree ID
    5. Save to database
    6. Save annotated output image with IDs
    """

    def __init__(self, config_path="config/settings.yaml", mode="auto"):
        self.config     = load_config(config_path)
        self.detector   = TreeDetector(self.config, mode=mode)
        self.embedder   = TreeEmbedder()
        self.database   = TreeDatabase()
        self.assigner   = TreeIDAssigner(self.database)
        self.visualizer = DetectionVisualizer(self.config)
        ensure_output_folder(self.config["output"]["output_folder"])

    def run(self, image_path):
        print(f"\n{'='*55}")
        print(f"  Phase 2 Pipeline")
        print(f"  Image: {os.path.basename(image_path)}")
        print(f"{'='*55}")

        # Validate
        validate_image_path(image_path)
        image = cv2.imread(image_path)

        # Step 1 — Detect trees
        print("\n[1/5] Detecting trees...")
        detections = self.detector.detect(image_path)
        print(f"      Found {len(detections)} trees")

        if len(detections) == 0:
            print("No trees detected. Exiting.")
            return []

        # Step 2+3+4 — Crop, embed, assign ID
        print("\n[2/5] Extracting embeddings and assigning IDs...")
        results = []

        for i, det in enumerate(detections):
            box  = det["box"]

            # Crop tree from image
            crop, embedding = self.embedder.extract_from_image(image, box)
            if crop is None or embedding is None:
                print(f"      Tree {i+1}: crop failed, skipping")
                continue

            # Assign ID and save to database
            record = self.assigner.assign_new(
                embedding  = embedding,
                box        = box,
                image_path = image_path,
                confidence = det["confidence"],
                source     = det["source"],
                crop_bgr   = crop,
            )

            det["tree_id"] = record["tree_id"]
            results.append(det)
            print(f"      {record['tree_id']} | conf: {det['confidence']} | source: {det['source']}")

        # Step 5 — Save database
        print("\n[3/5] Saving database...")
        self.database.save()
        stats = self.database.stats()
        print(f"      Total trees in database: {stats['total_trees']}")
        print(f"      Database: {stats['db_path']}")
        print(f"      Embeddings: {stats['emb_path']}")

        # Step 6 — Save annotated output image
        print("\n[4/5] Saving annotated output image...")
        annotated = self._draw_with_ids(image, results)
        ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
        base        = os.path.splitext(os.path.basename(image_path))[0]
        out_path    = os.path.join(
            self.config["output"]["output_folder"],
            f"{base}_phase2_{ts}.jpg"
        )
        cv2.imwrite(out_path, annotated)
        print(f"      Saved: {out_path}")

        # Step 7 — Save JSON report
        print("\n[5/5] Saving report...")
        report_path = out_path.replace(".jpg", "_report.json")
        report = {
            "image"          : image_path,
            "timestamp"      : datetime.now().isoformat(),
            "trees_detected" : len(results),
            "trees"          : [
                {
                    "tree_id"   : d["tree_id"],
                    "box"       : [int(v) for v in d["box"]],
                    "confidence": d["confidence"],
                    "source"    : d["source"],
                }
                for d in results
            ]
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"      Saved: {report_path}")

        # Final summary
        print(f"\n{'='*55}")
        print(f"  PHASE 2 COMPLETE")
        print(f"  Trees detected & ID'd : {len(results)}")
        for d in results:
            print(f"  {d['tree_id']}  |  conf: {d['confidence']}  |  {d['source']}")
        print(f"{'='*55}\n")

        return results

    def _draw_with_ids(self, image, detections):
        """Draw bounding boxes with tree IDs instead of numbers."""
        img  = image.copy()
        h, w = img.shape[:2]

        # Banner
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 42), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
        cv2.putText(img,
                    f"Trees Identified: {len(detections)}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (80, 220, 100), 2, cv2.LINE_AA)

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            tree_id = det.get("tree_id", "???")
            conf    = det["confidence"]

            # Box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 80), 2)

            # Label
            label = f"{tree_id}  {conf*100:.1f}%"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            ly = y1 - th - 8 if y1 - th - 8 > 0 else y1 + th + 8
            cv2.rectangle(img, (x1, ly - th - 4), (x1 + tw + 8, ly + 4),
                          (0, 140, 50), -1)
            cv2.putText(img, label, (x1 + 4, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)

        return img