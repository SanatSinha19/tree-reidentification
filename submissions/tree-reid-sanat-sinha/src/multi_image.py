"""
Multi-Image Module — detects and embeds trees from multiple images.

Handles:
- Loading multiple images
- Running detection on each
- Extracting embeddings for every detected tree
- Returning structured TreeEmbeddingRecord lists

Designed for reuse: same interface works for video frames.
"""

import cv2
import os
from typing import List, Tuple
from src.detector  import TreeDetector
from src.embedder  import TreeEmbedder
from src.matcher   import TreeEmbeddingRecord
from src.utils     import load_config, validate_image_path


class MultiImageProcessor:
    """
    Processes multiple images and returns per-image
    lists of TreeEmbeddingRecord ready for re-ID.
    """

    def __init__(self, config_path="config/settings.yaml", mode="auto"):
        self.config   = load_config(config_path)
        self.detector = TreeDetector(self.config, mode=mode)
        self.embedder = TreeEmbedder()
        self.mode     = mode

    def process_image(
        self,
        image_path: str,
        image_idx: int,
        mode_override: str = None
    ) -> List[TreeEmbeddingRecord]:
        """
        Detect and embed all trees in a single image.

        Args:
            image_path    : path to image file
            image_idx     : index of this image in the batch (0, 1, 2...)
            mode_override : "drone" | "ground" | None (uses auto)

        Returns:
            list of TreeEmbeddingRecord, one per detected tree
        """
        validate_image_path(image_path)

        # Allow per-image mode override
        if mode_override:
            self.detector.mode = mode_override
        else:
            self.detector.mode = self.mode

        image      = cv2.imread(image_path)
        detections = self.detector.detect(image_path)

        records = []
        for det_idx, det in enumerate(detections):
            box  = det["box"]

            # Crop and embed
            crop, embedding = self.embedder.extract_from_image(image, box)
            if crop is None or embedding is None:
                continue

            record = TreeEmbeddingRecord(
                local_id   = f"IMG{image_idx}_TREE{det_idx}",
                embedding  = embedding,
                image_idx  = image_idx,
                image_path = image_path,
                box        = box,
                confidence = det["confidence"],
                source     = det["source"],
            )
            records.append(record)

        print(f"  [Image {image_idx}] {os.path.basename(image_path)}"
              f" → {len(records)} trees embedded")
        return records

    def process_all(
        self,
        image_paths: List[str],
        mode_overrides: List[str] = None
    ) -> Tuple[List[List[TreeEmbeddingRecord]], List[str]]:
        """
        Process all images in the batch.

        Args:
            image_paths   : list of image file paths
            mode_overrides: optional per-image mode list
                            e.g. ["drone", "ground", "auto"]

        Returns:
            - list of per-image record lists
            - list of image paths (same order)
        """
        print(f"\n[MultiImage] Processing {len(image_paths)} images...")
        all_records = []

        for idx, path in enumerate(image_paths):
            override = None
            if mode_overrides and idx < len(mode_overrides):
                override = mode_overrides[idx]

            records = self.process_image(path, idx, override)
            all_records.append(records)

        total = sum(len(r) for r in all_records)
        print(f"[MultiImage] Total trees detected: {total}")
        return all_records, image_paths