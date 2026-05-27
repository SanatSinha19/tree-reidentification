"""
Re-ID Engine — manages the full re-identification logic.

This is the central reusable module designed to work for:
- Static image comparison (Phase 3, now)
- Video frame tracking (future: swap matcher for ByteTrack/DeepSORT)
- Multi-session tree tracking over time

The engine is intentionally decoupled from I/O:
it works purely on TreeEmbeddingRecord lists.
"""

import numpy as np
from typing import List, Dict, Tuple
from src.matcher import CosineMatcher, TreeEmbeddingRecord, MatchResult


class ReIDEngine:
    """
    Orchestrates re-identification across multiple sets of detections.

    For images: each image produces one list of TreeEmbeddingRecords.
    For video (future): each frame produces one list.

    The engine assigns consistent IDs so the same physical tree
    always gets the same ID regardless of which image it appears in.
    """

    def __init__(self, similarity_threshold: float = 0.80, top_k: int = 3):
        self.threshold = similarity_threshold
        self.top_k     = top_k
        self.matcher   = CosineMatcher(threshold=similarity_threshold)

        # Global registry of all unique trees seen so far
        # key: tree_id, value: TreeEmbeddingRecord (canonical/first seen)
        self._registry : Dict[str, TreeEmbeddingRecord] = {}
        self._id_counter = 0

    # ------------------------------------------------------------------
    # ID management
    # ------------------------------------------------------------------

    def _new_id(self) -> str:
        self._id_counter += 1
        return f"TREE-{self._id_counter:04d}"

    # ------------------------------------------------------------------
    # Process a single set of records (one image or one frame)
    # ------------------------------------------------------------------

    def process(self, records: List[TreeEmbeddingRecord]) -> List[TreeEmbeddingRecord]:
        """
        Assign IDs to a new set of detections by comparing
        against all previously seen trees in the registry.

        New tree  → assign new ID, add to registry
        Known tree → assign existing ID, update registry

        Returns the same records with tree_id filled in.
        """
        if not self._registry:
            # First image/frame — everything is new
            for rec in records:
                rec.tree_id = self._new_id()
                self._registry[rec.tree_id] = rec
            return records

        # Build gallery from registry
        gallery = list(self._registry.values())

        for rec in records:
            matches = self.matcher.match_one_to_many(rec, gallery, top_k=1)

            if matches and matches[0].is_same_tree:
                # Match found — reuse existing ID
                rec.tree_id = matches[0].record_b.tree_id
            else:
                # No match — this is a new tree
                rec.tree_id = self._new_id()
                self._registry[rec.tree_id] = rec

        return records

    # ------------------------------------------------------------------
    # Cross-image batch processing
    # ------------------------------------------------------------------

    def process_multiple_images(
        self,
        all_records: List[List[TreeEmbeddingRecord]]
    ) -> Tuple[List[List[TreeEmbeddingRecord]], Dict]:
        """
        Process multiple images in one go.
        Assigns consistent IDs across all images.

        Args:
            all_records: list of per-image record lists
                         e.g. [[img0_tree0, img0_tree1], [img1_tree0, ...]]

        Returns:
            - all_records with tree_id filled in
            - summary dict with counts and match info
        """
        # Reset for fresh cross-image session
        self._registry   = {}
        self._id_counter = 0

        total_detections = 0
        per_image_counts = []

        for img_idx, records in enumerate(all_records):
            self.process(records)
            total_detections += len(records)
            per_image_counts.append(len(records))

        # Count unique trees
        unique_ids = set()
        for records in all_records:
            for rec in records:
                if rec.tree_id:
                    unique_ids.add(rec.tree_id)

        # Find duplicates — trees appearing in more than one image
        id_to_images: Dict[str, List[int]] = {}
        for records in all_records:
            for rec in records:
                if rec.tree_id not in id_to_images:
                    id_to_images[rec.tree_id] = []
                if rec.image_idx not in id_to_images[rec.tree_id]:
                    id_to_images[rec.tree_id].append(rec.image_idx)

        duplicates = {
            tid: imgs
            for tid, imgs in id_to_images.items()
            if len(imgs) > 1
        }

        summary = {
            "total_detections" : total_detections,
            "unique_trees"     : len(unique_ids),
            "duplicate_trees"  : len(duplicates),
            "per_image_counts" : per_image_counts,
            "duplicate_ids"    : duplicates,
            "similarity_threshold": self.threshold,
        }

        return all_records, summary

    # ------------------------------------------------------------------
    # Pairwise similarity report (for visualization)
    # ------------------------------------------------------------------

    def pairwise_report(
        self,
        records_a: List[TreeEmbeddingRecord],
        records_b: List[TreeEmbeddingRecord]
    ) -> List[MatchResult]:
        """
        Generate full pairwise match report between two images.
        Used for visualization and reporting.
        """
        return self.matcher.match_all(records_a, records_b)