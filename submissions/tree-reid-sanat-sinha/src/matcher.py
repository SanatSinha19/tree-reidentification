"""
Matcher — cross-image cosine similarity engine.

Designed to be modular and reusable:
- Static images: compare embedding lists directly
- Video (future): feed frame embeddings through the same interface
- Can be swapped for FAISS when dataset grows large

No dependencies on image I/O — pure embedding math.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TreeEmbeddingRecord:
    """
    Represents one detected tree with its embedding.
    Kept separate from database records so this module
    works standalone for both image and video use cases.
    """
    local_id    : str            # temporary ID within this run e.g. "IMG0_TREE0"
    embedding   : np.ndarray     # shape (384,) normalised float32
    image_idx   : int            # which image this came from (0, 1, 2...)
    image_path  : str            # source image path
    box         : List[float]    # [x1, y1, x2, y2]
    confidence  : float
    source      : str            # "yolov8-finetuned" | "deepforest"
    tree_id     : Optional[str] = None   # assigned after matching


@dataclass
class MatchResult:
    """
    Result of comparing two tree embeddings.
    Structured so video trackers can reuse this later.
    """
    record_a      : TreeEmbeddingRecord
    record_b      : TreeEmbeddingRecord
    similarity    : float
    is_same_tree  : bool


class CosineMatcher:
    """
    Cross-image cosine similarity matcher.

    Usage (images):
        matcher = CosineMatcher(threshold=0.80)
        matches = matcher.match_all(records_img_a, records_img_b)

    Usage (video, future):
        matcher = CosineMatcher(threshold=0.75)
        matches = matcher.match_all(prev_frame_records, curr_frame_records)

    The interface is identical for both — just swap the record lists.
    """

    def __init__(self, threshold: float = 0.80):
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Core similarity computation
    # ------------------------------------------------------------------

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Cosine similarity between two L2-normalised embeddings.
        Since embeddings are already normalised in embedder.py,
        this reduces to a simple dot product.
        """
        return float(np.dot(emb1, emb2))

    def similarity_matrix(self,
                           records_a: List[TreeEmbeddingRecord],
                           records_b: List[TreeEmbeddingRecord]) -> np.ndarray:
        """
        Compute full similarity matrix between two sets of embeddings.

        Returns:
            matrix of shape [len(a), len(b)]
            matrix[i][j] = similarity between records_a[i] and records_b[j]
        """
        if not records_a or not records_b:
            return np.zeros((len(records_a), len(records_b)))

        emb_a = np.stack([r.embedding for r in records_a])  # [Na, 384]
        emb_b = np.stack([r.embedding for r in records_b])  # [Nb, 384]
        return emb_a @ emb_b.T                              # [Na, Nb]

    # ------------------------------------------------------------------
    # Matching strategies
    # ------------------------------------------------------------------

    def match_all(self,
                  records_a: List[TreeEmbeddingRecord],
                  records_b: List[TreeEmbeddingRecord]) -> List[MatchResult]:
        """
        Match every tree in set A against every tree in set B.
        Uses greedy one-to-one matching: each tree in B can only
        match one tree in A (the most similar one above threshold).

        This is the standard approach for both image re-ID
        and video frame-to-frame tracking.

        Returns:
            list of MatchResult for all pairs above threshold
        """
        if not records_a or not records_b:
            return []

        matrix  = self.similarity_matrix(records_a, records_b)
        matched_b = set()
        results   = []

        # Sort all (i,j) pairs by similarity descending
        # Greedy: take highest similarity matches first
        pairs = [(matrix[i, j], i, j)
                 for i in range(len(records_a))
                 for j in range(len(records_b))]
        pairs.sort(reverse=True)

        matched_a = set()

        for sim, i, j in pairs:
            if i in matched_a or j in matched_b:
                continue
            is_same = sim >= self.threshold
            results.append(MatchResult(
                record_a     = records_a[i],
                record_b     = records_b[j],
                similarity   = round(sim, 4),
                is_same_tree = is_same,
            ))
            if is_same:
                matched_a.add(i)
                matched_b.add(j)

        return results

    def match_one_to_many(self,
                           query: TreeEmbeddingRecord,
                           gallery: List[TreeEmbeddingRecord],
                           top_k: int = 3) -> List[MatchResult]:
        """
        Match one query tree against a gallery of trees.
        Used when checking a single new tree against the database.
        Also reusable for video: query = current frame detection,
        gallery = previous frame detections.

        Returns top_k matches sorted by similarity descending.
        """
        results = []
        for rec in gallery:
            sim = self.cosine_similarity(query.embedding, rec.embedding)
            results.append(MatchResult(
                record_a     = query,
                record_b     = rec,
                similarity   = round(sim, 4),
                is_same_tree = sim >= self.threshold,
            ))
        results.sort(key=lambda r: r.similarity, reverse=True)
        return results[:top_k]