"""
Tree Database — stores tree IDs, embeddings, metadata.
Persists across sessions so trees can be re-identified
in future images.
"""

import os
import json
import numpy as np
from datetime import datetime


class TreeDatabase:
    """
    Stores all known trees with their embeddings and metadata.

    Structure:
        database/
        ├── tree_database.json   ← metadata for all trees
        ├── embeddings.npy       ← all embeddings as matrix [N, 384]
        └── crops/
            ├── TREE-0001.jpg    ← thumbnail crop of each tree
            └── TREE-0002.jpg
    """

    DB_FOLDER    = "database"
    JSON_PATH    = "database/tree_database.json"
    EMB_PATH     = "database/embeddings.npy"
    CROPS_FOLDER = "database/crops"

    def __init__(self):
        self.records    = []      # list of tree metadata dicts
        self.embeddings = []      # list of np arrays shape (384,)
        self._ensure_folders()
        self._load()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _ensure_folders(self):
        os.makedirs(self.DB_FOLDER,    exist_ok=True)
        os.makedirs(self.CROPS_FOLDER, exist_ok=True)

    # ------------------------------------------------------------------
    # Load existing database
    # ------------------------------------------------------------------

    def _load(self):
        if os.path.exists(self.JSON_PATH):
            with open(self.JSON_PATH, "r", encoding="utf-8") as f:
                self.records = json.load(f)
            print(f"[Database] Loaded {len(self.records)} existing trees.")
        else:
            self.records = []

        if os.path.exists(self.EMB_PATH) and len(self.records) > 0:
            matrix = np.load(self.EMB_PATH)
            self.embeddings = [matrix[i] for i in range(matrix.shape[0])]
        else:
            self.embeddings = []

    # ------------------------------------------------------------------
    # Save database
    # ------------------------------------------------------------------

    def save(self):
        # Save JSON metadata
        with open(self.JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)

        # Save embeddings as numpy matrix
        if self.embeddings:
            matrix = np.stack(self.embeddings, axis=0)
            np.save(self.EMB_PATH, matrix)

    # ------------------------------------------------------------------
    # Add a new tree
    # ------------------------------------------------------------------

    def add_tree(self, tree_id, embedding, box, image_path,
                 confidence, source, crop_bgr=None):
        """
        Add a newly detected tree to the database.

        Args:
            tree_id     : str  e.g. "TREE-0001"
            embedding   : np.array shape (384,)
            box         : [x1, y1, x2, y2]
            image_path  : str path to source image
            confidence  : float detection confidence
            source      : str "deepforest" | "yolov8-finetuned"
            crop_bgr    : numpy BGR crop, saved as thumbnail
        """
        import cv2

        # Save crop thumbnail
        crop_path = None
        if crop_bgr is not None:
            crop_path = os.path.join(self.CROPS_FOLDER, f"{tree_id}.jpg")
            thumb     = cv2.resize(crop_bgr, (224, 224))
            cv2.imwrite(crop_path, thumb)

        record = {
            "tree_id"     : tree_id,
            "first_seen"  : datetime.now().isoformat(),
            "last_seen"   : datetime.now().isoformat(),
            "sightings"   : 1,
            "image_path"  : image_path,
            "box"         : [int(v) for v in box],
            "confidence"  : round(confidence, 3),
            "source"      : source,
            "crop_path"   : crop_path,
            "embedding_idx": len(self.embeddings),
        }

        self.records.append(record)
        self.embeddings.append(embedding)
        return record

    # ------------------------------------------------------------------
    # Query — find most similar tree in database
    # ------------------------------------------------------------------

    def find_similar(self, embedding, top_k=1, threshold=0.75):
        """
        Find the most similar tree(s) in the database.

        Args:
            embedding : np.array shape (384,)
            top_k     : number of results to return
            threshold : minimum similarity score to consider a match

        Returns:
            list of (tree_id, similarity_score, record) sorted by similarity
        """
        if not self.embeddings:
            return []

        # Stack all embeddings into matrix for fast dot product
        matrix      = np.stack(self.embeddings, axis=0)  # [N, 384]
        similarities = matrix @ embedding                 # [N] cosine similarities

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score >= threshold:
                results.append((
                    self.records[idx]["tree_id"],
                    round(score, 4),
                    self.records[idx],
                ))

        return results

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self):
        return {
            "total_trees" : len(self.records),
            "db_path"     : self.JSON_PATH,
            "emb_path"    : self.EMB_PATH,
        }

    def get_all_ids(self):
        return [r["tree_id"] for r in self.records]

    def get_record(self, tree_id):
        for r in self.records:
            if r["tree_id"] == tree_id:
                return r
        return None