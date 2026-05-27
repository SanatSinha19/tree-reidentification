"""
ID Assigner — assigns unique IDs to detected trees.
New trees get a fresh ID.
Already-seen trees get their existing ID (Phase 3).
"""

import re
from src.tree_database import TreeDatabase


class TreeIDAssigner:
    """
    Manages tree ID assignment.

    Phase 2: every detected tree gets a NEW unique ID.
    Phase 3: will match against existing trees before assigning.
    """

    def __init__(self, database: TreeDatabase):
        self.db = database

    def _next_id(self):
        """Generate the next sequential tree ID."""
        existing = self.db.get_all_ids()
        if not existing:
            return "TREE-0001"

        # Extract numbers from existing IDs and find max
        numbers = []
        for tid in existing:
            match = re.search(r"(\d+)$", tid)
            if match:
                numbers.append(int(match.group(1)))

        next_num = max(numbers) + 1 if numbers else 1
        return f"TREE-{next_num:04d}"

    def assign_new(self, embedding, box, image_path,
                   confidence, source, crop_bgr=None):
        """
        Assign a brand new ID to a detected tree.
        Used in Phase 2 where every tree is treated as new.

        Returns:
            dict — the database record for this tree
        """
        tree_id = self._next_id()
        record  = self.db.add_tree(
            tree_id    = tree_id,
            embedding  = embedding,
            box        = box,
            image_path = image_path,
            confidence = confidence,
            source     = source,
            crop_bgr   = crop_bgr,
        )
        return record