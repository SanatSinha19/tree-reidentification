"""
Phase 3 Visualizer — side-by-side match visualization.

Shows matched trees with:
- Same color boxes = same physical tree
- Different colors = unique trees
- Similarity score on matched pairs
"""

import cv2
import numpy as np
import os
from typing import List, Dict
from datetime import datetime
from src.matcher import TreeEmbeddingRecord, MatchResult


# Fixed color palette for tree IDs — consistent across images
COLORS = [
    (0,   255, 255),   # cyan
    (255, 100, 0  ),   # blue
    (0,   165, 255),   # orange
    (147, 20,  255),   # purple
    (0,   255, 144),   # green
    (255, 0,   144),   # pink
    (0,   215, 255),   # gold
    (180, 105, 255),   # hot pink
    (255, 255, 0  ),   # yellow
    (128, 0,   255),   # violet
]


def _color_for_id(tree_id: str) -> tuple:
    """Assign a consistent color to each tree ID."""
    try:
        num = int(tree_id.split("-")[1])
        return COLORS[(num - 1) % len(COLORS)]
    except Exception:
        return (0, 200, 80)


def _draw_trees_on_image(
    image: np.ndarray,
    records: List[TreeEmbeddingRecord],
    title: str,
    show_similarity: Dict[str, float] = None
) -> np.ndarray:
    """
    Draw bounding boxes with tree IDs on an image.
    """
    img   = image.copy()
    h, w  = img.shape[:2]

    # Banner
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, img, 0.30, 0, img)
    cv2.putText(img, title, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                (200, 200, 200), 2, cv2.LINE_AA)

    for rec in records:
        if rec.tree_id is None:
            continue

        x1, y1, x2, y2 = [int(v) for v in rec.box]
        color           = _color_for_id(rec.tree_id)

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label
        sim_str = ""
        if show_similarity and rec.tree_id in show_similarity:
            sim_str = f"  {show_similarity[rec.tree_id]*100:.0f}%"

        label   = f"{rec.tree_id}{sim_str}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        ly = y1 - th - 6 if y1 - th - 10 > 0 else y1 + th + 10
        cv2.rectangle(img,
                      (x1, ly - th - 3),
                      (x1 + tw + 8, ly + 4),
                      color, -1)
        cv2.putText(img, label, (x1 + 4, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return img


def save_sidebyside(
    image_paths : List[str],
    all_records : List[List[TreeEmbeddingRecord]],
    matches     : List[MatchResult],
    summary     : dict,
    output_folder: str = "outputs"
) -> str:
    """
    Create a side-by-side comparison visualization.
    Works for 2 images. For 3+ images saves individual annotated images.

    Returns path to saved visualization.
    """
    os.makedirs(output_folder, exist_ok=True)

    # Build similarity lookup per tree ID
    sim_lookup: Dict[str, float] = {}
    for m in matches:
        if m.is_same_tree:
            sim_lookup[m.record_a.tree_id] = m.similarity
            sim_lookup[m.record_b.tree_id] = m.similarity

    annotated_images = []
    for idx, (path, records) in enumerate(zip(image_paths, all_records)):
        img   = cv2.imread(path)
        title = (f"{os.path.basename(path)}  |  "
                 f"{len(records)} trees detected")
        ann   = _draw_trees_on_image(img, records, title, sim_lookup)
        annotated_images.append(ann)

    # Resize all to same height for side-by-side
    target_h = 600
    resized  = []
    for ann in annotated_images:
        h, w  = ann.shape[:2]
        scale = target_h / h
        new_w = int(w * scale)
        resized.append(cv2.resize(ann, (new_w, target_h)))

    # Stack horizontally
    combined = np.hstack(resized)

    # Summary banner at bottom
    bh       = 60
    banner   = np.zeros((bh, combined.shape[1], 3), dtype=np.uint8)
    banner[:] = (30, 30, 30)

    summary_text = (
        f"Total detections: {summary['total_detections']}   |   "
        f"Unique trees: {summary['unique_trees']}   |   "
        f"Matched (same tree): {summary['duplicate_trees']}   |   "
        f"Threshold: {summary['similarity_threshold']}"
    )
    cv2.putText(banner, summary_text, (12, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (80, 220, 100), 1, cv2.LINE_AA)

    final = np.vstack([combined, banner])

    # Save
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out     = os.path.join(output_folder, f"phase3_match_{ts}.jpg")
    cv2.imwrite(out, final)
    print(f"[Visualizer] Match visualization saved: {out}")
    return out