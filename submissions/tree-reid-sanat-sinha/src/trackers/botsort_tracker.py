"""
BoT-SORT tracker using YOLOv8's built-in tracking.
Already installed — zero extra dependencies.
Best choice for CPU-only setup.
"""

import os
import cv2
import numpy as np
import tempfile
from typing import List
from ultralytics import YOLO
from src.trackers.base_tracker import BaseTracker, TrackedTree


class BotSortTracker(BaseTracker):
    """
    Uses YOLOv8's built-in BoT-SORT tracker.
    Works with our fine-tuned tree model directly.
    Handles both ground and drone frames.
    """

    def __init__(self,
             model_path   : str   = "models/tree_drone.pt",
             conf_threshold: float = 0.25,
             iou_threshold : float = 0.30,
             img_size      : int   = 640):
        super().__init__(conf_threshold)
        self.iou_threshold = iou_threshold
        self.img_size      = img_size
        self._model        = None
        self._model_path   = model_path
        print(f"[BotSortTracker] Initialised. Model: {model_path}")

    def _load_model(self):
        if self._model is None:
            if not os.path.exists(self._model_path):
                raise FileNotFoundError(
                    f"Model not found: {self._model_path}\n"
                    f"Run python train.py first."
                )
            self._model = YOLO(self._model_path)
            print(f"[BotSortTracker] Model loaded.")

    def track_frame(self,
                    frame    : np.ndarray,
                    frame_idx: int) -> List[TrackedTree]:
        """
        Track trees in one frame using BoT-SORT.
        Writes frame to temp file (ultralytics requires file path).
        """
        self._load_model()

        # Save frame to temp file for ultralytics
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, frame)

        try:
            results = self._model.track(
                source    = tmp_path,
                conf      = self.conf_threshold,
                iou       = self.iou_threshold,
                imgsz     = self.img_size,
                tracker   = "botsort.yaml",
                persist   = True,    # maintain track IDs across frames
                device    = "cpu",
                verbose   = False,
            )
        finally:
            os.unlink(tmp_path)

        tracked = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                # track_id is None if tracker lost the object
                tid = box.id
                if tid is None:
                    continue
                tracked.append(TrackedTree(
                    track_id   = int(tid[0]),
                    box        = box.xyxy[0].tolist(),
                    confidence = float(box.conf[0]),
                    frame_idx  = frame_idx,
                    source     = "botsort",
                ))

        return tracked

    def reset(self):
        """Reset tracker between videos."""
        self._model = None
        print("[BotSortTracker] Reset.")