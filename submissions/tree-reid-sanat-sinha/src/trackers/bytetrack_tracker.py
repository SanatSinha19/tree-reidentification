"""
ByteTrack tracker using YOLOv8's built-in ByteTrack.
Slightly faster than BoT-SORT, good for dense scenes
like plantation drone footage.
"""

import os
import cv2
import numpy as np
import tempfile
from typing import List
from ultralytics import YOLO
from src.trackers.base_tracker import BaseTracker, TrackedTree


class ByteTrackTracker(BaseTracker):
    """
    Uses YOLOv8's built-in ByteTrack tracker.
    Better at handling occlusion than BoT-SORT.
    Recommended for dense plantation drone videos.
    """

    def __init__(self,
                 model_path    : str   = "models/tree_ground.pt",
                 conf_threshold: float = 0.25,
                 iou_threshold : float = 0.30,
                 img_size      : int   = 640):
        super().__init__(conf_threshold)
        self.iou_threshold = iou_threshold
        self.img_size      = img_size
        self._model        = None
        self._model_path   = model_path
        print(f"[ByteTrackTracker] Initialised. Model: {model_path}")

    def _load_model(self):
        if self._model is None:
            if not os.path.exists(self._model_path):
                raise FileNotFoundError(
                    f"Model not found: {self._model_path}"
                )
            self._model = YOLO(self._model_path)
            print(f"[ByteTrackTracker] Model loaded.")

    def track_frame(self,
                    frame    : np.ndarray,
                    frame_idx: int) -> List[TrackedTree]:
        self._load_model()

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, frame)

        try:
            results = self._model.track(
                source  = tmp_path,
                conf    = self.conf_threshold,
                iou     = self.iou_threshold,
                imgsz   = self.img_size,
                tracker = "bytetrack.yaml",
                persist = True,
                device  = "cpu",
                verbose = False,
            )
        finally:
            os.unlink(tmp_path)

        tracked = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                tid = box.id
                if tid is None:
                    continue
                tracked.append(TrackedTree(
                    track_id   = int(tid[0]),
                    box        = box.xyxy[0].tolist(),
                    confidence = float(box.conf[0]),
                    frame_idx  = frame_idx,
                    source     = "bytetrack",
                ))

        return tracked

    def reset(self):
        self._model = None
        print("[ByteTrackTracker] Reset.")