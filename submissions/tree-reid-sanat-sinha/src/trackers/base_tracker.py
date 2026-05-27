"""
Base tracker interface.
All trackers (BoT-SORT, ByteTrack, FairMOT, DeepSORT) implement this.
The rest of the pipeline only talks to this interface —
swapping trackers requires zero changes anywhere else.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class TrackedTree:
    """
    One tracked tree instance in a single video frame.
    Equivalent to TreeEmbeddingRecord for images.
    """
    track_id   : int          # consistent ID within this video
    box        : List[float]  # [x1, y1, x2, y2]
    confidence : float
    frame_idx  : int
    source     : str          # which tracker produced this
    embedding  : np.ndarray = None   # filled in by embedder later


class BaseTracker(ABC):
    """
    Abstract base class for all video trackers.

    Subclass this to add FairMOT, ByteTrack, DeepSORT etc.
    The pipeline only calls track_frame() — everything else
    is internal to each tracker implementation.
    """

    def __init__(self, conf_threshold: float = 0.25):
        self.conf_threshold = conf_threshold

    @abstractmethod
    def track_frame(self,
                    frame: np.ndarray,
                    frame_idx: int) -> List[TrackedTree]:
        """
        Process one video frame and return tracked tree instances.

        Args:
            frame     : BGR numpy array (single video frame)
            frame_idx : frame number in the video

        Returns:
            list of TrackedTree with consistent track_ids
        """
        pass

    @abstractmethod
    def reset(self):
        """Reset tracker state — call between videos."""
        pass