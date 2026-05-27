"""
Video Processor — extracts frames, runs tracking,
extracts DINOv2 embeddings per tracked tree.

Designed so the same output (List[TrackedTree] with embeddings)
feeds into the same ReIDEngine used for images.
"""

import cv2
import os
import numpy as np
from typing import List, Dict, Generator
from src.trackers.base_tracker import BaseTracker, TrackedTree
from src.embedder import TreeEmbedder


class VideoProcessor:
    """
    Processes a video file frame by frame.

    Pipeline per frame:
    1. Extract frame
    2. Run tracker → get TrackedTree list
    3. Crop each tracked tree
    4. Extract DINOv2 embedding
    5. Attach embedding to TrackedTree

    Output is a dict: track_id → list of TrackedTree across frames
    This feeds into ReIDEngine for cross-video matching.
    """

    def __init__(self,
                 tracker         : BaseTracker,
                 embedder        : TreeEmbedder = None,
                 frame_skip      : int   = 5,
                 max_frames      : int   = None,
                 embed_keyframes : bool  = True):
        """
        Args:
            tracker        : any BaseTracker subclass
            embedder       : TreeEmbedder instance (shared with image pipeline)
            frame_skip     : process every Nth frame (5 = every 5th frame)
            max_frames     : stop after this many frames (None = full video)
            embed_keyframes: extract DINOv2 embeddings (slower but enables ReID)
        """
        self.tracker         = tracker
        self.embedder        = embedder or TreeEmbedder()
        self.frame_skip      = frame_skip
        self.max_frames      = max_frames
        self.embed_keyframes = embed_keyframes

    # ------------------------------------------------------------------
    # Frame generator
    # ------------------------------------------------------------------

    def frame_generator(self, video_path: str) -> Generator:
        """Yield (frame_idx, frame) for every Nth frame."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS)
        print(f"[VideoProcessor] {os.path.basename(video_path)}")
        print(f"  Total frames : {total_frames}")
        print(f"  FPS          : {fps:.1f}")
        print(f"  Frame skip   : every {self.frame_skip} frames")

        frame_idx = 0
        processed = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % self.frame_skip == 0:
                    yield frame_idx, frame
                    processed += 1

                if self.max_frames and processed >= self.max_frames:
                    break

                frame_idx += 1
        finally:
            cap.release()

        print(f"  Frames processed: {processed}")

    # ------------------------------------------------------------------
    # Main processing
    # ------------------------------------------------------------------

    def process(self, video_path: str) -> Dict[int, List[TrackedTree]]:
        """
        Process full video and return track history.

        Returns:
            dict: {track_id: [TrackedTree, TrackedTree, ...]}
            Each track_id maps to all appearances of that tree.
        """
        self.tracker.reset()
        track_history: Dict[int, List[TrackedTree]] = {}
        total_detections = 0

        for frame_idx, frame in self.frame_generator(video_path):
            tracked = self.tracker.track_frame(frame, frame_idx)

            if self.embed_keyframes and tracked:
                tracked = self._embed_tracked(frame, tracked)

            for tree in tracked:
                if tree.track_id not in track_history:
                    track_history[tree.track_id] = []
                track_history[tree.track_id].append(tree)
                total_detections += 1

            if frame_idx % (self.frame_skip * 10) == 0:
                print(f"  Frame {frame_idx:5d} | "
                      f"Active tracks: {len(tracked):3d} | "
                      f"Total tracks: {len(track_history):3d}")

        print(f"\n[VideoProcessor] Complete.")
        print(f"  Unique track IDs : {len(track_history)}")
        print(f"  Total detections : {total_detections}")
        return track_history

    def _embed_tracked(self,
                       frame  : np.ndarray,
                       tracked: List[TrackedTree]) -> List[TrackedTree]:
        """Extract DINOv2 embeddings for each tracked tree in this frame."""
        for tree in tracked:
            crop, embedding = self.embedder.extract_from_image(
                frame, tree.box
            )
            if embedding is not None:
                tree.embedding = embedding
        return tracked

    # ------------------------------------------------------------------
    # Canonical embedding per track
    # ------------------------------------------------------------------

    def get_canonical_embeddings(
        self,
        track_history: Dict[int, List[TrackedTree]]
    ) -> Dict[int, np.ndarray]:
        """
        For each track, compute a single representative embedding
        by averaging all frame embeddings for that track.

        This canonical embedding is what gets compared across videos
        using the ReIDEngine — same interface as image embeddings.
        """
        canonical = {}
        for track_id, appearances in track_history.items():
            embeddings = [t.embedding for t in appearances
                         if t.embedding is not None]
            if embeddings:
                avg  = np.mean(np.stack(embeddings), axis=0)
                norm = np.linalg.norm(avg)
                canonical[track_id] = avg / (norm + 1e-8)

        print(f"[VideoProcessor] Canonical embeddings: {len(canonical)} tracks")
        return canonical

    # ------------------------------------------------------------------
    # Save annotated video
    # ------------------------------------------------------------------

    def save_annotated_video(self,
                             video_path   : str,
                             track_history: Dict[int, List[TrackedTree]],
                             output_path  : str) -> str:
        """
        Save a copy of the video with bounding boxes and track IDs drawn.
        """
        # Build frame → tracks lookup
        frame_tracks: Dict[int, List[TrackedTree]] = {}
        for appearances in track_history.values():
            for tree in appearances:
                if tree.frame_idx not in frame_tracks:
                    frame_tracks[tree.frame_idx] = []
                frame_tracks[tree.frame_idx].append(tree)

        cap    = cv2.VideoCapture(video_path)
        fps    = cap.get(cv2.CAP_PROP_FPS)
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in frame_tracks:
                for tree in frame_tracks[frame_idx]:
                    x1, y1, x2, y2 = [int(v) for v in tree.box]
                    color = (0, 200, 80)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"T-{tree.track_id:03d}  {tree.confidence:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                color, 1, cv2.LINE_AA)

            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()
        print(f"[VideoProcessor] Annotated video saved: {output_path}")
        return output_path