"""
DINOv2 Embedder — extracts a 384-dim feature vector
from a cropped tree image. This is the tree's visual fingerprint.
Season-invariant: uses structure/texture, not color.
"""

import torch
import numpy as np
import cv2
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class TreeEmbedder:
    """
    Extracts DINOv2 embeddings from tree crop images.
    Each embedding is a 384-dimensional float32 vector
    representing the tree's unique visual characteristics.
    """

    MODEL_ID = "facebook/dinov2-small"

    def __init__(self):
        self.processor = None
        self.model     = None
        self._loaded   = False

    def _load(self):
        if self._loaded:
            return
        print("[Embedder] Loading DINOv2 for feature extraction...")
        self.processor = AutoImageProcessor.from_pretrained(self.MODEL_ID)
        self.model     = AutoModel.from_pretrained(self.MODEL_ID)
        self.model.eval()
        self._loaded   = True
        print("[Embedder] DINOv2 ready. Embedding dim: 384")

    @torch.no_grad()
    def extract(self, crop_bgr):
        """
        Extract embedding from a BGR crop (numpy array from OpenCV).

        Args:
            crop_bgr: numpy array, BGR format, any size

        Returns:
            numpy array of shape (384,) — the tree's visual fingerprint
        """
        self._load()

        # Convert BGR → RGB → PIL
        crop_rgb  = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(crop_rgb)

        # Preprocess and run through DINOv2
        inputs  = self.processor(images=pil_image, return_tensors="pt")
        outputs = self.model(**inputs)

        # CLS token = global image representation
        # Shape: [1, 384] → squeeze to [384]
        embedding = outputs.last_hidden_state[0, 0, :].numpy()

        # L2 normalise so cosine similarity = dot product
        norm      = np.linalg.norm(embedding)
        embedding = embedding / (norm + 1e-8)

        return embedding.astype(np.float32)

    def extract_from_image(self, image_bgr, box):
        """
        Crop a bounding box from a full image and extract embedding.

        Args:
            image_bgr: full image as numpy BGR array
            box: [x1, y1, x2, y2]

        Returns:
            tuple: (crop_bgr, embedding)
        """
        x1, y1, x2, y2 = [int(v) for v in box]
        h, w            = image_bgr.shape[:2]

        # Clamp to image bounds
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(w, x2);  y2 = min(h, y2)

        # Skip degenerate crops
        if x2 <= x1 or y2 <= y1:
            return None, None

        crop      = image_bgr[y1:y2, x1:x2]
        embedding = self.extract(crop)
        return crop, embedding

    def similarity(self, emb1, emb2):
        """
        Cosine similarity between two embeddings.
        Returns float in [-1, 1]. Higher = more similar.
        1.0 = identical, 0.0 = unrelated, -1.0 = opposite.
        """
        return float(np.dot(emb1, emb2))