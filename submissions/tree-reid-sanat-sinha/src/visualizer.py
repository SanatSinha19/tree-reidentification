import cv2
import numpy as np


class DetectionVisualizer:
    """
    Draws bounding boxes and labels onto images.
    Designed to be modular so styles can be changed easily later.
    """

    def __init__(self, config):
        cfg = config["output"]
        self.show_labels = cfg["show_labels"]
        self.show_confidence = cfg["show_confidence"]
        self.box_color = tuple(cfg["box_color"])         # BGR
        self.box_thickness = cfg["box_thickness"]
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = cfg["font_scale"]
        self.font_thickness = 1
        self.label_bg_color = (0, 140, 50)              # Darker green for label bg
        self.label_text_color = (255, 255, 255)          # White text

    def draw(self, image_path, detections):
        """
        Load image, draw all detections, return annotated image.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        # Draw tree count banner at the top
        image = self._draw_count_banner(image, len(detections))

        # Draw each detection
        for i, det in enumerate(detections):
            image = self._draw_single_detection(image, det, tree_number=i + 1)

        return image

    def _draw_single_detection(self, image, detection, tree_number):
        """Draw one bounding box with optional label."""
        x1, y1, x2, y2 = [int(v) for v in detection["box"]]
        conf = detection["confidence"]

        # Draw the bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), self.box_color, self.box_thickness)

        if self.show_labels:
            label_parts = [f"Tree {tree_number}"]
            if self.show_confidence:
                label_parts.append(f"{conf * 100:.1f}%")
            label = "  ".join(label_parts)

            # Calculate label background size
            (text_w, text_h), baseline = cv2.getTextSize(
                label, self.font, self.font_scale, self.font_thickness
            )
            padding = 4

            # Position label above the box (or inside if near top edge)
            label_y = y1 - text_h - padding * 2
            if label_y < 0:
                label_y = y1 + text_h + padding * 2

            # Draw label background
            cv2.rectangle(
                image,
                (x1, label_y - text_h - padding),
                (x1 + text_w + padding * 2, label_y + padding),
                self.label_bg_color,
                -1,  # filled
            )

            # Draw label text
            cv2.putText(
                image,
                label,
                (x1 + padding, label_y),
                self.font,
                self.font_scale,
                self.label_text_color,
                self.font_thickness,
                cv2.LINE_AA,
            )

        return image

    def _draw_count_banner(self, image, count):
        """Draw a semi-transparent banner at the top showing total tree count."""
        h, w = image.shape[:2]
        banner_height = 40
        overlay = image.copy()

        cv2.rectangle(overlay, (0, 0), (w, banner_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, image, 0.35, 0, image)

        banner_text = f"Trees Detected: {count}"
        cv2.putText(
            image,
            banner_text,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (80, 220, 100),
            2,
            cv2.LINE_AA,
        )
        return image

    def save(self, image, output_path):
        """Save the annotated image to disk."""
        cv2.imwrite(output_path, image)
        print(f"  Output saved: {output_path}")
