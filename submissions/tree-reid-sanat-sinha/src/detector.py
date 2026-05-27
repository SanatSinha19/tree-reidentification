import os
import cv2
import numpy as np


class TreeDetector:
    """
    Dual-gateway tree detector.

    Gateway A — DRONE / OVERHEAD images
        Uses DeepForest: trained on aerial tree crown data.
        Best for: plantations, drone surveys, overhead mapping.

    Gateway B — GROUND LEVEL / PORTRAIT images
        Uses fine-tuned YOLOv8n: trained on 1,200 tree images.
        mAP50: 0.905 — season invariant, structure-based.
        Best for: roadside trees, forest walks, field photos.

    Usage:
        python main.py --image img.jpg              # auto-detect
        python main.py --image img.jpg --mode drone
        python main.py --image img.jpg --mode ground
    """

    def __init__(self, config, mode="auto"):
        self.config         = config
        self.conf_threshold = config["detection"]["confidence_threshold"]
        self.iou_threshold  = config["detection"]["iou_threshold"]
        self.img_size       = config["detection"]["image_size"]
        self.mode           = mode
        self.df_model       = None   # DeepForest — lazy loaded
        self._ground_model  = None   # Fine-tuned YOLOv8 — lazy loaded

    # ══════════════════════════════════════════════════════════════════
    # LAZY MODEL LOADERS
    # ══════════════════════════════════════════════════════════════════

    def _load_deepforest(self):
        if self.df_model is not None:
            return
        print("[Gateway A] Loading DeepForest (drone/aerial model)...")
        from deepforest import main as df_main
        m = df_main.deepforest()
        m.load_model(model_name="weecology/deepforest-tree", revision="main")
        self.df_model = m
        print("[Gateway A] DeepForest ready.")

    def _load_ground_model(self):
        if self._ground_model is not None:
            return
        from ultralytics import YOLO
        model_folder = self.config["model"]["path"]
        model_name   = self.config["model"]["name"]
        model_path   = os.path.join(model_folder, model_name)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found: {model_path}\n"
                f"Run: python train.py  to train the model first."
            )
        print(f"[Gateway B] Loading fine-tuned tree model: {model_name}")
        self._ground_model = YOLO(model_path)
        print(f"[Gateway B] Model ready. mAP50: 0.905")

    # ══════════════════════════════════════════════════════════════════
    # MAIN ENTRY POINT
    # ══════════════════════════════════════════════════════════════════

    def detect(self, image_path):
        image       = cv2.imread(image_path)
        active_mode = self._resolve_mode(image, self.mode)
        print(f"[Mode]    Active gateway : {active_mode.upper()}")

        if active_mode == "drone":
            return self._detect_drone(image_path, image)
        else:
            return self._detect_ground(image_path, image)

    # ══════════════════════════════════════════════════════════════════
    # AUTO MODE DETECTION
    # ══════════════════════════════════════════════════════════════════

    def _resolve_mode(self, image, mode):
        if mode in ("drone", "ground"):
            return mode

        h, w = image.shape[:2]
        hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Sky detection — blue or grey/white in top 25%
        top  = hsv[: int(h * 0.25), :, :]
        blue = cv2.inRange(top, np.array([90,  30, 120]), np.array([135, 255, 255]))
        grey = cv2.inRange(top, np.array([0,    0, 150]), np.array([180,  40, 255]))
        sky  = cv2.bitwise_or(blue, grey)
        sky_ratio = np.sum(sky > 0) / max(top.shape[0] * top.shape[1], 1)

        # Green coverage of whole image
        green = cv2.inRange(hsv, np.array([22, 30, 30]), np.array([100, 255, 255]))
        green_ratio = np.sum(green > 0) / max(h * w, 1)

        # Drone/overhead: little sky + high green coverage
        is_drone = sky_ratio < 0.12 and green_ratio > 0.30
        detected = "drone" if is_drone else "ground"
        print(f"[Auto]    Sky: {sky_ratio:.2f} | Green: {green_ratio:.2f} → {detected}")
        return detected

    # ══════════════════════════════════════════════════════════════════
    # GATEWAY A — DRONE via DeepForest
    # ══════════════════════════════════════════════════════════════════

    def _detect_drone(self, image_path, image):
        self._load_deepforest()

        try:
            boxes = self.df_model.predict_image(path=image_path)
        except Exception as e:
            print(f"[Gateway A] DeepForest error: {e}")
            boxes = None

        dets = []
        if boxes is not None and len(boxes) > 0:
            for _, row in boxes.iterrows():
                if float(row["score"]) < self.conf_threshold:
                    continue
                dets.append({
                    "box"        : [float(row["xmin"]), float(row["ymin"]),
                                    float(row["xmax"]), float(row["ymax"])],
                    "confidence" : round(float(row["score"]), 3),
                    "class_id"   : 0,
                    "class_name" : "tree",
                    "source"     : "deepforest",
                })

        dets = self._nms(dets, self.iou_threshold)
        print(f"[Gateway A] Trees detected: {len(dets)}")
        return dets

    # ══════════════════════════════════════════════════════════════════
    # GATEWAY B — GROUND via fine-tuned YOLOv8
    # ══════════════════════════════════════════════════════════════════

    def _detect_ground(self, image_path, image):
        self._load_ground_model()

        results = self._ground_model.predict(
            source  = image_path,
            conf    = self.conf_threshold,
            iou     = self.iou_threshold,
            imgsz   = self.img_size,
            device  = "cpu",
            verbose = False,
        )

        dets = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                dets.append({
                    "box"        : box.xyxy[0].tolist(),
                    "confidence" : round(float(box.conf[0]), 3),
                    "class_id"   : int(box.cls[0]),
                    "class_name" : "tree",
                    "source"     : "yolov8-finetuned",
                })

        # Fallback to watershed if model finds nothing
        if len(dets) == 0:
            print("[Gateway B] Model found nothing — running watershed fallback...")
            dets = self._watershed_ground(image)

        print(f"[Gateway B] Trees detected: {len(dets)}")
        return dets

    # ══════════════════════════════════════════════════════════════════
    # WATERSHED FALLBACK — ground level only
    # ══════════════════════════════════════════════════════════════════

    def _watershed_ground(self, image):
        h, w = image.shape[:2]
        hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        lower_green = np.array([22, 35, 35])
        upper_green = np.array([100, 255, 255])
        mask        = cv2.inRange(hsv, lower_green, upper_green)
        mask[: int(h * 0.15), :] = 0
        mask[int(h * 0.72):, :]  = 0

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,  9))
        mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

        dist      = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        _, sure_fg = cv2.threshold(
            dist_norm, 0.42 * dist_norm.max(), 255, cv2.THRESH_BINARY
        )
        sure_fg = sure_fg.astype(np.uint8)
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        sure_fg = cv2.erode(sure_fg, k_erode, iterations=2)

        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        sure_bg  = cv2.dilate(mask, k_dilate, iterations=3)
        unknown  = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers    = markers + 1
        markers[unknown == 255] = 0
        cv2.watershed(image.copy(), markers)

        dets     = []
        min_area = (h * w) * 0.006
        max_area = (h * w) * 0.35

        for label in range(2, markers.max() + 1):
            comp = np.zeros_like(mask, dtype=np.uint8)
            comp[markers == label] = 255
            contours, _ = cv2.findContours(
                comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            cnt  = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            if not (min_area < area < max_area):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw / max(bh, 1) > 2.5 or bw < 40 or bh < 40:
                continue
            perim       = cv2.arcLength(cnt, True)
            circularity = (4 * np.pi * area) / max(perim ** 2, 1)
            confidence  = round(min(0.50 + circularity * 0.45, 0.88), 3)
            pad = int(bw * 0.06)
            dets.append({
                "box"        : [float(max(0, x - pad)),
                                float(max(0, y - int(bh * 0.08))),
                                float(min(w, x + bw + pad)),
                                float(min(h, y + bh + int(bh * 0.38)))],
                "confidence" : confidence,
                "class_id"   : -1,
                "class_name" : "tree",
                "source"     : "watershed",
            })
        return dets

    # ══════════════════════════════════════════════════════════════════
    # NMS + IoU HELPERS
    # ══════════════════════════════════════════════════════════════════

    def _nms(self, dets, iou_threshold=0.30):
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        kept = []
        for det in dets:
            if not any(
                self._iou(det["box"], k["box"]) > iou_threshold for k in kept
            ):
                kept.append(det)
        return kept

    @staticmethod
    def _iou(box1, box2):
        x1 = max(box1[0], box2[0]);  y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2]);  y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        a1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        a2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        return inter / max(a1 + a2 - inter, 1e-6)