# Tree Re-Identification System (Tree ReID)

### AI-Powered Tree Detection, Identification, and Re-Identification

> Compare tree images captured across different visits and determine whether they refer to the same physical tree.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![DINOv2](https://img.shields.io/badge/DINOv2-Meta%20AI-orange)
![DeepForest](https://img.shields.io/badge/DeepForest-UFL-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

**Submission for:** FloCard Tree Re-Identification Across Visits Challenge  
**Author:** Sanat Sinha  
**Stack:** Python · YOLOv8 · DeepForest · DINOv2 · OpenCV · PyTorch · Ultralytics

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Tech Stack](#-tech-stack)
4. [System Architecture](#-system-architecture)
5. [How Re-Identification Works](#-how-re-identification-works)
6. [Core Concepts](#-core-concepts)
7. [Project Structure](#-project-structure)
8. [Installation and Setup](#-installation-and-setup)
9. [Running the System](#-running-the-system)
10. [Phase-by-Phase Guide](#-phase-by-phase-guide)
11. [Input and Output](#-input-and-output)
12. [Sample Output](#-sample-output)
13. [Models Used](#-models-used)
14. [Assumptions and Limitations](#-assumptions-and-limitations)
15. [Future Roadmap](#-future-roadmap)

---

## 🧠 Overview

The Tree Re-Identification System is an AI pipeline that solves a real problem in
afforestation and sustainability monitoring:

> **When the same tree is photographed multiple times across different visits,
> seasons, or angles — can the system recognise it as the same physical tree?**

Without re-identification, duplicate tree assets are created, follow-up images
are not linked to the correct tree, and carbon offset reporting becomes unreliable.

This system uses **DINOv2 visual embeddings** to generate a unique 384-dimensional
visual fingerprint for each detected tree, then uses **cosine similarity matching**
to compare fingerprints across images — identifying the same physical tree regardless
of season, lighting, camera angle, or tree growth.

```
Visit 1 Image → Detect Trees → Extract Visual Fingerprint
                                          ↓
Visit 2 Image → Detect Trees → Extract Visual Fingerprint → Compare → Match/No Match
```

---

## ✨ Key Features

| Feature                      | Description                                                       |
| ---------------------------- | ----------------------------------------------------------------- |
| 🌳 Individual Tree Detection | Detects and counts every individual tree in an image              |
| 🔍 Dual-Gateway Detection    | DeepForest for aerial/drone · YOLOv8 for ground-level             |
| 🤖 Auto Mode Selection       | Automatically decides drone vs ground from image characteristics  |
| 🧬 Visual Fingerprinting     | DINOv2 generates a 384-dim season-invariant tree fingerprint      |
| 🔁 Cross-Image Matching      | Compares trees across multiple images to find same physical trees |
| 🎯 Unique Tree Counting      | Returns total detections vs actual unique physical trees          |
| 📹 Video Tracking            | Tracks individual trees across drone video frames                 |
| 💾 Persistent Database       | Tree registry survives between sessions                           |
| 📊 JSON Reports              | Full match reports with similarity scores exported automatically  |
| 🖼️ Visual Output             | Annotated images and side-by-side match visualizations            |

---

## 🛠 Tech Stack

### Detection Models

| Model                      | Purpose                     | Training Data                            |
| -------------------------- | --------------------------- | ---------------------------------------- |
| YOLOv8n (fine-tuned)       | Ground-level tree detection | 1,200 labeled tree images · mAP50: 0.905 |
| DeepForest                 | Aerial/drone tree detection | 10,000+ NEON aerial images               |
| YOLOv8n (drone fine-tuned) | Drone video tracking        | 801 aerial tree images · mAP50: 0.790    |

### Re-Identification

| Model                  | Purpose                               |
| ---------------------- | ------------------------------------- |
| DINOv2-small (Meta AI) | 384-dim visual fingerprint extraction |
| Cosine Similarity      | Cross-image tree matching             |

### Video Tracking

| Tracker   | Best for                 |
| --------- | ------------------------ |
| BoT-SORT  | Standard drone videos    |
| ByteTrack | Dense plantation footage |

### Core Libraries

| Library                    | Role                            |
| -------------------------- | ------------------------------- |
| PyTorch                    | Model inference                 |
| Ultralytics                | YOLOv8 detection and tracking   |
| Transformers (HuggingFace) | DINOv2 feature extraction       |
| OpenCV                     | Image processing and annotation |
| NumPy                      | Embedding matrix operations     |
| scikit-learn               | Similarity utilities            |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INPUT LAYER                                 │
│                                                                     │
│   Single Image      Multiple Images      Video File                 │
│   (main.py /        (phase3_run.py)      (phase4_run.py)            │
│   phase2_run.py)                                                    │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                      AUTO-ROUTER                                    │
│                                                                     │
│   Analyses sky ratio + green coverage of image                      │
│        sky < 12% AND green > 30%  →  DRONE gateway                 │
│        otherwise                  →  GROUND gateway                 │
└──────────┬──────────────────────────────────┬───────────────────────┘
           │                                  │
           ▼                                  ▼
┌──────────────────────┐          ┌──────────────────────────┐
│   GATEWAY A (DRONE)  │          │   GATEWAY B (GROUND)     │
│                      │          │                          │
│   DeepForest         │          │   YOLOv8n fine-tuned     │
│   ResNet-50 backbone │          │   mAP50: 0.905           │
│   Aerial crown data  │          │   Season-invariant       │
└──────────┬───────────┘          └──────────┬───────────────┘
           │                                  │
           └──────────────┬───────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────────┐
│                    DETECTION OUTPUT                                 │
│         Bounding boxes · Confidence scores · Source model          │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────────┐
│                   DINOv2 EMBEDDER                                   │
│                                                                     │
│   Each detected tree → cropped → DINOv2 forward pass               │
│   CLS token extracted → L2 normalised → 384-dim fingerprint        │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────────┐
│                   RE-ID ENGINE                                      │
│                                                                     │
│   New tree vs database  →  cosine similarity  →  match/no-match    │
│   similarity ≥ 0.80     →  same tree, reuse ID                     │
│   similarity < 0.80     →  new tree, assign new ID                 │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────────┐
│                      OUTPUT LAYER                                   │
│                                                                     │
│   Annotated image  ·  JSON report  ·  Tree database  ·  Crops      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 How Re-Identification Works

Traditional image matching looks for exact pixel matches — useless across seasons
or angles. This system uses **semantic visual similarity**:

```
Traditional matching:
  Visit 1 tree image  →  pixel comparison  →  fails across seasons

This system:
  Visit 1 tree image  →  DINOv2  →  [0.21, 0.85, 0.13, ...]  384 numbers
  Visit 2 tree image  →  DINOv2  →  [0.22, 0.83, 0.14, ...]  384 numbers
                                              ↓
                              cosine similarity = 0.94  →  SAME TREE ✅
```

### Why DINOv2 over color-based approaches?

| Approach             | Summer | Winter         | Different angle | Works?  |
| -------------------- | ------ | -------------- | --------------- | ------- |
| Color matching       | ✅     | ❌ (no leaves) | ❌              | No      |
| Histogram similarity | ✅     | ❌             | ❌              | No      |
| DINOv2 embeddings    | ✅     | ✅             | ✅              | **Yes** |

DINOv2 was trained on 142 million images using self-supervised learning.
It learned **structural features** — bark texture, crown silhouette, branch patterns —
not seasonal color. A bare winter oak and a full summer oak produce similar embeddings
because the underlying structure is preserved.

---

## 🧩 Core Concepts

### Visual Embeddings

An embedding converts an image into a list of numbers capturing its visual meaning.
Similar-looking trees produce similar embeddings — enabling mathematical comparison.

```
Summer oak image  →  [0.21, 0.85, 0.13, ...]  ← 384 numbers
Winter oak image  →  [0.22, 0.83, 0.14, ...]  ← very similar!
Random building   →  [0.91, 0.12, 0.74, ...]  ← very different
```

Model: `facebook/dinov2-small` — produces 384-dimensional L2-normalised vectors.

### Cosine Similarity

Measures the angle between two embedding vectors — direction represents meaning,
not magnitude.

```
similarity = dot_product(embedding_A, embedding_B)
           = 1.0   →  identical trees
           = 0.90+ →  very likely same tree
           = 0.80  →  default match threshold
           = 0.70  →  possible match (cross-season)
           = 0.50  →  different trees
```

### Dual-Gateway Detection

Ground-level and aerial images are completely different visual domains.
One model cannot handle both reliably.

```
Ground photo (sky visible, trees as vertical objects)
    → YOLOv8n fine-tuned on 1,200 ground tree images

Drone photo (no sky, trees as circular crowns from above)
    → DeepForest trained on 10,000+ NEON aerial images
```

### Auto-Mode Routing

```python
sky_ratio   = blue/grey pixels in top 25% of image
green_ratio = green pixels across whole image

if sky_ratio < 0.12 and green_ratio > 0.30:
    → DRONE gateway
else:
    → GROUND gateway
```

---

## 📁 Project Structure

```
tree-reid-sanat-sinha/
│
├── config/
│   └── settings.yaml              # Central config: thresholds, model paths, output
│
├── src/
│   ├── detector.py                # Dual-gateway detection engine
│   ├── embedder.py                # DINOv2 visual fingerprint extractor
│   ├── matcher.py                 # Cosine similarity matching engine
│   ├── reid_engine.py             # Re-identification orchestrator
│   ├── tree_database.py           # Persistent tree registry
│   ├── id_assigner.py             # Unique tree ID generator
│   ├── multi_image.py             # Multi-image batch processor
│   ├── phase2_pipeline.py         # Phase 2 full pipeline
│   ├── phase3_pipeline.py         # Phase 3 cross-image matching
│   ├── phase3_visualizer.py       # Side-by-side match visualization
│   ├── phase4_pipeline.py         # Phase 4 video orchestration
│   ├── video_processor.py         # Frame extraction and tracking
│   ├── visualizer.py              # Bounding box annotation
│   ├── utils.py                   # Shared utilities
│   └── trackers/
│       ├── __init__.py            # Tracker registry
│       ├── base_tracker.py        # Abstract tracker interface
│       ├── botsort_tracker.py     # BoT-SORT implementation
│       └── bytetrack_tracker.py   # ByteTrack implementation
│
├── tools/
│   └── sam3_auto_annotate.py      # SAM 3 auto-labeling tool
│
├── main.py                        # Phase 1: detection + counting
├── phase2_run.py                  # Phase 2: detection + ID assignment
├── phase3_run.py                  # Phase 3: cross-image matching
├── phase4_run.py                  # Phase 4: video tracking
├── train.py                       # YOLOv8 fine-tuning script
├── requirements.txt               # Python dependencies
└── sample_outputs/                # Example outputs
    ├── sample_match.jpg           # Side-by-side match visualization
    └── sample_report.json         # Example JSON match report
```

> **Note:** `models/`, `database/`, `datasets/`, and `outputs/` are not included.
> See Installation section for setup.

---

## ⚙️ Installation and Setup

### Prerequisites

| Tool   | Version | Download    |
| ------ | ------- | ----------- |
| Python | 3.10+   | python.org  |
| Git    | Any     | git-scm.com |

### 1. Clone and setup

```bash
git clone https://github.com/SanatSinha19/tree-reidentification.git
cd tree-reidentification/submissions/tree-reid-sanat-sinha
```

### 2. Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
# Core detection and tracking
pip install ultralytics==8.2.0
pip install deepforest

# PyTorch CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Vision and processing
pip install opencv-python numpy Pillow matplotlib PyYAML scipy

# DINOv2 embeddings
pip install transformers accelerate

# Video tracking
pip install lap
```

### 4. Download model weights

On first run the system automatically downloads:

- `DeepForest` weights from HuggingFace (~130MB, once only)
- `DINOv2-small` weights from HuggingFace (~100MB, once only)

For ground-level detection you need the fine-tuned YOLOv8 model.
Either train it yourself (see Training section) or contact the author.

### 5. Configure settings

Edit `config/settings.yaml`:

```yaml
model:
  name: "tree_ground.pt" # your ground model weights
  path: "models/"
detection:
  confidence_threshold: 0.20 # lower = more detections
  iou_threshold: 0.30
  image_size: 1280
reid:
  similarity_threshold: 0.80 # lower = more matches across visits
```

---

## 🚀 Running the System

### Phase 1 — Detect and count trees in one image

```bash
python main.py --image path/to/tree.jpg
python main.py --image drone_survey.png --mode drone
python main.py --image ground_photo.jpg --mode ground --show
```

### Phase 2 — Detect, assign unique IDs, store fingerprints

```bash
python phase2_run.py --image path/to/tree.jpg
```

### Phase 3 — Compare two visit images (core re-ID)

```bash
# Compare visit 1 and visit 2
python phase3_run.py --images visit1.jpg visit2.jpg

# With explicit modes per image
python phase3_run.py --images drone.png ground.jpg --modes drone ground

# Tune similarity threshold
python phase3_run.py --images visit1.jpg visit2.jpg --threshold 0.75
```

### Phase 4 — Video tracking

```bash
python phase4_run.py --video survey_video.mp4 --mode drone
python phase4_run.py --video ground_video.mp4 --tracker bytetrack --frame-skip 5
```

### Training your own model

```bash
# Prepare dataset in YOLOv8 format, then:
python train.py --data datasets/your-dataset/data.yaml --epochs 50
```

---

## 📖 Phase-by-Phase Guide

### Phase 1 — Tree Detection and Counting

**Goal:** Find all trees in an image and count them.  
**Output:** Annotated image with bounding boxes + JSON report  
**Models:** YOLOv8n (ground) + DeepForest (aerial)

### Phase 2 — Tree Identification

**Goal:** Assign a unique persistent ID to each detected tree and store its visual fingerprint.  
**Output:** Annotated image with tree IDs + `database/tree_database.json` + `database/embeddings.npy`

### Phase 3 — Cross-Visit Re-Identification ⭐

**Goal:** Given images from different visits, determine which trees are the same physical tree.  
**Output:** Side-by-side match visualization + JSON report with similarity scores  
**This is the core of the FloCard challenge solution.**

### Phase 4 — Video Tracking

**Goal:** Track individual trees frame-by-frame across a drone survey video.  
**Output:** Annotated MP4 video + tracking report JSON

---

## 📥 Input and Output

| Stage     | Input                  | Output                              |
| --------- | ---------------------- | ----------------------------------- |
| Detection | Image file (.jpg/.png) | Bounding boxes + confidence scores  |
| Embedding | Cropped tree region    | 384-dim float32 numpy vector        |
| Matching  | Two embedding lists    | Similarity scores + match decisions |
| Phase 3   | 2+ image paths         | Match visualization + JSON report   |
| Phase 4   | Video file             | Annotated video + tracking report   |

### JSON Report Format

```json
{
  "timestamp": "2026-05-15T09:48:25",
  "images_processed": ["visit1.jpg", "visit2.jpg"],
  "total_detections": 6,
  "unique_trees": 4,
  "duplicate_trees": 2,
  "similarity_threshold": 0.8,
  "matched_pairs": [
    {
      "tree_id_a": "TREE-0001",
      "tree_id_b": "TREE-0005",
      "similarity": 0.9134,
      "image_a": "visit1.jpg",
      "image_b": "visit2.jpg"
    }
  ]
}
```

---

## 🖼️ Sample Output

See `sample_outputs/` folder for:

- `sample_match.jpg` — side-by-side visualization with colour-coded matched trees
- `sample_report.json` — full JSON with similarity scores and match decisions

Matched trees are shown in the same colour across both images.
Unmatched trees each get a unique colour.

---

## 🤖 Models Used

### YOLOv8n (Ground — fine-tuned)

- Base: `yolov8n.pt` pretrained on COCO (80 classes)
- Fine-tuned on 1,200 labeled ground-level tree images from Roboflow
- 50 training epochs on CPU
- **Final mAP50: 0.905 · Precision: 0.873 · Recall: 0.818**
- Includes bare winter trees, autumn foliage, summer canopy — season aware

### DeepForest

- ResNet-50 backbone trained on NEON ecological survey data
- 10,000+ annotated aerial tree crown images
- Detects individual tree crowns from overhead perspective
- Used for all static drone/aerial images

### DINOv2-small (facebook/dinov2-small)

- Vision Transformer trained on 142 million images (self-supervised)
- Embedding dimension: 384
- Learns structural features: bark texture, crown shape, branch patterns
- Season-invariant: does not rely on leaf color

### BoT-SORT / ByteTrack

- Built into Ultralytics YOLOv8
- CPU-compatible, zero additional installation
- BoT-SORT: standard videos
- ByteTrack: dense plantation footage with occlusion

---

## ⚠️ Assumptions and Limitations

**Works well when:**

- Tree crown is clearly visible and not heavily occluded
- At least part of the trunk or canopy is in frame
- Images are taken from a similar altitude (both drone or both ground)

**Known limitations:**

- Cross-perspective matching (ground photo vs aerial of same tree) is unreliable
- Very close-up bark-only shots may not embed well
- Dense overlapping canopies may cause missed or merged detections
- Models trained on general datasets — region-specific fine-tuning improves accuracy
- GPS/metadata not used — purely vision-based matching

**Similarity threshold guide:**

| Threshold | Behaviour                                        |
| --------- | ------------------------------------------------ |
| 0.85+     | Only very confident matches                      |
| 0.80      | Default — good balance (recommended)             |
| 0.75      | More matches, slight increase in false positives |
| 0.70      | Cross-season matching                            |

---

## 🔮 Future Roadmap

- **FAISS indexing** — fast similarity search across 10,000+ tree databases
- **GPS-assisted matching** — coarse location filter before visual comparison
- **DINOv2 metric learning** — fine-tune on same-tree visit pairs for higher accuracy
- **SAM 3 auto-annotation** — auto-label new drone images for continuous model improvement
- **FairMOT integration** — GPU-based multi-object tracking for real-time video
- **Web interface** — browser-based tool for field reviewers
- **Tree species identification** — classify species from DINOv2 features

---

## 📦 Dependencies Summary

```
ultralytics          # YOLOv8 detection and tracking
deepforest           # Aerial tree crown detection
torch torchvision    # PyTorch CPU inference
transformers         # DINOv2 embeddings
opencv-python        # Image processing
numpy                # Embedding matrix operations
Pillow               # Image format handling
PyYAML               # Config file parsing
scipy                # Scientific computing
lap                  # Video tracker dependency
matplotlib           # Visualization utilities
accelerate           # HuggingFace model acceleration
```

---

Built with ❤️ for the FloCard Tree Re-Identification Challenge  
If this project helped you, consider giving it a ⭐
