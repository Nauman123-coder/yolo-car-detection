# Autonomous Driving: Car Detection with YOLO

Real-time **car detection** using the **YOLO (You Only Look Once)** algorithm — built for **self-driving car perception**. This project implements **core object detection components from scratch** and runs inference on real road images using a **pre-trained YOLO model**.

---

## Overview

This project walks through a **complete YOLO pipeline** for detecting cars in images captured from a moving vehicle. From raw image input to final bounding boxes — everything is implemented and visualized.

**Key Goals Achieved:**
- Understand YOLO’s **encoding mechanism** (19×19 grid, 5 anchor boxes, 85 values per box)
- Implement **Intersection over Union (IoU)** and **Non-Max Suppression (NMS)**
- Filter predictions using **confidence thresholds**
- Run **pre-trained YOLOv2** on real-world driving footage

---

## Dataset

- **Source:** [drive.ai](https://www.drive.ai/) (Silicon Valley road footage)
- **Format:** Real images from a front-mounted car camera
- **Resolution:** Original: `720×1280` → Resized to `608×608` for YOLO
- **Annotations:** Bounding boxes around **cars, buses, traffic lights**, etc.
- **Sample Input:** `images/test.jpg` → Output saved in `out/`

---

## Model: YOLO (You Only Look Once)

- **Architecture:** Deep CNN → Outputs `(19, 19, 5, 85)` tensor
- **Input Size:** `608×608×3`
- **Pre-trained Weights:** Loaded from `model_data/` (YOLOv2 converted to Keras)
- **Classes:** 80 COCO classes (focus on `car`, `bus`, `truck`, etc.)
- **Anchors:** 5 predefined anchor boxes from `model_data/yolo_anchors.txt`

> **One forward pass = all detections!**

---

## Core Implementations

### 1. **YOLO Output Decoding**
- Convert `(box_xy, box_wh)` → corner coordinates `(x1, y1, x2, y2)`
- Rescale boxes back to original image size

### 2. **Filtering with Class Scores**
```python
scores, boxes, classes = yolo_filter_boxes(...)
