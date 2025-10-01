# Detection, Segmentation and Health Classification of Coffee Leaves in the Wild

**Detection → Cropping → SAM Segmentation → Classification (Healthy vs Affected)**

This repository provides a fully reproducible vision pipeline for analyzing coffee leaves in wild conditions:

1. **YOLOv8** detects coffee leaves in images.
2. 🪓 **Crops** are generated for each detected leaf.
3. **SAM (Segment Anything)** segments individual leaves, producing transparent PNGs.
4. A **ResNet classifier** labels leaves as **Healthy** or **Affected**.

🖥️ Works on **Windows**, **Linux**, and **macOS** with Python 3.10+  
⚙️ Supports **GPU (CUDA 11.8)** and **CPU-only** environments.

---

## ⚙️ Installation

```bash
git clone https://github.com/cosimani/coffee-leaf-health.git
cd coffee-leaf-health
python -m venv .venv
```

Activate the virtual environment:

- **Windows**:
  ```bash
  .venv\Scripts\activate
  ```
- **Linux/macOS**:
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

- For **CPU-only**:
  ```bash
  pip install -r requirements-cpu.txt
  ```

- For **GPU (CUDA)**:
  ```bash
  pip install -r requirements-gpu.txt
  ```

Check GPU availability:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 📂 Project Structure

```
coffee-leaf-health/
├─ configs/labels.yaml             # YOLOv8 class labels
├─ checkpoints/                    # SAM/ResNet model weights
├─ data/                           # YOLO and classifier datasets
├─ runs/                           # Output from detection/classification
├─ scripts/
│   ├─ pipeline/analyze_image.py
│   ├─ predict_and_crop_with_yolov8.py
│   ├─ segment/sam_segment_single_smallcrops.py
│   └─ classify/{train_resnet.py, predict_resnet.py}
└─ README.md
```

> Note: `data/` and `runs/` are in `.gitignore` — download datasets from the [Releases](https://github.com/cosimani/coffee-leaf-health/releases).

---

## 🧠 YOLOv8 Training

Train detection model:

```bash
python scripts/train_yolov8.py
```

Dataset available in the [Releases](https://github.com/cosimani/coffee-leaf-health/releases) section.

---

## ✂️ Prediction + Cropping

```bash
python scripts/predict_and_crop_with_yolov8.py   --weights checkpoints/yolov8_best.pt   --source data/yolo/images/test   --out_dir runs/crops   --conf 0.40
```

---

## 🪄 Leaf Segmentation with SAM

```bash
python scripts/segment/sam_segment_single_smallcrops.py   --input runs/crops   --output runs/sam   --checkpoint checkpoints/sam_vit_b_01ec64.pth   --model vit_b   --max_width 256   --min_area_frac 0.20
```

---

## 🧮 Health Classification (ResNet18)

Train:

```bash
python scripts/classify/train_resnet.py --data data/classify --epochs 20 --batch_size 32
```

Inference:

```bash
python scripts/classify/predict_resnet.py --weights checkpoints/resnet18_best.pt --input runs/sam --output runs/classified
```

---

## 🔁 Full Pipeline

```bash
python scripts/pipeline/analyze_image.py   --dir data/yolo/images/test   --yolo_weights checkpoints/yolov8_best.pt   --clf_weights checkpoints/resnet18_best.pt   --out_dir runs/pipeline   --yolo_imgsz 960   --yolo_conf 0.40   --save_crops   --save_sam   --sam_checkpoint checkpoints/sam_vit_b_01ec64.pth   --sam_model vit_b   --sam_max_width 256   --sam_min_area_frac 0.20   --separate_by_class
```

**Output:**
- Count of detected leaves  
- Classification results: Healthy vs Affected  
- Annotated images + CSV in `runs/pipeline/`

---

## 🧾 Citation

If you use this code or dataset, please cite:

> Osimani, C. & Ruiz Martinez, W. (2025). *Detection, Segmentation and Health Classification of Coffee Leaves in the Wild*. Proceedings of the 7th International Conference on Soft Computing and Its Engineering Applications (icSoftComp 2025).

---

## ✨ Credits

- **YOLOv8** → [Ultralytics](https://github.com/ultralytics/ultralytics)  
- **SAM** → [Meta AI Segment Anything](https://github.com/facebookresearch/segment-anything)  
- **Classifier** → ResNet18