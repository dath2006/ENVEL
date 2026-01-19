# Training Scripts for CamberCloud

Follow these steps to train improved models on CamberCloud.

## Prerequisites

Upload your dataset to CamberCloud:
```bash
# Your dataset should be at:
# /path/to/datasets/recodewaste/
#   ├── data.yaml
#   ├── images/
#   │   ├── train/
#   │   ├── val/
#   │   └── test/
#   └── labels/
#       ├── train/
#       ├── val/
#       └── test/
```

## Option 1: Enhanced YOLO Training (Recommended First)

### Install dependencies
```bash
pip install ultralytics torch torchvision
```

### Run training
```bash
# Basic training (1280px, 150 epochs)
python training/train_yolo_enhanced.py \
    --data datasets/recodewaste/data.yaml \
    --model yolo11l-seg.pt \
    --epochs 150 \
    --imgsz 1280 \
    --batch 4

# Multi-scale training (trains at 640 AND 1280)
python training/train_yolo_enhanced.py \
    --data datasets/recodewaste/data.yaml \
    --multiscale
```

### Expected improvements
- Better detection of small debris
- Reduced overlapping boxes (copy-paste augmentation)
- More robust to rotation/orientation
- Estimated training time: 4-8 hours on V100

---

## Option 2: Mask2Former Training (Best Quality)

### Step 1: Install dependencies
```bash
python training/train_mask2former.py --setup
```

### Step 2: Convert dataset to COCO format
```bash
python training/train_mask2former.py --convert \
    --data datasets/recodewaste/data.yaml \
    --output datasets/recodewaste_coco
```

### Step 3: Train
```bash
python training/train_mask2former.py --train \
    --output datasets/recodewaste_coco
```

### Expected improvements
- Much better boundary detection
- Better handling of overlapping objects
- Higher quality masks
- Estimated training time: 12-24 hours on V100

---

## After Training

Copy the trained weights back:
```bash
# YOLO
scp cambercloud:/path/runs/segment/cdwaste_enhanced/weights/best.pt ./model/

# Mask2Former  
scp cambercloud:/path/datasets/recodewaste_coco/mask2former_output/model_final.pth ./model/
```

Then update your config to use the new model:
```python
# In config/settings.py or .env
DETECTION_MODE = "segmentation"  # or create new mode
```
