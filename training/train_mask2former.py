"""
Mask2Former Setup and Training for C&D Waste Segmentation
Provides better boundary detection than YOLO for overlapping debris.

Prerequisites:
    pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html
    pip install timm

Run on CamberCloud:
    python training/train_mask2former.py --setup    # First time setup
    python training/train_mask2former.py --train    # Start training
"""
import os
import json
import shutil
from pathlib import Path
import argparse


def check_detectron2():
    """Check if Detectron2 is installed."""
    try:
        import detectron2
        print(f"✅ Detectron2 version: {detectron2.__version__}")
        return True
    except ImportError:
        print("❌ Detectron2 not installed!")
        print("\nInstall with:")
        print("  pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html")
        return False


def convert_yolo_to_coco(
    yolo_data_yaml: str = r"D:\ENVEL\datasets\recodewaste\data.yaml",
    output_dir: str = r"D:\ENVEL\datasets\recodewaste_coco"
):
    """
    Convert YOLO segmentation format to COCO format for Detectron2/Mask2Former.
    """
    import yaml
    import cv2
    import numpy as np
    from datetime import datetime
    
    print("Converting YOLO dataset to COCO format...")
    
    # Load YOLO config
    with open(yolo_data_yaml) as f:
        yolo_config = yaml.safe_load(f)
    
    base_path = Path(yolo_config['path'])
    classes = yolo_config['names']
    
    # COCO template
    def create_coco_template():
        return {
            "info": {
                "description": "C&D Waste Segmentation Dataset",
                "version": "1.0",
                "year": 2025,
                "date_created": datetime.now().isoformat()
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i + 1, "name": name, "supercategory": "waste"}
                for i, name in enumerate(classes)
            ]
        }
    
    os.makedirs(output_dir, exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        images_dir = base_path / f"images/{split}"
        labels_dir = base_path / f"labels/{split}"
        
        if not images_dir.exists():
            print(f"  Skipping {split}: not found")
            continue
        
        print(f"  Processing {split}...")
        
        coco_data = create_coco_template()
        annotation_id = 1
        
        # Copy images
        out_images = Path(output_dir) / split
        out_images.mkdir(exist_ok=True)
        
        for img_path in images_dir.glob("*.[jJ][pP][gG]"):
            # Read image for dimensions
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            image_id = len(coco_data["images"]) + 1
            
            # Copy image
            shutil.copy(img_path, out_images / img_path.name)
            
            coco_data["images"].append({
                "id": image_id,
                "file_name": img_path.name,
                "width": w,
                "height": h
            })
            
            # Parse YOLO label
            label_path = labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        
                        cls_id = int(parts[0])
                        # YOLO polygon format: cls x1 y1 x2 y2 ... xn yn
                        coords = list(map(float, parts[1:]))
                        
                        # Convert normalized to pixel coordinates
                        segmentation = []
                        for i in range(0, len(coords), 2):
                            segmentation.extend([
                                coords[i] * w,
                                coords[i + 1] * h
                            ])
                        
                        # Calculate bounding box
                        xs = segmentation[0::2]
                        ys = segmentation[1::2]
                        x_min, x_max = min(xs), max(xs)
                        y_min, y_max = min(ys), max(ys)
                        bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
                        area = (x_max - x_min) * (y_max - y_min)
                        
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": cls_id + 1,  # COCO is 1-indexed
                            "segmentation": [segmentation],
                            "area": area,
                            "bbox": bbox,
                            "iscrowd": 0
                        })
                        annotation_id += 1
        
        # Save COCO JSON
        json_path = Path(output_dir) / f"{split}.json"
        with open(json_path, 'w') as f:
            json.dump(coco_data, f)
        
        print(f"    Images: {len(coco_data['images'])}")
        print(f"    Annotations: {len(coco_data['annotations'])}")
        print(f"    Saved: {json_path}")
    
    print("\n✅ COCO conversion complete!")
    return output_dir


def create_mask2former_config(
    output_dir: str = r"D:\ENVEL\datasets\recodewaste_coco",
    num_classes: int = 7
):
    """Generate Detectron2 config for Mask2Former training."""
    
    config = f'''
# Mask2Former Config for C&D Waste Segmentation
# Based on Swin-T backbone for good speed/accuracy tradeoff

_BASE_: "Base-COCO-InstanceSegmentation.yaml"

MODEL:
  META_ARCHITECTURE: "MaskFormer"
  SEM_SEG_HEAD:
    NAME: "MaskFormerHead"
    IN_FEATURES: ["res2", "res3", "res4", "res5"]
    NUM_CLASSES: {num_classes}
    IGNORE_VALUE: 255
    COMMON_STRIDE: 4
    LOSS_WEIGHT: 1.0
    CONVS_DIM: 256
    MASK_DIM: 256
    NORM: "GN"
  
  MASK_FORMER:
    TRANSFORMER_DECODER_NAME: "MultiScaleMaskedTransformerDecoder"
    TRANSFORMER_IN_FEATURE: "multi_scale_pixel_decoder"
    DEEP_SUPERVISION: True
    NO_OBJECT_WEIGHT: 0.1
    CLASS_WEIGHT: 2.0
    MASK_WEIGHT: 5.0
    DICE_WEIGHT: 5.0
    HIDDEN_DIM: 256
    NUM_OBJECT_QUERIES: 100
    NHEADS: 8
    DROPOUT: 0.0
    DIM_FEEDFORWARD: 2048
    ENC_LAYERS: 0
    DEC_LAYERS: 6
    PRE_NORM: False
    ENFORCE_INPUT_PROJ: False
    SIZE_DIVISIBILITY: 32
    TRAIN_NUM_POINTS: 12544
    OVERSAMPLE_RATIO: 3.0
    IMPORTANCE_SAMPLE_RATIO: 0.75

  SWIN:
    EMBED_DIM: 96
    DEPTHS: [2, 2, 6, 2]
    NUM_HEADS: [3, 6, 12, 24]
    WINDOW_SIZE: 7
    APE: False
    DROP_PATH_RATE: 0.3
    PATCH_NORM: True
    PRETRAIN_IMG_SIZE: 224

  BACKBONE:
    NAME: "D2SwinTransformer"

  PIXEL_MEAN: [123.675, 116.280, 103.530]
  PIXEL_STD: [58.395, 57.120, 57.375]

DATASETS:
  TRAIN: ("cdwaste_train",)
  TEST: ("cdwaste_val",)

SOLVER:
  IMS_PER_BATCH: 4
  BASE_LR: 0.0001
  STEPS: (60000, 80000)
  MAX_ITER: 90000
  WARMUP_FACTOR: 1.0
  WARMUP_ITERS: 10
  WEIGHT_DECAY: 0.05

INPUT:
  IMAGE_SIZE: 1024
  MIN_SCALE: 0.1
  MAX_SCALE: 2.0
  FORMAT: "RGB"
  DATASET_MAPPER_NAME: "mask_former_instance"

OUTPUT_DIR: "{output_dir}/mask2former_output"
'''
    
    config_path = Path(output_dir) / "mask2former_config.yaml"
    with open(config_path, 'w') as f:
        f.write(config)
    
    print(f"✅ Config saved: {config_path}")
    return str(config_path)


def train_mask2former(config_path: str, resume: bool = False):
    """Train Mask2Former model."""
    if not check_detectron2():
        return
    
    from detectron2.engine import DefaultTrainer
    from detectron2.config import get_cfg
    from detectron2 import model_zoo
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import load_coco_json
    
    print("Starting Mask2Former training...")
    
    # Register dataset
    coco_dir = Path(config_path).parent
    for split in ["train", "val"]:
        name = f"cdwaste_{split}"
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
        
        DatasetCatalog.register(
            name,
            lambda s=split: load_coco_json(
                str(coco_dir / f"{s}.json"),
                str(coco_dir / s),
                name
            )
        )
        MetadataCatalog.get(name).set(
            thing_classes=['cdw', 'aggregate', 'cardboard', 'hard plastic', 'metal', 'soft plastic', 'timber']
        )
    
    # Load config
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.merge_from_file(config_path)
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    
    if resume:
        cfg.MODEL.WEIGHTS = str(coco_dir / "mask2former_output" / "model_final.pth")
    
    # Train
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=resume)
    trainer.train()
    
    print("✅ Training complete!")


def setup_environment():
    """Setup all required dependencies."""
    import subprocess
    import sys
    
    print("Setting up Mask2Former environment...")
    
    # Install detectron2
    subprocess.run([
        sys.executable, "-m", "pip", "install",
        "detectron2", "-f",
        "https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html"
    ])
    
    # Install additional deps
    subprocess.run([sys.executable, "-m", "pip", "install", "timm"])
    
    print("✅ Environment setup complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mask2Former for C&D Waste")
    parser.add_argument("--setup", action="store_true", help="Install dependencies")
    parser.add_argument("--convert", action="store_true", help="Convert YOLO to COCO format")
    parser.add_argument("--train", action="store_true", help="Start training")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--data", default=r"D:\ENVEL\datasets\recodewaste\data.yaml")
    parser.add_argument("--output", default=r"D:\ENVEL\datasets\recodewaste_coco")
    
    args = parser.parse_args()
    
    if args.setup:
        setup_environment()
    
    if args.convert:
        convert_yolo_to_coco(args.data, args.output)
        create_mask2former_config(args.output, num_classes=7)
    
    if args.train:
        config_path = Path(args.output) / "mask2former_config.yaml"
        train_mask2former(str(config_path), resume=args.resume)
