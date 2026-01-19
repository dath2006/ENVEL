"""
Local Training Script for C&D Waste Classification
===================================================
Run on your RTX 4050 6GB laptop

Usage:
    python train_local.py

Prerequisites:
    pip install ultralytics torch torchvision
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch

# ==============================================
# CONFIGURATION - EDIT THESE
# ==============================================

# Path to your dataset (downloaded from Colab or prepared locally)
DATASET_PATH = Path("D:/ENVEL/training/dataset")  # Change this!

# If you have a checkpoint from Colab, set it here
RESUME_FROM = None  # e.g., "D:/ENVEL/training/last.pt"

# Model type: Use detection (not segmentation) since datasets are mixed
MODEL = "yolov8m.pt"  # Medium model for object detection

# Training settings optimized for 6GB VRAM
BATCH_SIZE = 8       # Reduce to 4 if OOM error
IMAGE_SIZE = 640     # Reduce to 512 if OOM error
WORKERS = 4          # Dataloader workers

# ==============================================
# CLASS DEFINITIONS
# ==============================================

CLASSES = {
    0: "brick_grade_a", 1: "brick_grade_b", 2: "brick_grade_c",
    3: "concrete_grade_a", 4: "concrete_grade_b", 5: "concrete_grade_c",
    6: "metal_grade_a", 7: "metal_grade_b", 8: "metal_grade_c",
    9: "wood_grade_a", 10: "wood_grade_b", 11: "wood_grade_c",
    12: "plastic_grade_a", 13: "plastic_grade_b", 14: "plastic_grade_c",
    15: "other"
}


def check_gpu():
    """Check GPU availability and memory"""
    if not torch.cuda.is_available():
        print("❌ CUDA not available! Training will be slow on CPU.")
        return False
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"✅ GPU: {gpu_name}")
    print(f"✅ VRAM: {gpu_mem:.1f} GB")
    
    # Clear cache
    torch.cuda.empty_cache()
    return True


def create_data_yaml(dataset_path: Path) -> Path:
    """Create data.yaml for the dataset"""
    yaml_content = f"""
path: {dataset_path}
train: images/train
val: images/val

names:
  0: brick_grade_a
  1: brick_grade_b
  2: brick_grade_c
  3: concrete_grade_a
  4: concrete_grade_b
  5: concrete_grade_c
  6: metal_grade_a
  7: metal_grade_b
  8: metal_grade_c
  9: wood_grade_a
  10: wood_grade_b
  11: wood_grade_c
  12: plastic_grade_a
  13: plastic_grade_b
  14: plastic_grade_c
  15: other
"""
    yaml_path = dataset_path / "data.yaml"
    yaml_path.write_text(yaml_content.strip())
    print(f"📝 Created {yaml_path}")
    return yaml_path


def train(resume: bool = False):
    """Run training"""
    print("\n" + "="*50)
    print("🏗️ C&D Waste Classification - Local Training")
    print("="*50 + "\n")
    
    # Check GPU
    has_gpu = check_gpu()
    
    # Adjust batch size for CPU
    batch = BATCH_SIZE if has_gpu else 4
    
    # Check dataset path
    if not DATASET_PATH.exists():
        print(f"\n❌ Dataset not found at: {DATASET_PATH}")
        print("\nOptions:")
        print("1. Download from Google Drive (if you saved it there)")
        print("2. Run the Colab notebook to prepare the dataset")
        print("3. Update DATASET_PATH in this script")
        return
    
    # Create data.yaml
    data_yaml = create_data_yaml(DATASET_PATH)
    
    # Check for train/val folders
    train_imgs = DATASET_PATH / "images" / "train"
    val_imgs = DATASET_PATH / "images" / "val"
    
    if not train_imgs.exists() or not val_imgs.exists():
        print(f"\n❌ Missing folders:")
        print(f"   Train: {train_imgs} - {'✅' if train_imgs.exists() else '❌'}")
        print(f"   Val: {val_imgs} - {'✅' if val_imgs.exists() else '❌'}")
        return
    
    train_count = len(list(train_imgs.glob("*")))
    val_count = len(list(val_imgs.glob("*")))
    print(f"\n📊 Dataset: {train_count} train, {val_count} val images")
    
    # Load model
    if RESUME_FROM and Path(RESUME_FROM).exists():
        print(f"\n📥 Resuming from: {RESUME_FROM}")
        model = YOLO(RESUME_FROM)
    else:
        print(f"\n📥 Loading pretrained: {MODEL}")
        model = YOLO(MODEL)
    
    # Output directory
    output_dir = Path("D:/ENVEL/training/runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Training
    print("\n🚀 Starting training...")
    print(f"   Batch size: {batch}")
    print(f"   Image size: {IMAGE_SIZE}")
    print(f"   Output: {output_dir}")
    print("\n" + "-"*50)
    
    try:
        results = model.train(
            data=str(data_yaml),
            epochs=150,
            imgsz=IMAGE_SIZE,
            batch=batch,
            
            # Optimizer
            optimizer='AdamW',
            cos_lr=True,
            patience=50,
            
            # Augmentations for waste detection
            mosaic=1.0,
            mixup=0.1,
            degrees=15.0,
            scale=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            
            # Memory optimization for 6GB VRAM
            amp=True,              # Mixed precision
            cache=False,           # Don't cache images in RAM
            workers=WORKERS,
            
            # Output
            project=str(output_dir),
            name='waste_grading',
            exist_ok=True,
            save_period=10,        # Save checkpoint every 10 epochs
            plots=True,
            
            # Resume if applicable
            resume=resume,
        )
        
        print("\n" + "="*50)
        print("✅ Training complete!")
        print(f"   Best model: {output_dir / 'waste_grading' / 'weights' / 'best.pt'}")
        print("="*50)
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n❌ OUT OF MEMORY!")
            print("\nTry these fixes:")
            print("1. Reduce BATCH_SIZE to 4 or 2")
            print("2. Reduce IMAGE_SIZE to 512 or 480")
            print("3. Close other GPU applications")
            print("\nThen run again.")
        else:
            raise


def validate():
    """Validate a trained model"""
    best_model = Path("D:/ENVEL/training/runs/waste_grading/weights/best.pt")
    
    if not best_model.exists():
        print(f"❌ No trained model found at: {best_model}")
        return
    
    model = YOLO(str(best_model))
    data_yaml = DATASET_PATH / "data.yaml"
    
    print("\n📊 Validating model...")
    results = model.val(data=str(data_yaml))
    
    print(f"\n✅ Results:")
    print(f"   mAP@50: {results.box.map50:.4f}")
    print(f"   mAP@50-95: {results.box.map:.4f}")


def export():
    """Export model to ONNX"""
    best_model = Path("D:/ENVEL/training/runs/waste_grading/weights/best.pt")
    
    if not best_model.exists():
        print(f"❌ No trained model found at: {best_model}")
        return
    
    model = YOLO(str(best_model))
    
    print("\n📦 Exporting to ONNX...")
    model.export(format='onnx', imgsz=640, simplify=True)
    print("✅ Exported!")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == "validate":
            validate()
        elif cmd == "export":
            export()
        elif cmd == "resume":
            train(resume=True)
        else:
            print(f"Unknown command: {cmd}")
            print("Usage: python train_local.py [train|validate|export|resume]")
    else:
        train()
