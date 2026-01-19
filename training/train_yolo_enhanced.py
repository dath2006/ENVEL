"""
Enhanced YOLO Training for C&D Waste Detection
Based on research recommendations for cluttered debris scenes.

Run on CamberCloud with GPU:
    python training/train_yolo_enhanced.py
"""
from ultralytics import YOLO
from pathlib import Path
import os
import torch


def train_yolo_enhanced(
    data_yaml: str = r"D:\ENVEL\datasets\recodewaste\data.yaml",
    model_base: str = "yolo11l-seg.pt",  # Use YOLO11-L for best accuracy
    epochs: int = 150,
    imgsz: int = 1280,  # Higher resolution for debris details
    batch: int = 4,     # Adjust based on GPU VRAM
    device: str = "0",
    project: str = None,
    name: str = "cdwaste_enhanced"
):
    """
    Train YOLO with research-backed augmentation for cluttered C&D scenes.
    
    Key improvements over default training:
    1. Aggressive mosaic + mixup for scene diversity
    2. Copy-paste augmentation for object variety
    3. Higher resolution (1280px) for small debris
    4. Multi-scale training for size invariance
    5. Longer training with patience
    """
    if project is None:
        project = r"D:\ENVEL\runs\segment"
    
    os.makedirs(project, exist_ok=True)
    
    print("=" * 60)
    print("Enhanced YOLO Training for C&D Waste")
    print("=" * 60)
    print(f"Model: {model_base}")
    print(f"Data: {data_yaml}")
    print(f"Resolution: {imgsz}px")
    print(f"Epochs: {epochs}")
    print("=" * 60)
    
    # Load pretrained model
    model = YOLO(model_base)
    
    # Research-backed augmentation settings
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        
        # === ENHANCED AUGMENTATION (Research-Recommended) ===
        # Mosaic: Combine 4 images for context diversity
        mosaic=1.0,
        
        # Mixup: Blend images for regularization (0.1-0.2 recommended)
        mixup=0.15,
        
        # Copy-paste: Paste objects from other images (key for debris variety)
        copy_paste=0.3,
        
        # Random erasing: Simulate occlusion (common in debris piles)
        erasing=0.4,
        
        # Geometric transforms for debris orientation
        degrees=45,        # Heavy rotation for random debris angles
        translate=0.2,     # Translation augmentation
        scale=0.9,         # Aggressive scaling (0.1x - 1.9x)
        shear=10,          # Shear for perspective variation
        perspective=0.001, # Slight perspective warp
        flipud=0.5,        # Vertical flip
        fliplr=0.5,        # Horizontal flip
        
        # Color augmentation for lighting variation
        hsv_h=0.015,       # Hue variation
        hsv_s=0.7,         # Saturation variation
        hsv_v=0.4,         # Value/brightness variation
        
        # === TRAINING OPTIMIZATION ===
        patience=30,       # Early stopping patience
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        
        # === LOSS WEIGHTS (favor mask quality) ===
        box=7.5,           # Box loss weight
        cls=0.5,           # Classification loss weight  
        dfl=1.5,           # DFL loss weight
        
        # === SAVING ===
        save=True,
        save_period=10,
        plots=True,
        
        # === HPC/HEADLESS OPTIMIZATION ===
        workers=0,         # Disable multiprocessing (reduces /tmp usage)
        cache=False,       # Don't cache images to disk
        
        # === MULTI-SCALE (simulated via scale augmentation) ===
        # Already handled by scale=0.9 above
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best model: {project}/{name}/weights/best.pt")
    
    return results


def train_multiscale(data_yaml: str = r"D:\ENVEL\datasets\recodewaste\data.yaml"):
    """
    Optional: Train two models at different scales and ensemble them.
    """
    print("Training at 640px resolution...")
    train_yolo_enhanced(
        data_yaml=data_yaml,
        imgsz=640,
        batch=8,
        name="cdwaste_640"
    )
    
    print("\nTraining at 1280px resolution...")
    train_yolo_enhanced(
        data_yaml=data_yaml,
        imgsz=1280,
        batch=2,
        name="cdwaste_1280"
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced YOLO Training")
    parser.add_argument("--data", default=r"D:\ENVEL\datasets\recodewaste\data.yaml")
    parser.add_argument("--model", default="yolo11l-seg.pt", help="Base model")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--multiscale", action="store_true", help="Train at multiple scales")
    
    args = parser.parse_args()
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: No GPU detected!")
    
    if args.multiscale:
        train_multiscale(args.data)
    else:
        train_yolo_enhanced(
            data_yaml=args.data,
            model_base=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device
        )
