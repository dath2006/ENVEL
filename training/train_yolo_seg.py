"""
Train YOLOv8-Seg model on ReCoDeWaste dataset for C&D waste segmentation.

This script trains a segmentation model that outputs:
- Object class (AGG, CDB, HPL, MTL, SPL, TIM)
- Precise instance mask for each object

The masks can then be used for:
- Area/dimension calculation
- Color variance analysis (contamination check)
- Edge straightness analysis (structural integrity)
"""
from ultralytics import YOLO
from pathlib import Path
import os


def train_yolo_seg(
    data_yaml: str,
    model_size: str = "l",  # n, s, m, l, x
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "0",  # GPU device, use "cpu" for CPU
    project: str = None,
    name: str = "recodewaste_seg"
):
    """
    Train YOLOv8-Seg model.
    
    Args:
        data_yaml: Path to data.yaml file
        model_size: Model size (n=nano, s=small, m=medium, l=large, x=extra-large)
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: GPU device ID or "cpu"
        project: Output project directory
        name: Experiment name
    """
    # Set default project path
    if project is None:
        project = r"D:\ENVEL\runs\segment"
    
    os.makedirs(project, exist_ok=True)
    
    # Load pretrained YOLOv8-Seg model
    model_name = f"yolov8{model_size}-seg.pt"
    print(f"Loading pretrained model: {model_name}")
    
    model = YOLO(model_name)
    
    # Train
    print(f"\nStarting training...")
    print(f"  Data: {data_yaml}")
    print(f"  Epochs: {epochs}")
    print(f"  Image Size: {imgsz}")
    print(f"  Batch Size: {batch}")
    print(f"  Device: {device}")
    print(f"  Output: {project}/{name}")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        # Augmentation settings
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        # Save settings
        save=True,
        save_period=10,  # Save every 10 epochs
        plots=True,
        # Optimization
        patience=20,  # Early stopping patience
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
    )
    
    # Print results
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"Best model saved at: {project}/{name}/weights/best.pt")
    print(f"Last model saved at: {project}/{name}/weights/last.pt")
    
    return results


def validate_model(model_path: str, data_yaml: str):
    """
    Validate trained model on test set.
    """
    model = YOLO(model_path)
    
    metrics = model.val(
        data=data_yaml,
        split="test",
        save_json=True,
        plots=True
    )
    
    print("\nValidation Results:")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  Mask mAP50-95: {metrics.seg.map:.4f}")
    print(f"  Mask mAP50: {metrics.seg.map50:.4f}")
    
    return metrics


def export_model(model_path: str, format: str = "onnx"):
    """
    Export trained model to different formats.
    """
    model = YOLO(model_path)
    model.export(format=format)


if __name__ == "__main__":
    # Training configuration
    DATA_YAML = r"D:\ENVEL\datasets\recodewaste\data.yaml"
    
    # Check if we're on a machine with GPU
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("WARNING: Training on CPU will be very slow!")
        print("Consider using Google Colab for GPU training.")
        user_input = input("Continue on CPU? (y/n): ")
        if user_input.lower() != 'y':
            print("Exiting. Use Google Colab or a GPU machine for faster training.")
            exit()
    
    # Train model
    train_yolo_seg(
        data_yaml=DATA_YAML,
        model_size="m",  # Use medium model to fit in 6GB VRAM
        epochs=100,
        imgsz=640,
        batch=4,  # Reduced for 6GB GPU
        device=device
    )
