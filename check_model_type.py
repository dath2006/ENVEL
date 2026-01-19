"""
Quick test to check YOLO model type and capabilities.
"""
from ultralytics import YOLO
import sys

MODEL_PATH = r"d:\ENVEL\model\yolov11l_cdwaste_1280.pt"

def check_model():
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    
    print(f"\n{'='*50}")
    print("MODEL INFO")
    print(f"{'='*50}")
    print(f"Task: {model.task}")
    print(f"Model type: {type(model.model).__name__}")
    print(f"Classes: {model.names}")
    
    # Check if segmentation model
    if model.task == "segment":
        print("\n✓ This is a SEGMENTATION model (has masks)")
    elif model.task == "detect":
        print("\n✗ This is a DETECTION model (bounding boxes only)")
    else:
        print(f"\n? Unknown task type: {model.task}")
    
    # Try a quick inference to see output structure
    print(f"\n{'='*50}")
    print("Quick inference test...")
    import numpy as np
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    results = model(dummy, verbose=False)
    result = results[0]
    
    print(f"Result has boxes: {result.boxes is not None}")
    print(f"Result has masks: {result.masks is not None}")
    
    if result.masks is not None:
        print("✓ Model produces segmentation masks!")
    else:
        print("✗ Model does NOT produce masks - detection only")

if __name__ == "__main__":
    check_model()
