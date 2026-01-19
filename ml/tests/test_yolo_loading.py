import sys
import os
import cv2
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from ml.models.yolo_detector import YOLODetector

def test_yolo_loading():
    print("Testing YOLODetector integration...")
    
    # Check if weights exist
    weights_path = Path(r"d:\ENVEL\ml\models\weights\YOLOv11l.pt")
    if not weights_path.exists():
        print(f"SKIPPING EVALUATION: Model weights not found at {weights_path}")
        print("Please download the model from Zenodo (17447590) and place it there.")
        return
    
    detector = YOLODetector()
    
    if detector.model is None:
        print("FAIL: Model failed to load.")
        return

    print("PASS: Model loaded successfully.")
    
    # Create valid dummy image (640x640x3)
    dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # Dry run inference
    try:
        detections = detector.detect(dummy_image)
        print(f"PASS: Inference successful. Found {len(detections)} detections (expected ~0 for black image).")
    except Exception as e:
        print(f"FAIL: Inference threw an exception: {e}")

if __name__ == "__main__":
    test_yolo_loading()
