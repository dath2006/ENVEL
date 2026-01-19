"""
Quick test script for YOLOv11-L model inference.
Tests the trained model on a sample image and saves annotated results.
"""
import sys
sys.path.insert(0, 'd:/ENVEL')

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import time

# Model and image paths
MODEL_PATH = r"d:\ENVEL\YOLOv11l (1).pt"
IMAGE_PATH = r"d:\ENVEL\test2.jpeg"
OUTPUT_PATH = r"d:\ENVEL\test_yolov11l_result.jpg"

def test_model():
    print("=" * 60)
    print("YOLOv11-L Model Test")
    print("=" * 60)
    
    # Load model
    print(f"\n[1] Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print(f"    Classes: {model.names}")
    
    # Load image
    print(f"\n[2] Loading image: {IMAGE_PATH}")
    image = cv2.imread(IMAGE_PATH)
    print(f"    Image shape: {image.shape}")
    
    # Run inference
    print(f"\n[3] Running inference...")
    start_time = time.time()
    results = model(image, conf=0.35, verbose=False)
    inference_time = time.time() - start_time
    print(f"    Inference time: {inference_time*1000:.1f}ms ({1/inference_time:.1f} FPS)")
    
    # Process results
    print(f"\n[4] Results:")
    result = results[0]
    boxes = result.boxes
    
    if boxes is not None and len(boxes) > 0:
        print(f"    Total detections: {len(boxes)}")
        
        # Count by class
        class_counts = {}
        for box in boxes:
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = result.names[cls_id]
            conf = float(box.conf[0].cpu().numpy())
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        print("\n    Detection breakdown:")
        for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"      - {cls_name}: {count}")
        
        # Draw annotations
        annotated = result.plot()
        cv2.imwrite(OUTPUT_PATH, annotated)
        print(f"\n[5] Saved annotated image to: {OUTPUT_PATH}")
    else:
        print("    No detections found!")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
    print("=" * 60)

if __name__ == "__main__":
    test_model()
