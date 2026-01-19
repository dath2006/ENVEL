"""
Test the full Single-Model Inference Pipeline.
Verifies:
1. WasteDetector loading (Single YOLOv11l)
2. Mask Extraction
3. New Mask Grading Logic (MaskAnalyzer)
"""
import sys
import logging
import json
import cv2
import numpy as np
from pathlib import Path
from ml.inference.pipeline import InferencePipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(levelname)s - %(message)s')

def test_pipeline(image_path: str):
    print(f"\n{'='*60}")
    print(f"Testing Pipeline on: {image_path}")
    print(f"{'='*60}")
    
    # Check image
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        return

    # Initialize Pipeline
    try:
        pipeline = InferencePipeline()
        print("✅ InferencePipeline initialized successfully.")
    except Exception as e:
        print(f"❌ Failed to initialize pipeline: {e}")
        return

    # Load Image
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Failed to load image with OpenCV.")
        return
        
    # Run Process
    try:
        print("Running process_image()...")
        result = pipeline.process_image(image)
        print("✅ Inference completed.")
        
        # Analyze Results
        detections = result["detections"]
        summary = result["summary"]
        
        print(f"\nSummary: {summary}")
        print(f"Total Detections: {len(detections)}")
        
        for i, det in enumerate(detections):
            print(f"\n--- Detection {i+1} ---")
            print(f"Class: {det['waste_type'].upper()}")
            print(f"Confidence: {det['detection_confidence']:.2f}")
            print(f"Grade: {det['grade']}")
            print(f"Action: {det['action']}")
            print(f"Reason: {det['description']}")
            
            # Print Analysis Details if available
            if det.get("analysis"):
                print("Analysis:")
                for k, v in det["analysis"].items():
                    print(f"  - {k}: {v}")
            else:
                print("Analysis: N/A (No mask?)")
                
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        img_path = r"d:\ENVEL\test.jpeg"
    else:
        img_path = sys.argv[1]
        
    test_pipeline(img_path)
