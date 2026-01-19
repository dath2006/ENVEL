import sys
import os
import cv2
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from ml.inference.pipeline import get_pipeline

def test_pipeline_integration():
    print("Testing Pipeline Integration with new WasteDetector...")
    
    pipeline = get_pipeline()
    
    if not pipeline.detector.model_loaded:
        print("FAIL: Pipeline initialized but detector model NOT loaded.")
        return

    print("PASS: Pipeline initialized and model loaded.")
    
    # Create valid dummy image (640x640x3)
    dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # Test process_image
    try:
        result = pipeline.process_image(dummy_image, use_simulation=False) 
        # Note: use_simulation arg might be ignored now inside WasteDetector, but pipeline still passes it.
        # We need to check if 'detections' key exists
        if "detections" in result:
             print(f"PASS: Pipeline processed image. Result keys: {result.keys()}")
        else:
             print(f"FAIL: Result missing 'detections' key. Result: {result}")
             
    except Exception as e:
        print(f"FAIL: Pipeline processing threw exception: {e}")

if __name__ == "__main__":
    test_pipeline_integration()
