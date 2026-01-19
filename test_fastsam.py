"""Test FastSAM ensemble detector."""
import sys
import cv2
import os

# Set mode BEFORE importing pipeline/config
os.environ["DETECTION_MODE"] = "fastsam"

sys.path.insert(0, 'd:/ENVEL')

from ml.inference.pipeline import InferencePipeline
from config import settings

# Force setting updates if config already loaded
settings.DETECTION_MODE = "fastsam"

# Load user's concrete image or debug image
image_path = r"C:\Users\Sathi\.gemini\antigravity\brain\b2ff48f4-d1bb-4aeb-a9b7-d0dd98385a08\uploaded_image_1767202558157.jpg"
if not os.path.exists(image_path):
    # Try finding any jpg
    import glob
    jpgs = glob.glob("*.jpg")
    if jpgs:
        image_path = jpgs[0]

image = cv2.imread(image_path)

if image is None:
    print(f"Could not load image from {image_path}")
else:
    print(f"Loaded image: {image.shape}")
    
    # Initialize pipeline
    pipeline = InferencePipeline()
    
    # Run detection
    print("Running FastSAM Ensemble...")
    result = pipeline.process_image(image)
    
    print(f"\n{'='*60}")
    print(f"FASTSAM ENSEMBLE RESULTS")
    print(f"{'='*60}")
    print(f"Total detections: {result['summary']['total_items']}")
    
    print(f"\n--- Detections ---")
    for i, det in enumerate(result['detections'][:10]):
        print(f"\n{i+1}. {det['waste_type'].upper()}")
        print(f"   Confidence: {det['detection_confidence']:.2f}")
        print(f"   Has mask: {det.get('has_mask', False)}")
        if 'source' in det:
            print(f"   Source: {det.get('source', 'unknown')}")
    
    # Save annotated image
    import base64
    import numpy as np
    if result.get('annotated_image'):
        img_data = result['annotated_image'].split(',')[1]
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        annotated = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        output_path = r"D:\ENVEL\fastsam_test_result.jpg"
        cv2.imwrite(output_path, annotated)
        print(f"\nAnnotated image saved to: {output_path}")
