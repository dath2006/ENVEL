"""
Debug script to test model output and verify mask rendering.
"""
import sys
import os
import cv2
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))

from ml.inference.pipeline import get_pipeline


def test_on_dataset_image():
    """Test on an actual image from the test dataset."""
    test_images_dir = r"D:\ENVEL\datasets\recodewaste\images\test"
    
    # Get first image from test set
    images = list(Path(test_images_dir).glob("*.jpg")) + list(Path(test_images_dir).glob("*.png"))
    
    if not images:
        print(f"No images found in {test_images_dir}")
        return
    
    test_image_path = str(images[0])
    print(f"Testing on: {test_image_path}")
    
    # Load image
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"Could not load image: {test_image_path}")
        return
    
    print(f"Image shape: {image.shape}")
    
    # Get pipeline
    pipeline = get_pipeline()
    
    # Run detection
    print("\n--- Running Detection ---")
    detections = pipeline.detector.detect(image)
    
    print(f"Found {len(detections)} detections")
    
    for i, det in enumerate(detections):
        print(f"\nDetection {i+1}:")
        print(f"  Class: {det['original_class']} -> {det['waste_class']}")
        print(f"  Confidence: {det['confidence']:.2f}")
        print(f"  BBox: {det['bbox']}")
        print(f"  Has mask: {det.get('mask') is not None}")
        if det.get('mask') is not None:
            print(f"  Mask shape: {det['mask'].shape}")
            print(f"  Mask non-zero pixels: {np.sum(det['mask'] > 0)}")
    
    # Run full pipeline
    print("\n--- Running Full Pipeline ---")
    result = pipeline.process_image(image)
    
    print(f"Result keys: {result.keys()}")
    print(f"Total detections: {result['summary']['total_items']}")
    
    for i, res in enumerate(result['detections']):
        print(f"\nResult {i+1}:")
        print(f"  Type: {res['waste_type']}")
        print(f"  Grade: {res['grade']}")
        print(f"  Has mask: {res.get('has_mask', False)}")
        print(f"  Analysis: {res.get('analysis', {})}")
    
    # Save annotated image for inspection
    if result.get('annotated_image'):
        # Decode base64
        import base64
        img_data = result['annotated_image'].split(',')[1]
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        annotated = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        output_path = r"D:\ENVEL\debug_annotated.jpg"
        cv2.imwrite(output_path, annotated)
        print(f"\nAnnotated image saved to: {output_path}")


if __name__ == "__main__":
    test_on_dataset_image()
