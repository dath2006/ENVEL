"""
Test the Ensemble Detector on a pile image.
Usage: python test_ensemble.py <image_path>
"""
import sys
import cv2
import os
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

def test_ensemble(image_path: str):
    """Test ensemble detector on an image."""
    from ml.models.ensemble_detector import EnsembleDetector
    
    print("=" * 60)
    print("ENSEMBLE DETECTOR TEST")
    print("=" * 60)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load {image_path}")
        return
    
    print(f"Image: {image_path}")
    print(f"Size: {image.shape[1]}x{image.shape[0]}")
    
    # Initialize ensemble detector
    print("\nInitializing ensemble detector...")
    detector = EnsembleDetector(max_detections=50)  # Limit for memory
    
    # Run detection
    print("\nRunning detection...")
    detections = detector.detect(image, conf_threshold=0.35)
    
    print(f"\n{'=' * 60}")
    print(f"RESULTS: {len(detections)} detections")
    print(f"{'=' * 60}")
    
    # Summary by class
    class_counts = {}
    for det in detections:
        cls = det["waste_class"]
        src = det.get("class_source", "?")
        key = f"{cls} ({src})"
        class_counts[key] = class_counts.get(key, 0) + 1
    
    print("\nClass distribution:")
    for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"  {cls}: {count}")
    
    # Show first few detections
    print("\nFirst 5 detections:")
    for i, det in enumerate(detections[:5]):
        print(f"  [{i}] {det['waste_class']} (YOLO: {det['original_class']}) "
              f"conf={det['confidence']:.2f} bbox={det['bbox']}")
    
    # Save annotated image
    output_dir = Path("test_outputs")
    output_dir.mkdir(exist_ok=True)
    
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls = det["waste_class"]
        conf = det["confidence"]
        
        # Color by class source
        color = (0, 255, 0) if det.get("class_source") == "SAM" else (0, 165, 255)
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{cls} {conf:.2f}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    output_path = output_dir / f"{Path(image_path).stem}_ensemble.jpg"
    cv2.imwrite(str(output_path), annotated)
    print(f"\nSaved: {output_path}")
    
    return detections


if __name__ == "__main__":
    if len(sys.argv) < 2:
        image_path = r"d:\ENVEL\tesset.jpeg"
    else:
        image_path = sys.argv[1]
    
    test_ensemble(image_path)
