"""
Compare different YOLO models on the same image.
Usage: python compare_models.py <image_path>
"""
import sys
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Available models to compare
MODELS = {
    "zenodo_yolov11l": r"d:\ENVEL\ml\models\weights\YOLOv11l.pt",
    "recodewaste_old": r"D:\ENVEL\runs\segment\recodewaste_seg\weights\best.pt",
    "cdwaste_new": r"d:\ENVEL\model\yolov11l_cdwaste.pt",
}

OUTPUT_DIR = Path(r"d:\ENVEL\test_outputs\comparison")


def test_model(model_path: str, image: np.ndarray, model_name: str, conf: float = 0.5):
    """Run detection with a single model."""
    print(f"\n{'='*60}")
    print(f"Testing: {model_name}")
    print(f"Model: {model_path}")
    print(f"{'='*60}")
    
    if not Path(model_path).exists():
        print(f"  ⚠️ Model not found: {model_path}")
        return None, {}
    
    model = YOLO(model_path)
    print(f"  Classes: {model.names}")
    
    # Run inference
    results = model(image, conf=conf, verbose=False)
    result = results[0]
    
    # Count detections by class
    class_counts = {}
    for box in result.boxes:
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = result.names[cls_id]
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
    
    print(f"  Total detections: {len(result.boxes)}")
    print(f"  Summary:")
    for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"    - {cls_name}: {count}")
    
    # Generate annotated image
    import torch
    torch.cuda.empty_cache()
    annotated = result.plot(img=image.copy())
    
    return annotated, class_counts


def compare_models(image_path: str, conf: float = 0.5):
    """Compare all models on the same image."""
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load image
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image")
        return
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    input_name = Path(image_path).stem
    results_summary = {}
    
    # Test each model
    for model_name, model_path in MODELS.items():
        annotated, counts = test_model(model_path, image, model_name, conf)
        results_summary[model_name] = counts
        
        if annotated is not None:
            output_path = OUTPUT_DIR / f"{input_name}_{model_name}.jpg"
            cv2.imwrite(str(output_path), annotated)
            print(f"  Saved: {output_path}")
    
    # Print comparison summary
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Total':<10} {'Top Classes'}")
    print(f"{'-'*60}")
    
    for model_name, counts in results_summary.items():
        total = sum(counts.values())
        top_classes = ", ".join([f"{k}:{v}" for k, v in 
                                  sorted(counts.items(), key=lambda x: -x[1])[:3]])
        print(f"{model_name:<20} {total:<10} {top_classes}")
    
    print(f"\n✅ Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        image_path = r"d:\ENVEL\test.jpeg"
    else:
        image_path = sys.argv[1]
    
    # Optional: set confidence from command line
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    
    compare_models(image_path, conf)
