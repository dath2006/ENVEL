"""
Test the trained YOLO model on an image and save annotated output.
Usage: python test_model.py <image_path>
"""
import sys
import cv2
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = r"d:\ENVEL\model\yolov11l_cdwaste_1280.pt"  # 1280px fine-tuned model
OUTPUT_DIR = r"d:\ENVEL\test_outputs"

def test_model(image_path: str, conf: float = 0.5):
    """Run detection and save annotated image."""
    
    # Create output directory
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    
    # Load model
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print(f"Classes: {model.names}")
    
    # Load and process image
    print(f"\nProcessing: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Run inference
    results = model(image, conf=conf, verbose=False)
    result = results[0]
    
    # Print detections
    print(f"\n{'='*50}")
    print(f"Found {len(result.boxes)} detections:")
    print(f"{'='*50}")
    
    class_counts = {}
    for box in result.boxes:
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = result.names[cls_id]
        conf_score = float(box.conf[0].cpu().numpy())
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
    
    print(f"\nSummary:")
    for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"  {cls_name}: {count}")
    
    # Save annotated image (use CPU to avoid OOM)
    import torch
    torch.cuda.empty_cache()  # Clear GPU memory
    
    # Move to CPU for plotting
    annotated = result.plot(img=image.copy())  # Use CPU image
    
    input_name = Path(image_path).stem
    output_path = Path(OUTPUT_DIR) / f"{input_name}_detected.jpg"
    cv2.imwrite(str(output_path), annotated)
    print(f"\nSaved: {output_path}")
    
    return str(output_path)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default to test.jpeg if no argument
        image_path = r"d:\ENVEL\tesset.jpeg"
    else:
        image_path = sys.argv[1]
    
    test_model(image_path, conf=0.45)
