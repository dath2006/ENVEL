"""
C&D Waste Object Classifier - YOLOv8X Detection Model Testing

A Gradio-based interface to test the pretrained YOLOv8X model
for construction and demolition waste detection (bounding boxes only).
"""
import gradio as gr
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import torch

# Path to the pretrained YOLOv8X model
MODEL_PATH = r"D:\ENVEL\model\YoloV8X.pt"

# Global model instance
model = None


# Class mapping for C&D waste types
CLASS_MAPPING = {
    # ReCoDeWaste classes
    "cdw": "other",
    "aggregate": "concrete",
    "cardboard": "cardboard",
    "hard plastic": "plastic",
    "metal": "metal",
    "soft plastic": "plastic",
    "timber": "wood",
    # Zenodo classes
    "Brick": "brick",
    "brick": "brick",
    "Concrete": "concrete",
    "concrete": "concrete",
    "Plastic": "plastic",
    "plastic": "plastic",
    "Reinforcement": "metal",
    "reinforcement": "metal",
    "Timber": "wood",
    "timber": "wood",
    "Metal": "metal",
    "Wood": "wood",
    "wood": "wood",
}

# Colors for different waste types
WASTE_COLORS = {
    "brick": (66, 133, 244),      # Blue
    "concrete": (156, 39, 176),    # Purple
    "metal": (255, 152, 0),        # Orange
    "plastic": (0, 188, 212),      # Cyan
    "wood": (139, 69, 19),         # Brown
    "cardboard": (255, 193, 7),    # Amber
    "other": (158, 158, 158),      # Gray
}


def load_model():
    """Load the YOLOv8X model."""
    global model
    if model is None:
        print(f"[YOLOv8X] Loading model from: {MODEL_PATH}")
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
        
        model = YOLO(MODEL_PATH)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        print(f"[YOLOv8X] Model loaded on {device}")
        print(f"[YOLOv8X] Model classes: {model.names}")
    
    return model


def get_color_for_class(waste_class: str) -> tuple:
    """Get BGR color for a waste class."""
    return WASTE_COLORS.get(waste_class.lower(), (0, 255, 0))


def draw_annotations(image: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes and labels on the image."""
    annotated = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = get_color_for_class(det["waste_class"])
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        
        # Prepare label
        label = f"{det['waste_class'].upper()} ({det['confidence']:.0%})"
        
        # Get text size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # Draw label background
        label_y = max(y1 - 10, label_h + 10)
        cv2.rectangle(
            annotated, 
            (x1, label_y - label_h - 10), 
            (x1 + label_w + 10, label_y), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated, 
            label, 
            (x1 + 5, label_y - 5), 
            font, 
            font_scale, 
            (255, 255, 255), 
            thickness
        )
    
    return annotated


def process_image(input_image, confidence_threshold=0.5):
    """
    Process an uploaded image and return annotated results.
    
    Args:
        input_image: PIL Image or numpy array from Gradio
        confidence_threshold: Detection confidence threshold
        
    Returns:
        Tuple of (annotated_image, results_text)
    """
    if input_image is None:
        return None, "⚠️ Please upload an image first."
    
    try:
        # Load model
        yolo_model = load_model()
        
        # Convert PIL Image to numpy array (BGR for OpenCV)
        if isinstance(input_image, Image.Image):
            image_np = np.array(input_image)
            if len(image_np.shape) == 2:  # Grayscale
                image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
            elif image_np.shape[2] == 4:  # RGBA
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
            elif image_np.shape[2] == 3:  # RGB
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_np = input_image
        
        # Run inference
        results = yolo_model(image_np, conf=confidence_threshold, verbose=False)
        
        # Parse detections
        detections = []
        class_counts = {}
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = result.names[cls_id]
                
                # Map to standard waste class
                waste_class = CLASS_MAPPING.get(cls_name.lower()) or \
                              CLASS_MAPPING.get(cls_name, cls_name.lower())
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "original_class": cls_name,
                    "waste_class": waste_class
                })
                
                # Count by class
                class_counts[waste_class] = class_counts.get(waste_class, 0) + 1
        
        # Draw annotations
        annotated = draw_annotations(image_np, detections)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        
        # Format results text
        results_text = f"""
## 📊 Detection Summary

| Metric | Value |
|--------|-------|
| **Total Detections** | {len(detections)} |
| **Confidence Threshold** | {confidence_threshold:.0%} |
| **Image Size** | {image_np.shape[1]} × {image_np.shape[0]} |

---

## 📈 Detections by Class

"""
        
        if class_counts:
            for waste_class, count in sorted(class_counts.items(), key=lambda x: -x[1]):
                emoji = {"brick": "🧱", "concrete": "🪨", "metal": "🔩", "plastic": "🛢️", 
                         "wood": "🪵", "cardboard": "📦"}.get(waste_class, "📦")
                results_text += f"| {emoji} **{waste_class.capitalize()}** | {count} |\n"
        else:
            results_text += "*No detections found*\n"
        
        results_text += "\n---\n\n## 📋 Detection Details\n\n"
        
        for i, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det["bbox"]
            width = x2 - x1
            height = y2 - y1
            
            results_text += f"""
### {i}. {det['waste_class'].upper()}

| Property | Value |
|----------|-------|
| **Original Class** | {det['original_class']} |
| **Mapped Class** | {det['waste_class']} |
| **Confidence** | {det['confidence']:.1%} |
| **Bounding Box** | ({x1}, {y1}) → ({x2}, {y2}) |
| **Size** | {width} × {height} px |

"""
        
        if len(detections) == 0:
            results_text += """
**No waste objects detected in the image.**

Try:
- 📉 Lowering the confidence threshold
- 🖼️ Using a clearer image
- 🏗️ Ensuring C&D waste materials are visible
"""
        
        return annotated_rgb, results_text
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        return None, f"❌ **Error processing image:**\n\n```\n{str(e)}\n\n{error_trace}\n```"


def save_annotated_image(image):
    """Save the annotated image to a file."""
    if image is None:
        return "No image to save."
    
    output_dir = Path("d:/ENVEL/test_outputs")
    output_dir.mkdir(exist_ok=True)
    
    import time
    timestamp = int(time.time())
    output_path = output_dir / f"yolov8x_result_{timestamp}.jpg"
    
    # Convert RGB to BGR for OpenCV
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image
    
    cv2.imwrite(str(output_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return f"✅ Saved to: {output_path}"


# Create Gradio interface
with gr.Blocks(title="YOLOv8X C&D Waste Detector") as demo:
    gr.Markdown(
        """
        # 🏗️ YOLOv8X C&D Waste Object Detector
        
        **Test the pretrained YOLOv8X model for Construction & Demolition waste detection.**
        
        This model performs **bounding box detection** (no segmentation) for C&D waste materials.
        
        Upload an image and the model will:
        - 🔍 Detect waste objects with bounding boxes
        - 🏷️ Classify waste types (concrete, brick, metal, plastic, wood, etc.)
        - 📊 Show detection confidence scores
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                label="📤 Upload Image",
                type="pil",
                sources=["upload", "clipboard"],
                height=400
            )
            
            confidence_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="🎯 Confidence Threshold",
                info="Lower = more detections (may include false positives)"
            )
            
            with gr.Row():
                process_btn = gr.Button("🚀 Detect Objects", variant="primary", size="lg")
                clear_btn = gr.ClearButton([input_image], value="🗑️ Clear")
        
        with gr.Column(scale=1):
            output_image = gr.Image(
                label="📸 Detection Result",
                type="numpy",
                height=400
            )
            
            save_btn = gr.Button("💾 Save Result", variant="secondary")
            save_status = gr.Textbox(label="Save Status", interactive=False)
    
    with gr.Row():
        results_text = gr.Markdown(
            value="*Upload an image and click 'Detect Objects' to see results.*"
        )
    
    # Event handlers
    process_btn.click(
        fn=process_image,
        inputs=[input_image, confidence_slider],
        outputs=[output_image, results_text]
    )
    
    save_btn.click(
        fn=save_annotated_image,
        inputs=[output_image],
        outputs=[save_status]
    )
    
    gr.Markdown(
        """
        ---
        
        ## 📝 Model Information
        
        | Property | Value |
        |----------|-------|
        | **Model** | YOLOv8X (Extra Large) |
        | **Location** | `D:\\ENVEL\\model\\YoloV8X.pt` |
        | **Framework** | Ultralytics YOLOv8 |
        | **Task** | Object Detection (Bounding Boxes) |
        
        ### Supported Waste Types:
        🧱 Brick • 🪨 Concrete • 🪵 Wood/Timber • 🔩 Metal/Reinforcement • 🛢️ Plastic • 📦 Cardboard
        """
    )


if __name__ == "__main__":
    print("=" * 60)
    print("🏗️  YOLOv8X C&D Waste Object Detector")
    print("=" * 60)
    print(f"\n📁 Model: {MODEL_PATH}")
    print(f"📂 Model exists: {Path(MODEL_PATH).exists()}")
    print("\n🚀 Starting Gradio server...\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )
