"""
C&D Waste Object Classifier - Model Testing Interface

A Gradio-based interface to test the pretrained YOLOv8l-seg model
for construction and demolition waste classification.
"""
import sys
sys.path.insert(0, 'd:/ENVEL')

import gradio as gr
import cv2
import numpy as np
import base64
from pathlib import Path
from PIL import Image
import io
import tempfile
import os

from ml.inference.pipeline import InferencePipeline

# Path to the pretrained model
MODEL_PATH = r"d:\ENVEL\model\YoloV8l-seg.pt"

# Initialize the pipeline with the specific model
pipeline = None


def initialize_pipeline():
    """Initialize the inference pipeline with the pretrained model."""
    global pipeline
    if pipeline is None:
        print(f"[TestApp] Loading model from: {MODEL_PATH}")
        # Create a custom detector using the specific model
        from ml.models.waste_detector import WasteDetector
        from ml.models import GradeClassifier
        from ml.models.mask_analyzer import MaskAnalyzer
        
        class CustomPipeline:
            """Custom pipeline using the YOLOv8l-seg model."""
            
            def __init__(self):
                self.detector = WasteDetector(model_path=MODEL_PATH)
                self.grader = GradeClassifier()
                self.mask_analyzer = MaskAnalyzer()
                print(f"[CustomPipeline] Initialized with model: {MODEL_PATH}")
                print(f"[CustomPipeline] Is segmentation: {self.detector.is_segmentation}")
            
            def _get_grade_color(self, grade: str) -> str:
                """Get color for grade visualization."""
                grade_lower = grade.lower()
                if "a" in grade_lower:
                    return "#22c55e"  # Green
                elif "b" in grade_lower:
                    return "#f59e0b"  # Orange
                else:
                    return "#ef4444"  # Red
            
            def process_image(self, image: np.ndarray):
                """Process an image through the pipeline."""
                # Run detection
                detections = self.detector.detect(image)
                
                # Process each detection
                results = []
                grade_summary = {"reusable": 0, "recyclable": 0, "disposal": 0}
                
                for det in detections:
                    has_mask = det.get("mask") is not None and det["mask"].size > 0
                    
                    if has_mask:
                        mask_result = self.mask_analyzer.analyze(
                            image, det["mask"], det["waste_class"]
                        )
                        grade_result = {
                            "grade": mask_result["grade"],
                            "confidence": mask_result["grade_confidence"],
                            "description": mask_result["grade_reason"],
                            "action": mask_result["action"],
                            "color": self._get_grade_color(mask_result["grade"]),
                            "analysis": {
                                "area_cm2": mask_result["physical_properties"]["area_cm2"],
                                "dimensions": f"{mask_result['physical_properties']['width_cm']}cm x {mask_result['physical_properties']['height_cm']}cm",
                                "color_uniformity": f"{mask_result['color_analysis']['uniformity_score']*100:.0f}%",
                                "edge_quality": mask_result["edge_analysis"]["edge_quality"],
                                "contamination": mask_result["color_analysis"]["contamination_level"],
                                "reusability": mask_result["reusability"]
                            }
                        }
                    else:
                        grade_result = self.grader.classify(det["crop"], det["waste_class"])
                    
                    # Categorize by action type
                    action = grade_result.get("action", "").lower()
                    if "direct reuse" in action or "high-value" in action or "reuse" in action:
                        grade_summary["reusable"] += 1
                    elif "recycl" in action or "treatment" in action or "process" in action:
                        grade_summary["recyclable"] += 1
                    else:
                        grade_summary["disposal"] += 1
                    
                    results.append({
                        "bbox": det["bbox"],
                        "waste_type": det["waste_class"],
                        "original_class": det.get("original_class", det["waste_class"]),
                        "detection_confidence": det["confidence"],
                        "grade": grade_result["grade"],
                        "grade_confidence": grade_result["confidence"],
                        "description": grade_result["description"],
                        "action": grade_result["action"],
                        "color": grade_result["color"],
                        "analysis": grade_result.get("analysis", {}),
                        "has_mask": has_mask
                    })
                
                # Generate annotated image
                annotated_image = self._draw_annotations(image, results, detections)
                annotated_base64 = self._image_to_base64(annotated_image)
                
                return {
                    "detections": results,
                    "summary": {
                        "total_items": len(results),
                        "reusable_items": grade_summary["reusable"],
                        "recyclable_items": grade_summary["recyclable"],
                        "disposal_items": grade_summary["disposal"]
                    },
                    "annotated_image": annotated_base64,
                    "annotated_np": annotated_image
                }
            
            def _draw_annotations(self, image: np.ndarray, results: list, detections: list):
                """Draw bounding boxes, masks, and labels on the image."""
                annotated = image.copy()
                
                if detections:
                    mask_overlay = np.zeros_like(annotated)
                    
                    for i, det in enumerate(detections):
                        if det.get("mask") is not None and det["mask"].size > 0:
                            mask = det["mask"]
                            if i < len(results):
                                color_hex = results[i]["color"].lstrip("#")
                                color_bgr = tuple(int(color_hex[j:j+2], 16) for j in (4, 2, 0))
                            else:
                                color_bgr = (0, 255, 0)
                            mask_overlay[mask > 0] = color_bgr
                            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            cv2.drawContours(annotated, contours, -1, color_bgr, 2)
                    
                    annotated = cv2.addWeighted(annotated, 0.6, mask_overlay, 0.4, 0)
                    
                    for i, det in enumerate(detections):
                        if det.get("mask") is not None and det["mask"].size > 0:
                            mask = det["mask"]
                            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            cv2.drawContours(annotated, contours, -1, (255, 255, 255), 2)
                            color_hex = results[i]["color"].lstrip("#") if i < len(results) else "00FF00"
                            color_bgr = tuple(int(color_hex[j:j+2], 16) for j in (4, 2, 0))
                            cv2.drawContours(annotated, contours, -1, color_bgr, 1)
                
                for result in results:
                    bbox = result["bbox"]
                    x1, y1, x2, y2 = bbox
                    color_hex = result["color"].lstrip("#")
                    color_bgr = tuple(int(color_hex[i:i+2], 16) for i in (4, 2, 0))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, 2)
                    label = f"{result['waste_type'].upper()} - {result['grade']}"
                    (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(annotated, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color_bgr, -1)
                    cv2.putText(annotated, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                return annotated
            
            def _image_to_base64(self, image: np.ndarray) -> str:
                """Convert numpy image to base64 string."""
                _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                base64_str = base64.b64encode(buffer).decode('utf-8')
                return f"data:image/jpeg;base64,{base64_str}"
        
        pipeline = CustomPipeline()
    
    return pipeline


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
        # Initialize pipeline
        pipe = initialize_pipeline()
        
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
        result = pipe.process_image(image_np)
        
        # Get annotated image (convert BGR to RGB for display)
        annotated = result.get("annotated_np")
        if annotated is not None:
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        else:
            annotated_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        
        # Format results text
        summary = result["summary"]
        results_text = f"""
## 📊 Detection Summary

| Metric | Count |
|--------|-------|
| **Total Items** | {summary['total_items']} |
| **♻️ Reusable** | {summary['reusable_items']} |
| **🔄 Recyclable** | {summary['recyclable_items']} |
| **🗑️ Disposal** | {summary['disposal_items']} |

---

## 📋 Detection Details

"""
        
        for i, det in enumerate(result["detections"], 1):
            grade_emoji = "🟢" if "a" in det["grade"].lower() else ("🟡" if "b" in det["grade"].lower() else "🔴")
            mask_status = "✅ Segmented" if det.get("has_mask") else "❌ No mask"
            
            results_text += f"""
### {i}. {det['waste_type'].upper()} {grade_emoji}

- **Original Class**: {det.get('original_class', det['waste_type'])}
- **Detection Confidence**: {det['detection_confidence']:.1%}
- **Grade**: {det['grade']}
- **Grade Confidence**: {det['grade_confidence']:.1%}
- **Mask Status**: {mask_status}
- **Action**: {det['action']}
- **Description**: {det['description']}
"""
            
            # Add analysis details if available
            if det.get("analysis"):
                analysis = det["analysis"]
                results_text += f"""
- **Analysis**:
  - Dimensions: {analysis.get('dimensions', 'N/A')}
  - Area: {analysis.get('area_cm2', 'N/A')} cm²
  - Color Uniformity: {analysis.get('color_uniformity', 'N/A')}
  - Edge Quality: {analysis.get('edge_quality', 'N/A')}
  - Contamination: {analysis.get('contamination', 'N/A')}
  - Reusability: {analysis.get('reusability', 'N/A')}
"""
            
            results_text += "\n---\n"
        
        if len(result["detections"]) == 0:
            results_text += "\n**No waste objects detected in the image.**\n\nTry:\n- Using a clearer image\n- Adjusting the confidence threshold\n- Ensuring C&D waste materials are visible\n"
        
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
    output_path = output_dir / f"annotated_{timestamp}.jpg"
    
    # Convert RGB to BGR for OpenCV
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image
    
    cv2.imwrite(str(output_path), image_bgr)
    return f"✅ Saved to: {output_path}"


# Custom CSS for better styling
custom_css = """
.gradio-container {
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

.result-text {
    max-height: 600px;
    overflow-y: auto;
}

h1 {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.footer {
    text-align: center;
    margin-top: 20px;
    color: #666;
}
"""

# Create Gradio interface
with gr.Blocks(css=custom_css, title="C&D Waste Classifier") as demo:
    gr.Markdown(
        """
        # 🏗️ C&D Waste Object Classifier
        
        **Test the pretrained YOLOv8l-seg model for Construction & Demolition waste classification.**
        
        Upload an image containing C&D waste materials and the model will:
        - 🔍 Detect and segment waste objects
        - 🏷️ Classify waste types (concrete, brick, metal, plastic, wood, etc.)
        - ⭐ Grade each item for reusability
        - 📊 Provide detailed analysis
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
            
            with gr.Row():
                confidence_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.9,
                    value=0.5,
                    step=0.05,
                    label="🎯 Confidence Threshold",
                    info="Lower values detect more objects but may include false positives"
                )
            
            with gr.Row():
                process_btn = gr.Button("🚀 Analyze Image", variant="primary", size="lg")
                clear_btn = gr.ClearButton([input_image], value="🗑️ Clear")
        
        with gr.Column(scale=1):
            output_image = gr.Image(
                label="📸 Annotated Result",
                type="numpy",
                height=400
            )
            
            save_btn = gr.Button("💾 Save Annotated Image", variant="secondary")
            save_status = gr.Textbox(label="Save Status", interactive=False, visible=True)
    
    with gr.Row():
        results_text = gr.Markdown(
            label="📋 Detection Results",
            value="*Upload an image and click 'Analyze Image' to see results.*"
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
    
    # Examples section
    gr.Markdown(
        """
        ---
        
        ## 📝 Model Information
        
        | Property | Value |
        |----------|-------|
        | **Model** | YOLOv8l-seg (Large Segmentation) |
        | **Location** | `d:\\ENVEL\\model\\YoloV8l-seg.pt` |
        | **Framework** | Ultralytics YOLOv8 |
        | **Task** | Instance Segmentation + Classification |
        
        ### Supported Waste Types:
        - 🧱 **Brick** - Reusable building material
        - 🪨 **Concrete/Aggregate** - Recyclable construction material
        - 🪵 **Wood/Timber** - Recyclable or reusable
        - 🔩 **Metal/Reinforcement** - High-value recyclable
        - 🛢️ **Plastic** - Recyclable packaging waste
        - 📦 **Cardboard** - Recyclable packaging
        
        ### Grade Meanings:
        - **Grade A** 🟢 - Excellent condition, suitable for direct reuse
        - **Grade B** 🟡 - Good condition, recyclable with processing
        - **Grade C** 🔴 - Poor condition, requires disposal or energy recovery
        """
    )
    
    gr.Markdown(
        """
        <div class="footer">
            <p>🔬 Powered by YOLOv8 + Ultralytics | C&D Waste Classification System</p>
        </div>
        """
    )


if __name__ == "__main__":
    print("=" * 60)
    print("🏗️  C&D Waste Object Classifier - Model Testing Interface")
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
