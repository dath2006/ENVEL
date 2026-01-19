"""
Complete inference pipeline that combines detection, segmentation, and grading.
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from PIL import Image
import io
import base64

from config import settings, WASTE_CLASSES, GRADE_DEFINITIONS
from ml.models import GradeClassifier
from ml.models.waste_detector import get_detector
from ml.models.mask_analyzer import MaskAnalyzer


class InferencePipeline:
    """
    End-to-end pipeline for waste classification and grading.
    Uses segmentation masks for accurate physical property analysis when available.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the inference pipeline.
        
        Args:
            model_path: Optional path to custom trained detection model
        """
        # Use factory function to get appropriate detector based on DETECTION_MODE
        self.detector = get_detector(model_path)
        self.grader = GradeClassifier()
        self.mask_analyzer = MaskAnalyzer(pixels_per_cm=getattr(settings, 'PIXELS_PER_CM', 10.0))
        print("[InferencePipeline] Initialized")
        print(f"[InferencePipeline] Detector: {type(self.detector).__name__}")
        print(f"[InferencePipeline] Segmentation: {getattr(self.detector, 'is_segmentation', False)}")
    
    def process_image(self, image: np.ndarray, use_simulation: bool = True, skip_postprocessing: bool = False) -> Dict[str, Any]:
        """
        Process an image using the single YOLOv11l segmentation model.
        """
        # Run detection (pass skip_postprocessing to control NMS/filtering)
        detections = self.detector.detect(image, apply_postprocessing=not skip_postprocessing)
        
        results = []
        grade_summary = {
            "reusable": 0,
            "recyclable": 0,
            "disposal": 0
        }
        
        for det in detections:
            # Analyze mask if available
            has_mask = det.get("mask") is not None and det["mask"].size > 0
            
            if has_mask:
                # Use Advanced Mask Analysis
                analysis_result = self.mask_analyzer.analyze(
                    image, 
                    det["mask"], 
                    det["waste_class"]
                )
                
                grade_result = {
                    "grade": analysis_result["grade"],
                    "confidence": analysis_result["grade_confidence"],
                    "description": analysis_result["grade_reason"],
                    "action": analysis_result["action"],
                    "color": self._get_grade_color(analysis_result["grade"]),
                    "analysis": analysis_result, # Pass full structure (includes physical_properties, color_analysis, etc.)
                    "reusability": analysis_result["reusability"]
                }
            else:
                # Fallback if mask is missing (should be rare with segmentation model)
                grade_result = {
                    "grade": "Unknown",
                    "confidence": 0.0,
                    "description": "No segmentation mask available for analysis",
                    "action": "Manual Inspection",
                    "color": "#9ca3af",
                    "analysis": {},
                    "reusability": "Unknown"
                }
            
            # Update summary statistics
            action_lower = grade_result["action"].lower()
            if "direct reuse" in action_lower or "high-value" in action_lower:
                grade_summary["reusable"] += 1
            elif "recycl" in action_lower:
                grade_summary["recyclable"] += 1
            else:
                grade_summary["disposal"] += 1
            
            # Mask the crop (remove background)
            crop_masked = det["crop"].copy()
            if has_mask:
                # Resize mask crop to match if needed (should match)
                mask_c = det["mask_crop"]
                if mask_c.shape[:2] == crop_masked.shape[:2]:
                     # Apply mask (keep only where mask > 0)
                     crop_masked = cv2.bitwise_and(crop_masked, crop_masked, mask=mask_c)
            
            results.append({
                "bbox": det["bbox"],
                "waste_type": det["waste_class"],
                "detection_confidence": det["confidence"],
                "grade": grade_result["grade"],
                "grade_confidence": grade_result["confidence"],
                "description": grade_result["description"],
                "action": grade_result["action"],
                "color": grade_result["color"],
                "analysis": grade_result["analysis"],
                "has_mask": has_mask,
                "crop": self._image_to_base64(crop_masked),  # Return masked crop
                "visualizations": grade_result["analysis"].get("visualizations", {})  # NEW
            })
        
        # Generate annotated image
        annotated_image = self._draw_annotations(image, results, detections)
        annotated_base64 = self._image_to_base64(annotated_image)
        
        # 6. Bulk Analysis (New Feature)
        # If we have a significant number of detections, analyze as a pile/batch
        bulk_analysis = {}
        if len(results) > 5:
            print(f"[Pipeline] Triggering Bulk Analysis for {len(results)} items")
            bulk_analysis = self.mask_analyzer.analyze_bulk(results)

        return {
            "detections": results,
            "summary": {
                "total_items": len(results),
                "reusable_items": grade_summary["reusable"],
                "recyclable_items": grade_summary["recyclable"],
                "disposal_items": grade_summary["disposal"]
            },
            "bulk_analysis": bulk_analysis,
            "annotated_image": annotated_base64
        }
    
    def _get_grade_color(self, grade: str) -> str:
        """Get color for grade visualization."""
        grade_lower = grade.lower()
        if "a" in grade_lower:
            return "#22c55e"  # Green
        elif "b" in grade_lower:
            return "#f59e0b"  # Orange
        else:
            return "#ef4444"  # Red
    
    def process_image_file(self, file_path: str, use_simulation: bool = True, skip_postprocessing: bool = False) -> Dict[str, Any]:
        """
        Process an image file.
        
        Args:
            file_path: Path to the image file
            use_simulation: If True, use color-based detection
            skip_postprocessing: If True, skip NMS and filtering
            
        Returns:
            Processing results dictionary
        """
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError(f"Could not load image: {file_path}")
        
        return self.process_image(image, use_simulation, skip_postprocessing=skip_postprocessing)
    
    def process_image_bytes(self, image_bytes: bytes, use_simulation: bool = True, skip_postprocessing: bool = False) -> Dict[str, Any]:
        """
        Process image from bytes.
        
        Args:
            image_bytes: Raw image bytes
            use_simulation: If True, use color-based detection
            skip_postprocessing: If True, skip NMS and filtering
            
        Returns:
            Processing results dictionary
        """
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Could not decode image from bytes")
        
        return self.process_image(image, use_simulation, skip_postprocessing=skip_postprocessing)
    
        return annotated
    
    def _draw_annotations(self, image: np.ndarray, results: List[Dict], detections: List[Dict] = None) -> np.ndarray:
        """Draw masks and labels on the image (Minimal Bbox)."""
        annotated = image.copy()
        
        # Distinct colors for each material class (BGR format)
        CLASS_COLORS = {
            "brick": (0, 0, 255),      # Red
            "concrete": (128, 128, 128), # Gray
            "metal": (255, 0, 0),      # Blue
            "wood": (19, 69, 139),     # Brown
            "hard plastic": (255, 105, 180), # Hot Pink
            "soft plastic": (255, 192, 203), # Pink
            "plastic": (255, 255, 0),  # Cyan (fallback)
            "cardboard": (0, 165, 255),# Orange
            "plaster board": (238, 130, 238), # Violet
            "fabric": (128, 0, 128),   # Purple
            "fill dirt": (0, 255, 255), # Yellow
            "bin": (0, 255, 0),        # Lime
            "other": (255, 0, 255)     # Magenta
        }
        
        # Draw masks first
        if detections:
            # Create a single composite mask overlay
            mask_overlay = np.zeros_like(annotated)
            
            for i, det in enumerate(detections):
                if det.get("mask") is not None and det["mask"].size > 0:
                    mask = det["mask"]
                    # Get color key, fallback to 'other'
                    waste_type_raw = det["waste_class"].lower()
                    # Handle exact keys first
                    color_bgr = CLASS_COLORS.get(waste_type_raw, CLASS_COLORS.get("other"))
                    
                    # Add to composite overlay
                    mask_overlay[mask > 0] = color_bgr
                    
                    # Draw mask contours for clear boundaries
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    # Draw white outline
                    cv2.drawContours(annotated, contours, -1, (255, 255, 255), 2)
                    # Draw class-colored inner line
                    cv2.drawContours(annotated, contours, -1, color_bgr, 1)
            
            # Blend composite overlay with original image (Higher opacity: 60% mask)
            annotated = cv2.addWeighted(annotated, 0.5, mask_overlay, 0.5, 0)
        
        # Draw labels ONLY (No Bounding Boxes)
        for result in results:
            bbox = result["bbox"]
            x1, y1, x2, y2 = bbox
            
            # center of box
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            
            # Use grade color for label
            color_hex = result["color"].lstrip("#")
            grade_color_bgr = tuple(int(color_hex[i:i+2], 16) for i in (4, 2, 0))
            
            # Prepare label
            label = f"{result['waste_type']} ({result['grade']})"
            
            # Draw label background at center
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Center label
            lx1 = cx - label_w // 2
            ly1 = cy - label_h // 2
            
            cv2.rectangle(
                annotated, 
                (lx1 - 5, ly1 - label_h - 5), 
                (lx1 + label_w + 5, ly1 + 5), 
                (0, 0, 0), # Black bg for readability 
                -1
            )
            cv2.rectangle(
                annotated, 
                (lx1 - 5, ly1 - label_h - 5), 
                (lx1 + label_w + 5, ly1 + 5), 
                grade_color_bgr, # Border color = Grade
                1
            )
            
            # Draw label text
            cv2.putText(
                annotated, 
                label, 
                (lx1, ly1), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (255, 255, 255), 
                2
            )
            
        return annotated
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert numpy image to base64 string."""
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        # Convert to base64
        base64_str = base64.b64encode(buffer).decode('utf-8')
        
        return f"data:image/jpeg;base64,{base64_str}"


# Global pipeline instance (lazy loaded)
_pipeline: Optional[InferencePipeline] = None


def get_pipeline() -> InferencePipeline:
    """Get or create the global pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = InferencePipeline()
    return _pipeline
