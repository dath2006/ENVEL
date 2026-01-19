"""
Ensemble Detector: Combines SAM2 (class) + YOLO (detection) for accurate C&D waste analysis.

Workflow:
1. SAM2 segments the image and identifies material classes for regions
2. YOLO detects individual objects with bounding boxes
3. For each YOLO detection, find overlapping SAM region and use its class
4. Return combined detections with correct classes and individual masks
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import torch


class EnsembleDetector:
    """
    Combines SAM2-Adapter-CDW for material classification with YOLOv11 for individual detection.
    
    SAM2 is better at identifying material types (concrete vs plastic).
    YOLO is better at detecting individual objects in piles.
    """
    
    # YOLO class to normalized class mapping
    YOLO_CLASS_MAP = {
        "cdw": "other",
        "aggregate": "concrete",  # Will be overridden by SAM class
        "cardboard": "cardboard",
        "hard plastic": "hard plastic",
        "metal": "metal",
        "soft plastic": "soft plastic",
        "timber": "wood"
    }
    
    def __init__(
        self,
        yolo_model_path: str = r"d:\ENVEL\model\yolov11l_cdwaste_1280.pt",
        sam_model_path: str = r"d:\ENVEL\SAM2-Adapter-CDW\model_CDW-Seg.pth",
        sam_config_path: str = r"d:\ENVEL\SAM2-Adapter-CDW\configs\demo.yaml",
        device: str = None,
        max_detections: int = 100  # Limit for memory
    ):
        """Initialize both models."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_detections = max_detections
        
        # Load YOLO model
        print(f"[Ensemble] Loading YOLO model...")
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(yolo_model_path)
            self.yolo.to(self.device)
            self.yolo_loaded = True
            print(f"[Ensemble] YOLO loaded on {self.device}")
        except Exception as e:
            print(f"[Ensemble] YOLO load failed: {e}")
            self.yolo = None
            self.yolo_loaded = False
        
        # Load SAM2 model (via CDW wrapper)
        print(f"[Ensemble] Loading SAM2-CDW model...")
        try:
            from ml.models.cdw_wrapper import CDWSegmentorWrapper
            self.sam = CDWSegmentorWrapper(sam_model_path, sam_config_path)
            self.sam_loaded = True
            print(f"[Ensemble] SAM2-CDW loaded")
        except Exception as e:
            print(f"[Ensemble] SAM2-CDW load failed: {e}")
            self.sam = None
            self.sam_loaded = False
    
    def detect(
        self,
        image: np.ndarray,
        conf_threshold: float = 0.35,
        use_sam_class: bool = True,
        apply_postprocessing: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Detect waste using ensemble approach.
        
        Args:
            image: BGR image
            conf_threshold: Confidence threshold for YOLO
            use_sam_class: If True, override YOLO class with SAM class (recommended)
            apply_postprocessing: Apply NMS and size filtering
            
        Returns:
            List of detection dictionaries with masks and classes
        """
        h, w = image.shape[:2]
        detections = []
        
        # Step 1: Get SAM2 regions (for class identification)
        sam_regions = []
        if self.sam_loaded and use_sam_class:
            try:
                sam_results = self.sam.detect(image, conf_threshold=0.3, apply_postprocessing=False)
                sam_regions = [(d["mask"], d["waste_class"]) for d in sam_results if d.get("mask") is not None]
                print(f"[Ensemble] SAM found {len(sam_regions)} class regions")
            except Exception as e:
                print(f"[Ensemble] SAM detection failed: {e}")
        
        # Step 2: Get YOLO detections (individual objects)
        if not self.yolo_loaded:
            # Fallback to SAM-only if YOLO not available
            return sam_results if sam_regions else []
        
        try:
            # Clear GPU memory before YOLO
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            yolo_results = self.yolo(image, conf=conf_threshold, verbose=False)
            result = yolo_results[0]
            
            boxes = result.boxes
            masks = result.masks
            
            if boxes is None:
                print("[Ensemble] YOLO found no objects")
                return []
            
            num_detections = len(boxes)
            print(f"[Ensemble] YOLO found {num_detections} objects")
            
            # Limit detections to prevent OOM
            if num_detections > self.max_detections:
                print(f"[Ensemble] Limiting to top {self.max_detections} by confidence")
                # Sort by confidence and take top N
                confs = boxes.conf.cpu().numpy()
                top_indices = np.argsort(confs)[-self.max_detections:]
            else:
                top_indices = range(num_detections)
            
            # Step 3: Process each YOLO detection
            for i in top_indices:
                box = boxes[i]
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                yolo_class = result.names[cls_id]
                
                # Clamp coordinates
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                # Get mask from YOLO
                mask = None
                mask_crop = None
                if masks is not None:
                    try:
                        # YOLO masks are at model resolution, resize to image
                        mask_data = masks[i].data.cpu().numpy()[0]
                        mask = cv2.resize(mask_data, (w, h), interpolation=cv2.INTER_NEAREST)
                        mask = (mask > 0.5).astype(np.uint8)
                        mask_crop = mask[y1:y2, x1:x2]
                    except Exception as e:
                        pass
                
                # Step 4: Determine class (Smart selection between SAM and YOLO)
                if use_sam_class and sam_regions:
                    waste_class, class_source, overlap = self._get_best_class(
                        x1, y1, x2, y2, mask, yolo_class, sam_regions
                    )
                else:
                    waste_class = self.YOLO_CLASS_MAP.get(yolo_class.lower(), yolo_class.lower())
                    class_source = "YOLO"
                
                # Crop
                crop = image[y1:y2, x1:x2].copy()
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "original_class": yolo_class,
                    "waste_class": waste_class,
                    "class_source": class_source,
                    "crop": crop,
                    "mask": mask,
                    "mask_crop": mask_crop
                })
            
            # Step 5: Post-processing
            if apply_postprocessing and detections:
                from ml.models.mask_postprocessor import MaskPostProcessor
                processor = MaskPostProcessor(
                    iou_threshold=0.30,
                    min_area_ratio=0.001,  # Lower threshold for individual pieces
                    max_area_ratio=1.0,
                    use_class_thresholds=True
                )
                before = len(detections)
                detections = processor.process(detections, (h, w))
                print(f"[Ensemble] Post-processing: {before} -> {len(detections)}")
            
            return detections
            
        except Exception as e:
            print(f"[Ensemble] Detection error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _get_best_class(
        self,
        x1: int, y1: int, x2: int, y2: int,
        yolo_mask: Optional[np.ndarray],
        yolo_class: str,
        sam_regions: List[Tuple[np.ndarray, str]]
    ) -> Tuple[str, str, float]:
        """
        Smart class selection: Pick the best class between SAM and YOLO.
        
        Strategy:
        - If YOLO has a specific class (not 'cdw'/'aggregate'), prefer it for individual objects
        - If SAM has high overlap (>50%), trust SAM's material classification
        - For medium overlap (30-50%), prefer YOLO's specific classes over SAM's generic ones
        - For low overlap (<30%), use YOLO class
        
        Returns:
            (waste_class, source, sam_overlap)
        """
        # Find best SAM match
        best_sam_class = "unknown"
        best_overlap = 0.0
        
        for sam_mask, sam_class in sam_regions:
            # Calculate overlap between YOLO box/mask and SAM region
            if yolo_mask is not None and sam_mask.shape == yolo_mask.shape:
                # Use mask overlap (more accurate)
                intersection = np.sum((yolo_mask > 0) & (sam_mask > 0))
                yolo_area = np.sum(yolo_mask > 0)
                overlap = intersection / max(yolo_area, 1)
            else:
                # Use bounding box overlap
                sam_in_box = sam_mask[y1:y2, x1:x2]
                overlap = np.sum(sam_in_box > 0) / max((x2-x1) * (y2-y1), 1)
            
            if overlap > best_overlap:
                best_overlap = overlap
                best_sam_class = sam_class
        
        # Normalize YOLO class
        normalized_yolo = self.YOLO_CLASS_MAP.get(yolo_class.lower(), yolo_class.lower())
        
        # YOLO "specific" classes (not generic catch-all)
        yolo_is_specific = yolo_class.lower() not in ["cdw", "aggregate", "other"]
        
        # Decision logic
        if best_overlap >= 0.50:
            # High overlap: Trust SAM's material classification
            return best_sam_class, "SAM", best_overlap
        
        elif best_overlap >= 0.25:
            # Medium overlap: Prefer YOLO if it's specific, else SAM
            if yolo_is_specific:
                return normalized_yolo, "YOLO", best_overlap
            else:
                return best_sam_class, "SAM", best_overlap
        
        else:
            # Low/no overlap: Use YOLO class
            if yolo_is_specific:
                return normalized_yolo, "YOLO", best_overlap
            else:
                # YOLO is generic and no SAM match - return unknown
                return "unknown", "YOLO", best_overlap
    
    def _get_sam_class_for_box(
        self,
        x1: int, y1: int, x2: int, y2: int,
        yolo_mask: Optional[np.ndarray],
        sam_regions: List[Tuple[np.ndarray, str]]
    ) -> str:
        """Legacy method - use _get_best_class instead."""
        waste_class, _, _ = self._get_best_class(x1, y1, x2, y2, yolo_mask, "cdw", sam_regions)
        return waste_class


def get_ensemble_detector(**kwargs) -> EnsembleDetector:
    """Factory function to create ensemble detector."""
    return EnsembleDetector(**kwargs)
