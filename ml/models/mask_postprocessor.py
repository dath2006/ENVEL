"""
Post-processing utilities for segmentation masks and detections.
Implements NMS, morphological cleanup, and filtering for improved results.
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional


class MaskPostProcessor:
    """
    Post-processor for improving segmentation quality.
    
    Features:
    - Non-Maximum Suppression (NMS) to remove overlapping detections
    - Morphological operations to clean mask edges
    - Size filtering to remove tiny/noise detections
    - Confidence thresholding with class-specific values
    """
    
    # Class-specific confidence thresholds (Balanced for ensemble detection)
    CLASS_THRESHOLDS = {
        "concrete": 0.45,   # Lowered - common material
        "metal": 0.50,      # Lowered from 0.85 - was too aggressive
        "plastic": 0.50,    # Lowered from 0.85 - was too aggressive
        "hard plastic": 0.50,
        "soft plastic": 0.50,
        "brick": 0.40,
        "wood": 0.40,
        "cardboard": 0.45,
        "other": 0.50,
        "unknown": 0.45,    # For SAM class misses
    }
    
    DEFAULT_THRESHOLD = 0.40
    
    def __init__(
        self,
        iou_threshold: float = 0.50,    # Higher IoU = preserve more overlapping detections
        min_area_ratio: float = 0.001,  # Min 0.1% of image area (keep smaller pieces)
        max_area_ratio: float = 1.0,    # Max 100% - don't filter large masks
        morphology_kernel_size: int = 5,
        use_class_thresholds: bool = True
    ):
        """
        Initialize the post-processor.
        
        Args:
            iou_threshold: IoU threshold for NMS
            min_area_ratio: Minimum detection area as ratio of image area
            max_area_ratio: Maximum detection area as ratio of image area
            morphology_kernel_size: Kernel size for morphological operations
            use_class_thresholds: Whether to use class-specific thresholds
        """
        self.iou_threshold = iou_threshold
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.kernel_size = morphology_kernel_size
        self.use_class_thresholds = use_class_thresholds
        
        # Create morphology kernels
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (morphology_kernel_size, morphology_kernel_size)
        )
    
    def process(
        self, 
        detections: List[Dict[str, Any]], 
        image_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """
        Apply all post-processing steps to detections.
        
        Args:
            detections: List of detection dictionaries from detector
            image_shape: (height, width) of the original image
            
        Returns:
            Filtered and cleaned list of detections
        """
        if not detections:
            return []
        
        image_area = image_shape[0] * image_shape[1]
        
        # Step 1: Apply class-specific confidence thresholds
        detections = self._filter_by_confidence(detections)
        
        # Step 2: Apply size filtering
        detections = self._filter_by_size(detections, image_area)
        
        # Step 3: Clean masks with morphological operations
        detections = self._clean_masks(detections)
        
        # Step 4: Apply NMS to remove overlapping detections
        detections = self._apply_nms(detections)
        
        # Step 5: Sort by confidence
        detections.sort(key=lambda x: x["confidence"], reverse=True)
        
        return detections
    
    def _filter_by_confidence(
        self, 
        detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Filter detections by class-specific confidence thresholds."""
        if not self.use_class_thresholds:
            return [d for d in detections if d["confidence"] >= self.DEFAULT_THRESHOLD]
        
        filtered = []
        for det in detections:
            waste_class = det.get("waste_class", "other").lower()
            threshold = self.CLASS_THRESHOLDS.get(waste_class, self.DEFAULT_THRESHOLD)
            
            if det["confidence"] >= threshold:
                filtered.append(det)
        
        return filtered
    
    def _filter_by_size(
        self, 
        detections: List[Dict[str, Any]], 
        image_area: int
    ) -> List[Dict[str, Any]]:
        """
        Filter detections that are too small or too large.
        Uses actual mask pixel area when available for accurate filtering.
        """
        min_area = image_area * self.min_area_ratio
        max_area = image_area * self.max_area_ratio
        
        filtered = []
        for det in detections:
            # Prefer mask area over bounding box area for accurate filtering
            mask = det.get("mask")
            if mask is not None and mask.size > 0:
                # Count actual mask pixels (1s in binary mask)
                det_area = int(np.sum(mask > 0))
            else:
                # Fallback to bounding box area
                bbox = det["bbox"]
                det_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            
            if min_area <= det_area <= max_area:
                filtered.append(det)
        
        return filtered
    
    def _clean_masks(
        self, 
        detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply morphological operations to clean mask edges."""
        for det in detections:
            mask = det.get("mask")
            if mask is None or mask.size == 0:
                continue
            
            # Ensure mask is uint8
            mask = mask.astype(np.uint8)
            if mask.max() == 1:
                mask = mask * 255
            
            # Opening: removes small noise (erosion then dilation)
            opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            
            # Closing: fills small holes (dilation then erosion)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.kernel)
            
            # Convert back to binary (0/1)
            det["mask"] = (closed > 127).astype(np.uint8)
            
            # Update mask crop if it exists
            if det.get("mask_crop") is not None:
                bbox = det["bbox"]
                det["mask_crop"] = det["mask"][bbox[1]:bbox[3], bbox[0]:bbox[2]]
        
        return detections
    
    def _apply_nms(
        self, 
        detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply Non-Maximum Suppression to remove overlapping detections."""
        if len(detections) <= 1:
            return detections
        
        # Extract boxes and scores for NMS
        boxes = np.array([d["bbox"] for d in detections], dtype=np.float32)
        scores = np.array([d["confidence"] for d in detections], dtype=np.float32)
        
        # Apply OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            bboxes=boxes.tolist(),
            scores=scores.tolist(),
            score_threshold=0.0,  # Already filtered by confidence
            nms_threshold=self.iou_threshold
        )
        
        # Handle different OpenCV versions
        if len(indices) > 0:
            if isinstance(indices, np.ndarray):
                indices = indices.flatten()
            else:
                indices = [i[0] if isinstance(i, (list, tuple)) else i for i in indices]
            
            return [detections[i] for i in indices]
        
        return []
    
    def refine_mask_with_grabcut(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: List[int],
        iterations: int = 3
    ) -> np.ndarray:
        """
        Optional: Refine mask boundaries using GrabCut.
        Use sparingly as it's computationally expensive.
        """
        if mask is None or mask.size == 0:
            return mask
        
        x1, y1, x2, y2 = bbox
        rect = (x1, y1, x2 - x1, y2 - y1)
        
        # Initialize mask for GrabCut
        gc_mask = np.zeros(mask.shape, dtype=np.uint8)
        gc_mask[mask > 0] = cv2.GC_PR_FGD
        gc_mask[mask == 0] = cv2.GC_PR_BGD
        
        # GrabCut models
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        
        try:
            cv2.grabCut(
                image, gc_mask, rect,
                bgd_model, fgd_model,
                iterations,
                cv2.GC_INIT_WITH_MASK
            )
            
            # Extract foreground
            refined = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                1, 0
            ).astype(np.uint8)
            
            return refined
        except cv2.error:
            # Return original mask if GrabCut fails
            return mask


def apply_post_processing(
    detections: List[Dict[str, Any]], 
    image: np.ndarray,
    iou_threshold: float = 0.45,
    min_area_ratio: float = 0.005
) -> List[Dict[str, Any]]:
    """
    Convenience function to apply post-processing.
    
    Args:
        detections: Raw detections from detector
        image: Original image (for shape reference)
        iou_threshold: NMS IoU threshold
        min_area_ratio: Minimum detection area ratio
        
    Returns:
        Post-processed detections
    """
    processor = MaskPostProcessor(
        iou_threshold=iou_threshold,
        min_area_ratio=min_area_ratio
    )
    return processor.process(detections, image.shape[:2])
