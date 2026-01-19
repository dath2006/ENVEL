"""
FastSAM-based Ensemble Detector.
Combines Zenodo (Detection) + ReCoDeWaste (Detection) + FastSAM (Segmentation).
"""
import torch
import numpy as np
import cv2
from ultralytics import YOLO, FastSAM
from pathlib import Path
from typing import List, Dict, Any, Optional
from ml.models.ensemble_detector import EnsembleDetector

class FastSAMEnsemble(EnsembleDetector):
    """
    Advanced ensemble that uses:
    1. Zenodo Model: For detecting Construction materials (Concrete, Bricks, etc.)
    2. ReCoDeWaste Model: For detecting Waste specific items (Cardboard, Soft Plastic)
    3. FastSAM: For generating high-quality segmentation masks and validating detections
    """
    
    def __init__(
        self,
        zenodo_model_path: str = r"d:\ENVEL\ml\models\weights\YOLOv11l.pt",
        recodewaste_model_path: str = r"D:\ENVEL\runs\segment\recodewaste_seg\weights\best.pt",
        fastsam_model_path: str = "FastSAM-x.pt",  # Uses Extra Large model for best quality
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.3
    ):
        # Initialize parent (loads Zenodo and ReCoDeWaste)
        super().__init__(
            zenodo_model_path=zenodo_model_path, 
            recodewaste_model_path=recodewaste_model_path,
            iou_threshold=iou_threshold
        )
        
        self.fastsam_model = None
        try:
            print(f"[FastSAMEnsemble] Loading FastSAM model from {fastsam_model_path}...")
            self.fastsam_model = FastSAM(fastsam_model_path)
            # FastSAM doesn't always support .to(device) directly depending on version, 
            # but usually it auto-detects. safely try:
            if hasattr(self.fastsam_model, 'to'):
                self.fastsam_model.to(self.device)
            print(f"[FastSAMEnsemble] FastSAM loaded.")
        except Exception as e:
            print(f"[FastSAMEnsemble] Error loading FastSAM: {e}")

    def detect(self, image: np.ndarray, conf_threshold: float = 0.4) -> List[Dict[str, Any]]:
        """
        Run the full FastSAM Ensemble pipeline.
        """
        # Step 1: Get merged detections (Boxes + Classes) from the base ensemble
        # We temporarily use the parent class's detect method to get initial proposals
        print("[FastSAMEnsemble] Generating detection proposals...")
        initial_detections = super().detect(image, conf_threshold)
        
        if not self.fastsam_model or not initial_detections:
            return initial_detections
            
        print(f"[FastSAMEnsemble] Processing {len(initial_detections)} proposals with FastSAM...")
        
        final_detections = []
        
        # Robust processing: Process each box individually to ensure correct association
        # Batch processing can sometimes lead to mismatched counts in some FastSAM versions
        
        for i, det in enumerate(initial_detections):
            try:
                # FastSAM inference with bbox prompt
                # usage: model.predict(image, bboxes=[box], ...)
                res = self.fastsam_model(
                    image, 
                    bboxes=[det["bbox"]], 
                    device=self.device, 
                    retina_masks=True, 
                    conf=conf_threshold, 
                    verbose=False
                )
                
                if res and res[0].masks is not None:
                    # Get the mask (first one, as we sent one box)
                    mask_data = res[0].masks.data[0].cpu().numpy()
                    
                    if mask_data.shape != image.shape[:2]:
                         mask_data = cv2.resize(mask_data, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
                    
                    mask_binary = (mask_data > 0.5).astype(np.uint8)
                    
                    # Validation 1: Absolute Area
                    area = np.sum(mask_binary)
                    
                    # Validation 2: Fill Ratio (Mask Area / Box Area)
                    # A good detection should have the object fill a reasonable part of the box
                    box_w = det['bbox'][2] - det['bbox'][0]
                    box_h = det['bbox'][3] - det['bbox'][1]
                    box_area = box_w * box_h
                    fill_ratio = area / (box_area + 1e-6)
                    
                    if area < 50: # Minimum 50 pixels
                        # print(f"[FastSAMEnsemble] Dropping small mask: {area}px")
                        continue
                        
                    if fill_ratio < 0.1: # Minimum 10% fill
                        # print(f"[FastSAMEnsemble] Dropping low fill ratio: {fill_ratio:.2f}")
                        continue
                        
                    # Valid detection
                    det["mask"] = mask_binary
                    det["mask_crop"] = mask_binary[det['bbox'][1]:det['bbox'][3], det['bbox'][0]:det['bbox'][2]]
                    det["source"] = det.get("source", "unknown") + "+fastsam"
                    
                    final_detections.append(det)
                    
            except Exception as e:
                print(f"[FastSAMEnsemble] Error processing box {i}: {e}")
                # Optional: Keep detection without mask? 
                # User wants to reduce false positives, so better to drop if validation fails.
                continue

        print(f"[FastSAMEnsemble] Kept {len(final_detections)} verified detections (filtered from {len(initial_detections)})")
        return final_detections

    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info["fastsam_loaded"] = self.fastsam_model is not None
        info["mode"] = "fastsam_ensemble"
        return info
