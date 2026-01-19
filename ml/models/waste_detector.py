"""
Waste detection and segmentation model with configurable modes.
Supports: ensemble, segmentation-only, or detection-only modes.
"""
import torch
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import cv2

from config import settings


def get_detector(model_path: Optional[str] = None, use_ensemble: bool = None):
    """
    Factory function to get the detector.
    
    Args:
        model_path: Path to model weights (optional)
        use_ensemble: If True, use SAM+YOLO ensemble. If None, check settings.
        
    Detector options:
        - Ensemble (SAM+YOLO): Best for piles - SAM classifies, YOLO detects individuals
        - CDW (SAM2-Adapter): Best for single objects - accurate masks
        - YOLO: Fast but may misclassify materials
    """
    # Check if ensemble mode requested
    if use_ensemble is None:
        use_ensemble = getattr(settings, 'USE_ENSEMBLE', False)
    
    if use_ensemble:
        print("[get_detector] Using ENSEMBLE detector (SAM + YOLO)")
        from ml.models.ensemble_detector import EnsembleDetector
        return EnsembleDetector()
    
    # Check if we should use the SAM2-Adapter-CDW model
    model_path = model_path or getattr(settings, 'YOLO_MODEL', None)
    
    if model_path and ("CDW" in str(model_path) and "Seg" in str(model_path)):
        from ml.models.cdw_wrapper import CDWSegmentorWrapper
        config_path = str(Path(model_path).parent / "configs" / "demo.yaml") 
        if not Path(config_path).exists():
             config_path = r"d:\ENVEL\SAM2-Adapter-CDW\configs\demo.yaml"
        
        print(f"[get_detector] Initializing CDW Segmentor with {model_path}")
        return CDWSegmentorWrapper(model_path, config_path)

    return WasteDetector(
        model_path=model_path or r"d:\ENVEL\model\yolov11l_cdwaste_1280.pt",
        force_segmentation=True
    )


class WasteDetector:
    """
    YOLOv8-Seg based waste detector with configurable model source.
    Can use either Zenodo detection model or ReCoDeWaste segmentation model.
    """

    # Combined class mappings for both models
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
        "Plastic": "plastic",
        "Reinforcement": "metal", 
        "Timber": "wood"
    }

    def __init__(
        self, 
        model_path: Optional[str] = None,
        force_detection_only: bool = False,
        force_segmentation: bool = False
    ):
        """
        Initialize the waste detector.
        
        Args:
            model_path: Path to model weights
            force_detection_only: Use detection model only (Zenodo)
            force_segmentation: Use segmentation model only (ReCoDeWaste)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_segmentation = False
        
        # Determine model path based on mode
        if model_path:
            model_paths = [model_path]
        elif force_detection_only:
            model_paths = [r"d:\ENVEL\ml\models\weights\YOLOv11l.pt"]
        elif force_segmentation:
            model_paths = [r"d:\ENVEL\model\yolov11l_cdwaste_1280.pt"]
        else:
            # Default: use the CDWaste 1280px enhanced model
            model_paths = [
                r"d:\ENVEL\model\yolov11l_cdwaste_1280.pt",
            ]
        
        self.model = None
        self.model_loaded = False
        self.model_path = None
        
        for path in model_paths:
            if path and Path(path).exists():
                try:
                    print(f"[WasteDetector] Loading model from {path}...")
                    if YOLO is None:
                        print(f"[WasteDetector] Ultralytics YOLO not installed. Cannot load {path}")
                        continue
                    self.model = YOLO(str(path))
                    self.model.to(self.device)
                    self.model_loaded = True
                    self.model_path = Path(path)
                    
                    # Check if it's a segmentation model (by checking model task)
                    try:
                        self.is_segmentation = self.model.task == "segment"
                    except:
                        # Fallback to filename check
                        self.is_segmentation = "seg" in str(path).lower() or "cdwaste" in str(path).lower()
                    
                    print(f"[WasteDetector] Model loaded on {self.device}")
                    print(f"[WasteDetector] Segmentation: {self.is_segmentation}")
                    break
                except Exception as e:
                    print(f"[WasteDetector] Error loading {path}: {e}")
        
        if not self.model_loaded:
            print("[WasteDetector] No model loaded!")
    
    def detect(self, image: np.ndarray, conf_threshold: float = None, apply_postprocessing: bool = True) -> List[Dict[str, Any]]:
        """
        Detect and segment waste in an image.
        
        Args:
            image: BGR image (OpenCV format)
            conf_threshold: Confidence threshold (uses default from settings if None)
            apply_postprocessing: Whether to apply NMS, morphology, and filtering
            
        Returns:
            List of detection dictionaries
        """
        if not self.model:
            return []

        # Use lower threshold initially, post-processor will filter with class-specific thresholds
        if conf_threshold is None:
            conf_threshold = getattr(settings, 'MODEL_CONFIDENCE_THRESHOLD', 0.35)

        try:
            results = self.model(image, conf=conf_threshold, verbose=False)
            detections = []

            for result in results:
                boxes = result.boxes
                masks = result.masks if hasattr(result, 'masks') and result.masks is not None else None
                
                if boxes is None:
                    continue
                
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = result.names[cls_id]
                    
                    print(f"[WasteDetector] Detected: {cls_name}, Confidence: {conf:.4f}")

                    waste_class = self.CLASS_MAPPING.get(cls_name.lower()) or \
                                  self.CLASS_MAPPING.get(cls_name, "other")

                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                    crop = image[y1:y2, x1:x2]

                    detection = {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "original_class": cls_name,
                        "waste_class": waste_class,
                        "crop": crop,
                        "mask": None,
                        "mask_crop": None
                    }
                    
                    if masks is not None and i < len(masks):
                        mask_data = masks.data[i].cpu().numpy()
                        if mask_data.shape != image.shape[:2]:
                            mask_resized = cv2.resize(
                                mask_data.astype(np.float32), 
                                (image.shape[1], image.shape[0]),
                                interpolation=cv2.INTER_LINEAR
                            )
                        else:
                            mask_resized = mask_data
                        
                        mask_binary = (mask_resized > 0.5).astype(np.uint8)
                        detection["mask"] = mask_binary
                        detection["mask_crop"] = mask_binary[y1:y2, x1:x2]

                    detections.append(detection)

            # Apply post-processing (NMS, morphology, filtering)
            if apply_postprocessing and detections:
                from ml.models.mask_postprocessor import MaskPostProcessor
                processor = MaskPostProcessor(
                    iou_threshold=0.30,  # Updated to aggressive NMS
                    min_area_ratio=0.01,  # Filter small segmentations (1% of image area)
                    use_class_thresholds=True
                )
                detections = processor.process(detections, image.shape[:2])
                print(f"[WasteDetector] Post-processing: {len(detections)} detections after filtering")

            return detections
            
        except Exception as e:
            print(f"[WasteDetector] Error: {e}")
            import traceback
            traceback.print_exc()
            return []

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "loaded": self.model_loaded,
            "device": self.device,
            "segmentation": self.is_segmentation,
            "model_path": str(self.model_path) if self.model_path else None
        }

