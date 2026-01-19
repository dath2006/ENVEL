"""
Wrapper for SAM2-Adapter-CDW using Subprocess Bridge to handle Dependency Conflict.
"""
import sys
import os
import cv2
import json
import numpy as np
import base64
import tempfile
import subprocess
from typing import List, Dict, Any
from pathlib import Path
from config import settings

class CDWSegmentorWrapper:
    """
    Wraps the SAM2 model by calling a bridge script in a separate virtual environment.
    This resolves the conflict between Project venv (PyTorch 2.6) and SAM2 venv (MMCV 1.x).
    """
    
    # Map CDW classes to System classes
    # Now 1:1 for most, timber/steel normalized
    CLASS_MAPPING = {
        'concrete': 'concrete',
        'timber': 'wood', # Normalized
        'hard plastic': 'hard plastic',
        'soft plastic': 'soft plastic',
        'steel': 'metal', # Normalized
        'cardboard': 'cardboard',
        'plaster board': 'plaster board',
        'brick': 'brick', # Not in CDW_CLASSES but good safety
        'fill dirt': 'fill dirt',
        'bin': 'bin',
        'fabric': 'fabric',
        'background': 'other' # safety
    }

    def __init__(self, model_path: str, config_path: str):
        self.model_path = model_path
        self.config_path = config_path
        
        # Locate the SAM2 venv python
        # Assuming struct: d:\ENVEL\SAM2-Adapter-CDW\venv\Scripts\python.exe
        # Or relative to model_path
        cdw_root = Path(model_path).parent
        self.venv_python = cdw_root / "venv" / "Scripts" / "python.exe"
        self.bridge_script = cdw_root / "bridge_inference.py"
        
        if not self.venv_python.exists():
            # Fallback for dev - try to find it
            self.venv_python = Path(r"d:\ENVEL\SAM2-Adapter-CDW\venv\Scripts\python.exe")
            
        if not self.bridge_script.exists():
             self.bridge_script = Path(r"d:\ENVEL\SAM2-Adapter-CDW\bridge_inference.py")
             
        if not self.venv_python.exists():
            raise FileNotFoundError(f"Could not find SAM2 venv python at {self.venv_python}")

        print(f"[CDWWrapper] Initialized Bridge.")
        print(f"    Python: {self.venv_python}")
        print(f"    Script: {self.bridge_script}")

    def detect(self, image: np.ndarray, conf_threshold: float = None, apply_postprocessing: bool = True) -> List[Dict[str, Any]]:
        """
        Run inference via subprocess bridge.
        """
        if conf_threshold is None:
            conf_threshold = getattr(settings, 'MODEL_CONFIDENCE_THRESHOLD', 0.55)
        # 1. Save image to temp file
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
            
        cv2.imwrite(tmp_path, image)
        
        try:
            # 2. Convert paths to absolute strings
            cmd = [
                str(self.venv_python),
                str(self.bridge_script),
                "--image", tmp_path,
                "--model", str(self.model_path),
                "--config", str(self.config_path)
            ]
            
            # 3. Run Subprocess
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                print(f"[CDWWrapper] Bridge Error: {result.stderr}")
                print(f"[CDWWrapper] Bridge Stdout: {result.stdout}")
                return []
                
            # 4. Parse JSON
            output = json.loads(result.stdout)
            
            if output.get("status") == "error":
                print(f"[CDWWrapper] Inference Error: {output.get('message')}")
                print(output.get('traceback'))
                return []
                
            raw_detections = output.get("detections", [])
            detections = []
            
            for det in raw_detections:
                # Decode mask
                mask_b64 = det["mask_b64"]
                mask_bytes = base64.b64decode(mask_b64)
                mask_np = np.frombuffer(mask_bytes, np.uint8)
                mask_img = cv2.imdecode(mask_np, cv2.IMREAD_GRAYSCALE)
                
                # Bbox
                x1, y1, x2, y2 = det["bbox"]
                
                # Crops
                # Ensure coordinates are within bounds
                h, w = image.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                crop = image[y1:y2, x1:x2]
                mask_crop = mask_img[y1:y2, x1:x2]
                
                # Class mapping
                cdw_class = det["class_name"]
                print(f"[CDWWrapper] Detected: {cdw_class}, Confidence: {det['confidence']:.4f}")
                waste_class = self.CLASS_MAPPING.get(cdw_class, 'other')
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": det["confidence"], # 0.95
                    "original_class": cdw_class,
                    "waste_class": waste_class,
                    "crop": crop,
                    "mask": mask_img,
                    "mask_crop": mask_crop
                })
                
            # Filter by confidence
            detections = [d for d in detections if d["confidence"] >= conf_threshold]
            
            # Apply post-processing (NMS, size filtering)
            if apply_postprocessing and detections:
                from ml.models.mask_postprocessor import MaskPostProcessor
                h, w = image.shape[:2]
                processor = MaskPostProcessor(
                    iou_threshold=0.30,
                    min_area_ratio=0.01,  # Filter small segmentations (1% of image area)
                    max_area_ratio=1.0,   # Don't filter large masks
                    use_class_thresholds=True
                )
                detections = processor.process(detections, (h, w))
            
            return detections
            
        except Exception as e:
            print(f"[CDWWrapper] Exception: {e}")
            return []
        finally:
            # Cleanup temp file
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except:
                    pass

    @property
    def is_segmentation(self):
        return True
