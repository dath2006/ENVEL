"""
Bridge script for running SAM2 inference in a separate environment.
Outputs JSON results to stdout for the main process to consume.
"""
import sys
import os
import argparse
import json
import torch
import numpy as np
import cv2
import yaml
from PIL import Image
from torchvision import transforms
import base64

# Ensure current dir is in path to find 'models'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import SAM2 models (this script MUST run in SAM2 venv)
try:
    import models
except ImportError as e:
    print(json.dumps({"error": f"Failed to import models: {e}"}))
    sys.exit(1)

# CDW Classes
CDW_CLASSES = [
    'background', 'bin', 'concrete', 'fill dirt', 'timber', 
    'hard plastic', 'soft plastic', 'steel', 'fabric', 
    'cardboard', 'plaster board'
]

def encode_mask_rle(mask):
    """Simple RLE encoding to transfer mask via JSON."""
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return runs.tolist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()

    try:
        # Load Config
        with open(args.config, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        
        model_config = config['model']
        inp_size = model_config['args'].get('inp_size', 1024)
        
        # Initialize Model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.make(model_config).to(device)
        
        # Load Weights
        checkpoint = torch.load(args.model, map_location=device)
        model.load_state_dict(checkpoint, strict=True)
        model.eval()
        
        # Load Image
        image_cv = cv2.imread(args.image)
        if image_cv is None:
            raise ValueError(f"Could not read image: {args.image}")
            
        original_size = (image_cv.shape[1], image_cv.shape[0]) # W, H
        image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        
        # Preprocess
        transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        img_tensor = transform(image_pil).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output_masks = model.infer(img_tensor)
            pred = torch.sigmoid(output_masks)
            
        pred = pred[0].cpu()
        
        # Resize logic (Bilinear interpolate probabilities)
        pred_resized = torch.nn.functional.interpolate(
            pred.unsqueeze(0), 
            size=(original_size[1], original_size[0]), 
            mode='bilinear', 
            align_corners=False
        )[0]
        
        class_mask = torch.argmax(pred_resized, dim=0).numpy().astype(np.uint8)
        
        # Instance Extraction
        instances = []
        unique_classes = np.unique(class_mask)
        
        for cls_idx in unique_classes:
            if cls_idx == 0 or cls_idx >= len(CDW_CLASSES): continue
            
            class_name = CDW_CLASSES[cls_idx]
            binary_mask = (class_mask == cls_idx).astype(np.uint8)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
            
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < 500: continue
                
                x1 = int(stats[i, cv2.CC_STAT_LEFT])
                y1 = int(stats[i, cv2.CC_STAT_TOP])
                w_box = int(stats[i, cv2.CC_STAT_WIDTH])
                h_box = int(stats[i, cv2.CC_STAT_HEIGHT])
                x2 = x1 + w_box
                y2 = y1 + h_box
                
                # RLE Encode mask for transfer
                instance_mask = (labels == i).astype(np.uint8)
                
                # We can send lightweight polygon or just bbox and class for now
                # Or base64 encoded binary mask (compressed)
                _, buffer = cv2.imencode('.png', instance_mask)
                mask_b64 = base64.b64encode(buffer).decode('utf-8')
                
                # Calculate confidence (mean probability of the mask area)
                # pred_resized is [C, H, W] tensor, we need numpy for current class
                cls_prob_map = pred_resized[cls_idx].numpy()
                # Get probabilities only where mask is present
                mask_probs = cls_prob_map[instance_mask == 1]
                confidence = float(np.mean(mask_probs)) if mask_probs.size > 0 else 0.0

                instances.append({
                    "bbox": [x1, y1, x2, y2],
                    "class_name": class_name,
                    "confidence": confidence,
                    "mask_b64": mask_b64
                })
        
        print(json.dumps({"status": "success", "detections": instances}))
        
    except Exception as e:
        import traceback
        traceback_str = traceback.format_exc()
        print(json.dumps({"status": "error", "message": str(e), "traceback": traceback_str}))
        sys.exit(1)

if __name__ == "__main__":
    main()
