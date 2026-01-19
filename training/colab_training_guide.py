# C&D Waste Classification - Google Colab Training Notebook
# YOLOv8-seg Fine-tuning for Grade-Level Waste Assessment
# Based on: ReCoDeWaste + CWLD datasets with Grade-Split Classes

"""
=============================================================================
GOOGLE COLAB TRAINING IMPLEMENTATION PLAN
=============================================================================

This notebook provides end-to-end training for a C&D waste grading model.
Run each section sequentially in Google Colab (with GPU runtime).

SECTIONS:
1. Environment Setup
2. Dataset Acquisition & Preparation  
3. Grade-Split Class Configuration
4. Data Augmentation & Preprocessing
5. YOLOv8-seg Model Training
6. Post-Processing Logic for Grading
7. Evaluation & Metrics
8. Model Export & Deployment

REQUIREMENTS:
- Google Colab with GPU runtime (T4/V100 recommended)
- Google Drive for dataset storage (optional)
- ~10GB free disk space
"""

# =============================================================================
# SECTION 1: ENVIRONMENT SETUP
# =============================================================================

# Cell 1.1 - Check GPU availability
"""
!nvidia-smi
"""

# Cell 1.2 - Install dependencies
"""
# Install core libraries
!pip install ultralytics>=8.0.0 -q
!pip install roboflow -q
!pip install opencv-python-headless -q
!pip install albumentations -q
!pip install gdown -q

# Verify installation
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
"""

# Cell 1.3 - Import libraries
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import yaml
import json
from google.colab import drive
from google.colab import files
import shutil
import glob

# Mount Google Drive for persistent storage
drive.mount('/content/drive')

# Create project directory
PROJECT_DIR = Path('/content/cd_waste_grading')
PROJECT_DIR.mkdir(exist_ok=True)
os.chdir(PROJECT_DIR)
print(f"Working directory: {PROJECT_DIR}")
"""

# =============================================================================
# SECTION 2: DATASET ACQUISITION & PREPARATION
# =============================================================================

# Cell 2.1 - Dataset options
"""
# OPTION A: Download ReCoDeWaste dataset from Zenodo
# The CWLD dataset: https://zenodo.org/record/8333888

# Download CWLD dataset (Construction Waste Land Detection)
!pip install zenodo_get -q
!zenodo_get 8333888 -o /content/cwld_dataset

# OR OPTION B: Use Roboflow for pre-annotated waste datasets
# from roboflow import Roboflow
# rf = Roboflow(api_key="YOUR_API_KEY")
# project = rf.workspace("waste-detection").project("construction-waste")
# dataset = project.version(1).download("yolov8")

# OR OPTION C: Upload your own annotated dataset
# files.upload()  # Upload a zip file
# !unzip your_dataset.zip -d /content/dataset
"""

# Cell 2.2 - Explore dataset structure
"""
import os

def explore_dataset(dataset_path):
    '''Explore and display dataset structure'''
    print(f"\\nDataset path: {dataset_path}")
    print("=" * 50)
    
    for root, dirs, files in os.walk(dataset_path):
        level = root.replace(str(dataset_path), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        if level < 2:  # Limit depth
            subindent = ' ' * 2 * (level + 1)
            for file in files[:5]:  # Show first 5 files
                print(f'{subindent}{file}')
            if len(files) > 5:
                print(f'{subindent}... and {len(files)-5} more files')

explore_dataset('/content/cwld_dataset')
"""

# Cell 2.3 - Dataset reorganization for YOLOv8
"""
def reorganize_for_yolo(source_dir, dest_dir, train_ratio=0.8):
    '''
    Reorganize dataset to YOLOv8 format:
    dest_dir/
      images/
        train/
        val/
      labels/
        train/
        val/
    '''
    import random
    from shutil import copy2
    
    dest_path = Path(dest_dir)
    (dest_path / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (dest_path / 'images' / 'val').mkdir(parents=True, exist_ok=True)
    (dest_path / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    (dest_path / 'labels' / 'val').mkdir(parents=True, exist_ok=True)
    
    # Find all images
    images = list(Path(source_dir).rglob('*.jpg')) + \\
             list(Path(source_dir).rglob('*.png')) + \\
             list(Path(source_dir).rglob('*.tif'))
    
    random.shuffle(images)
    split_idx = int(len(images) * train_ratio)
    
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    print(f"Total images: {len(images)}")
    print(f"Train: {len(train_images)}, Val: {len(val_images)}")
    
    for img_path in train_images:
        copy2(img_path, dest_path / 'images' / 'train' / img_path.name)
        # Copy corresponding label if exists
        label_path = img_path.with_suffix('.txt')
        if label_path.exists():
            copy2(label_path, dest_path / 'labels' / 'train' / label_path.name)
    
    for img_path in val_images:
        copy2(img_path, dest_path / 'images' / 'val' / img_path.name)
        label_path = img_path.with_suffix('.txt')
        if label_path.exists():
            copy2(label_path, dest_path / 'labels' / 'val' / label_path.name)
    
    print("Dataset reorganized successfully!")
    return dest_path

# Run reorganization
DATASET_PATH = reorganize_for_yolo(
    source_dir='/content/cwld_dataset',
    dest_dir='/content/cd_waste_yolo',
    train_ratio=0.8
)
"""

# =============================================================================
# SECTION 3: GRADE-SPLIT CLASS CONFIGURATION
# =============================================================================

# Cell 3.1 - Define grading classes (THE KEY INNOVATION)
"""
# Grade-split class mapping based on the technical documentation
# Instead of just "brick", we have "brick_reuse" and "brick_waste"

GRADE_CLASSES = {
    # Material_Grade: class_id
    "brick_grade_a": 0,      # Premium reuse (clean, sharp corners)
    "brick_grade_b": 1,      # Standard reuse (minor mortar, slight chips)
    "brick_grade_c": 2,      # Recycle only (broken, heavy mortar)
    
    "concrete_grade_1": 3,   # Clean aggregate source (Type 1 RCA)
    "concrete_grade_2": 4,   # Contaminated (Type 2, needs processing)
    "concrete_grade_3": 5,   # Mixed debris (landfill)
    
    "steel_structural": 6,   # Clean, minimal rust, reusable
    "steel_corroded": 7,     # Pitted/scaled, needs processing
    "steel_scrap": 8,        # Heavy corrosion, melt only
    
    "wood_structural": 9,    # Clean timber, reusable
    "wood_salvage": 10,      # Minor defects, secondary use
    "wood_fuel": 11,         # Rotten/painted, burn only
    
    "plastic_hdpe": 12,      # High-value recyclable
    "plastic_pvc": 13,       # Lower value, separate stream
    "plastic_mixed": 14,     # Contaminated, energy recovery
    
    "other": 15              # Unclassified materials
}

# Visual grading criteria (for reference during annotation)
GRADING_CRITERIA = {
    "brick": {
        "grade_a": "Sharp edges, <5% mortar, Solidity >0.98",
        "grade_b": "<25% mortar, minor chipping (1 corner max)",
        "grade_c": ">25% mortar, multiple breaks, spalling visible"
    },
    "concrete": {
        "grade_1": "Clean, no wood/plastic/gypsum contamination",
        "grade_2": "Minor contamination, needs sorting",
        "grade_3": "Heavy contamination, mixed debris"
    },
    "steel": {
        "structural": "Surface rust only, straight, no pitting",
        "corroded": "Pitting visible, <5% section loss",
        "scrap": ">5% section loss, deformed"
    },
    "wood": {
        "structural": "No rot, splits <10% length, clean",
        "salvage": "Minor rot patches, nail holes visible",
        "fuel": "Extensive rot, paint, preservative"
    }
}

print("Grading classes defined:")
for cls_name, cls_id in GRADE_CLASSES.items():
    print(f"  {cls_id}: {cls_name}")
"""

# Cell 3.2 - Create data.yaml configuration
"""
def create_data_yaml(dataset_path, output_path='data.yaml'):
    '''Create YOLOv8 data configuration file'''
    
    config = {
        'path': str(dataset_path),
        'train': 'images/train',
        'val': 'images/val',
        'names': GRADE_CLASSES
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created {output_path}")
    print(yaml.dump(config, default_flow_style=False))
    return output_path

DATA_YAML = create_data_yaml(DATASET_PATH, '/content/cd_waste_grading/data.yaml')
"""

# Cell 3.3 - Annotation conversion utility (if needed)
"""
def convert_annotations_to_grade_split(label_dir, class_mapping):
    '''
    Convert standard waste annotations to grade-split format.
    This assumes you have existing labels with basic classes
    and will add grade suffixes based on visual analysis.
    
    For production, this should be done with a trained quality classifier
    or manual annotation refinement.
    '''
    label_files = list(Path(label_dir).glob('*.txt'))
    
    # Simple heuristic for demo: randomly assign grades
    # In production, use visual analysis or manual annotation
    import random
    
    for label_file in label_files:
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                old_class = int(parts[0])
                
                # Map to grade-split classes (demo logic)
                # In reality, this should be based on image analysis
                grade = random.choices(['_grade_a', '_grade_b', '_grade_c'], 
                                       weights=[0.3, 0.5, 0.2])[0]
                
                # Keep original format but update class
                new_class = min(old_class * 3 + random.randint(0, 2), 15)
                parts[0] = str(new_class)
                new_lines.append(' '.join(parts) + '\\n')
        
        with open(label_file, 'w') as f:
            f.writelines(new_lines)
    
    print(f"Converted {len(label_files)} annotation files")

# Note: Only run this if you have existing non-graded annotations
# convert_annotations_to_grade_split(DATASET_PATH / 'labels' / 'train', GRADE_CLASSES)
"""

# =============================================================================
# SECTION 4: DATA AUGMENTATION & PREPROCESSING
# =============================================================================

# Cell 4.1 - Visualization utilities
"""
def visualize_sample(image_path, label_path=None, class_names=None):
    '''Visualize a sample image with optional annotations'''
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(12, 8))
    plt.imshow(img)
    
    if label_path and Path(label_path).exists():
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    # YOLO format: class, x_center, y_center, width, height (normalized)
                    x_c, y_c, w, h = map(float, parts[1:5])
                    
                    img_h, img_w = img.shape[:2]
                    x1 = int((x_c - w/2) * img_w)
                    y1 = int((y_c - h/2) * img_h)
                    x2 = int((x_c + w/2) * img_w)
                    y2 = int((y_c + h/2) * img_h)
                    
                    plt.gca().add_patch(plt.Rectangle(
                        (x1, y1), x2-x1, y2-y1,
                        fill=False, edgecolor='red', linewidth=2
                    ))
                    
                    label = class_names.get(cls_id, str(cls_id)) if class_names else str(cls_id)
                    plt.text(x1, y1-5, label, color='red', fontsize=10, 
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.axis('off')
    plt.title(Path(image_path).name)
    plt.tight_layout()
    plt.show()

# Visualize a sample
train_images = list((DATASET_PATH / 'images' / 'train').glob('*.jpg'))
if train_images:
    sample_img = train_images[0]
    sample_lbl = DATASET_PATH / 'labels' / 'train' / sample_img.with_suffix('.txt').name
    visualize_sample(sample_img, sample_lbl, {v: k for k, v in GRADE_CLASSES.items()})
"""

# Cell 4.2 - Custom augmentation pipeline (optional)
"""
import albumentations as A

def get_augmentation_pipeline():
    '''
    Custom augmentation pipeline optimized for C&D waste.
    Based on the documentation recommendations.
    '''
    return A.Compose([
        # Geometric
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.5),  # Slight rotation only
        A.Affine(scale=(0.8, 1.2), p=0.3),
        
        # Color (conservative HSV augmentation)
        A.ColorJitter(
            brightness=0.2, 
            contrast=0.2,
            saturation=0.3,  # Higher - dust varies saturation
            hue=0.015,       # Lower - preserve material colors
            p=0.5
        ),
        
        # Blur and noise (simulate camera conditions)
        A.OneOf([
            A.GaussianBlur(blur_limit=3),
            A.MotionBlur(blur_limit=3),
        ], p=0.2),
        
        # Simulate conveyor belt conditions
        A.RandomShadow(p=0.2),
        A.RandomBrightnessContrast(p=0.3),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

# Note: YOLOv8 has built-in augmentations, but this can supplement
print("Custom augmentation pipeline defined")
"""

# =============================================================================
# SECTION 5: YOLOV8-SEG MODEL TRAINING
# =============================================================================

# Cell 5.1 - Load pretrained model
"""
from ultralytics import YOLO

# Choose model size based on your GPU
# yolov8n-seg: Nano (fastest, lowest accuracy)
# yolov8s-seg: Small (good balance)
# yolov8m-seg: Medium (recommended for texture detail)
# yolov8l-seg: Large (highest accuracy, slower)

MODEL_SIZE = 'yolov8m-seg'  # Medium recommended for grading
model = YOLO(f'{MODEL_SIZE}.pt')

print(f"Loaded {MODEL_SIZE} pretrained model")
print(f"Number of classes in pretrained: {len(model.names)}")
"""

# Cell 5.2 - Training configuration
"""
# Training hyperparameters optimized for C&D waste grading
# Based on the technical documentation recommendations

TRAINING_CONFIG = {
    # Data
    'data': DATA_YAML,
    'imgsz': 640,  # 640 standard, use 1280 for small objects (nails)
    
    # Training
    'epochs': 150,
    'batch': 16,  # Adjust based on GPU memory (16 for T4, 32 for V100)
    'patience': 50,  # Early stopping
    
    # Optimizer
    'optimizer': 'AdamW',
    'cos_lr': True,  # Cosine learning rate scheduler
    'lr0': 0.001,
    'lrf': 0.01,  # Final learning rate factor
    'weight_decay': 0.0005,
    
    # Augmentations (critical for C&D waste)
    'mosaic': 1.0,     # CRITICAL: Handle clutter/piles
    'degrees': 10.0,   # Slight rotation
    'scale': 0.5,      # Scale variation
    'fliplr': 0.5,     # Horizontal flip
    'hsv_h': 0.015,    # LOW: Preserve material colors
    'hsv_s': 0.7,      # HIGH: Handle dust variation
    'hsv_v': 0.4,
    
    # Loss weights
    'box': 7.5,
    'cls': 0.5,
    'dfl': 1.5,
    'mask': 4.0,  # INCREASED: Accurate segmentation for geometric checks
    
    # Other
    'workers': 4,
    'project': '/content/cd_waste_grading/runs',
    'name': 'waste_grading_v1',
    'exist_ok': True,
    'pretrained': True,
    'verbose': True,
    'save': True,
    'save_period': 10,  # Save checkpoint every 10 epochs
}

print("Training configuration:")
for key, value in TRAINING_CONFIG.items():
    print(f"  {key}: {value}")
"""

# Cell 5.3 - Start training
"""
# Train the model
print("Starting training...")
print("=" * 50)

results = model.train(**TRAINING_CONFIG)

print("\\nTraining completed!")
print(f"Best model saved to: {results.save_dir / 'weights' / 'best.pt'}")
"""

# Cell 5.4 - Monitor training (run in separate cell during training)
"""
# View training progress
from IPython.display import Image, display
import time

def show_training_progress():
    '''Display training curves'''
    results_dir = Path('/content/cd_waste_grading/runs/waste_grading_v1')
    
    curves = ['results.png', 'confusion_matrix.png', 'F1_curve.png', 'PR_curve.png']
    
    for curve in curves:
        curve_path = results_dir / curve
        if curve_path.exists():
            print(f"\\n{curve}:")
            display(Image(str(curve_path), width=800))

# Run periodically to check progress
# show_training_progress()
"""

# =============================================================================
# SECTION 6: POST-PROCESSING LOGIC FOR GRADING
# =============================================================================

# Cell 6.1 - Geometric grading utilities
"""
def calculate_mask_metrics(mask):
    '''
    Calculate geometric metrics from segmentation mask.
    Used for post-processing grade refinement.
    '''
    import cv2
    import numpy as np
    
    # Find contours
    contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                    cv2.RETR_EXTERNAL, 
                                    cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Get largest contour
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    
    if area < 100:  # Too small
        return None
    
    # Calculate convex hull
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    
    # Solidity: Mask_Area / ConvexHull_Area
    # Values < 0.95 indicate broken corners/damage
    solidity = area / hull_area if hull_area > 0 else 0
    
    # Bounding box aspect ratio
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / h if h > 0 else 0
    
    # Perimeter complexity (circularity)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    
    return {
        'area': area,
        'solidity': solidity,
        'aspect_ratio': aspect_ratio,
        'circularity': circularity,
        'bbox': (x, y, w, h)
    }

def refine_brick_grade(predicted_class, mask, hsv_image):
    '''
    Refine brick grade based on geometric and color analysis.
    Applies the grading logic from technical documentation.
    '''
    metrics = calculate_mask_metrics(mask)
    
    if metrics is None:
        return predicted_class, 0.5
    
    # Initialize with model prediction
    if 'brick_grade_a' in predicted_class:
        base_grade = 'a'
    elif 'brick_grade_b' in predicted_class:
        base_grade = 'b'
    else:
        base_grade = 'c'
    
    confidence_boost = 0.0
    
    # RULE 1: Solidity check (corner damage)
    if metrics['solidity'] < 0.90:
        # Significant corner damage -> downgrade to C
        base_grade = 'c'
        confidence_boost -= 0.1
    elif metrics['solidity'] < 0.95:
        # Minor damage -> cannot be Grade A
        if base_grade == 'a':
            base_grade = 'b'
    else:
        confidence_boost += 0.05
    
    # RULE 2: Aspect ratio check (standard brick ~2:1 to 3:1)
    if not (1.5 <= metrics['aspect_ratio'] <= 4.0):
        # Non-standard aspect suggests half-brick or broken
        if base_grade in ['a', 'b']:
            base_grade = 'c' if metrics['aspect_ratio'] < 1.0 else 'b'
    
    # RULE 3: Mortar coverage estimation (from color)
    # White/grey pixels on brick surface indicate mortar
    if hsv_image is not None:
        mask_bool = mask > 0
        saturation = hsv_image[:, :, 1][mask_bool]
        
        # Mortar is typically low saturation (grey/white)
        low_sat_ratio = np.sum(saturation < 50) / len(saturation) if len(saturation) > 0 else 0
        
        if low_sat_ratio > 0.25:  # >25% mortar
            base_grade = 'c'
        elif low_sat_ratio > 0.05:  # >5% mortar
            if base_grade == 'a':
                base_grade = 'b'
    
    final_class = f'brick_grade_{base_grade}'
    final_confidence = min(0.95, 0.7 + confidence_boost)
    
    return final_class, final_confidence

print("Post-processing functions defined")
"""

# Cell 6.2 - Full inference pipeline with grading
"""
def inference_with_grading(model, image_path, conf_threshold=0.4):
    '''
    Run inference and apply post-processing grade refinement.
    '''
    import cv2
    
    # Load image
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Run YOLO inference
    results = model(img, conf=conf_threshold, verbose=False)
    
    graded_detections = []
    
    for result in results:
        if result.masks is None:
            continue
            
        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes
        
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].cpu().numpy())
            conf = float(boxes.conf[i].cpu().numpy())
            box = boxes.xyxy[i].cpu().numpy()
            mask = masks[i]
            
            # Get class name
            class_name = result.names[cls_id]
            
            # Apply post-processing for bricks
            if 'brick' in class_name:
                # Resize mask to image size
                mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
                refined_class, refined_conf = refine_brick_grade(
                    class_name, mask_resized, img_hsv
                )
                class_name = refined_class
                conf = refined_conf
            
            graded_detections.append({
                'class': class_name,
                'confidence': conf,
                'bbox': box.tolist(),
                'mask': mask
            })
    
    return graded_detections, img_rgb

# Test inference
# detections, img = inference_with_grading(model, 'test_image.jpg')
"""

# =============================================================================
# SECTION 7: EVALUATION & METRICS
# =============================================================================

# Cell 7.1 - Validate trained model
"""
# Load best model
BEST_MODEL_PATH = '/content/cd_waste_grading/runs/waste_grading_v1/weights/best.pt'
model = YOLO(BEST_MODEL_PATH)

# Run validation
val_results = model.val(data=DATA_YAML, split='val')

print("\\nValidation Results:")
print(f"  mAP@50: {val_results.box.map50:.4f}")
print(f"  mAP@50-95: {val_results.box.map:.4f}")
print(f"  Mask mAP@50: {val_results.seg.map50:.4f}")
print(f"  Mask mAP@50-95: {val_results.seg.map:.4f}")
"""

# Cell 7.2 - Confusion matrix and class-wise metrics
"""
# Display confusion matrix
from IPython.display import Image, display

confusion_matrix_path = Path('/content/cd_waste_grading/runs/waste_grading_v1/confusion_matrix.png')
if confusion_matrix_path.exists():
    display(Image(str(confusion_matrix_path), width=1000))

# Per-class results
print("\\nPer-class AP@50:")
for i, ap in enumerate(val_results.box.ap50):
    class_name = list(GRADE_CLASSES.keys())[i] if i < len(GRADE_CLASSES) else f'class_{i}'
    print(f"  {class_name}: {ap:.4f}")
"""

# =============================================================================
# SECTION 8: MODEL EXPORT & DEPLOYMENT
# =============================================================================

# Cell 8.1 - Export to various formats
"""
# Export best model
model = YOLO(BEST_MODEL_PATH)

# PyTorch (.pt) - already saved
print("PyTorch model: Already saved")

# ONNX export (for cross-platform deployment)
model.export(format='onnx', imgsz=640, simplify=True)
print("Exported to ONNX")

# TorchScript (for production)
model.export(format='torchscript', imgsz=640)
print("Exported to TorchScript")

# TensorRT (for NVIDIA GPUs - optional)
# model.export(format='engine', imgsz=640)  # Requires TensorRT

print("\\nExported models saved in same directory as best.pt")
"""

# Cell 8.2 - Download model for local deployment
"""
# Copy best model to Drive for persistence
import shutil

DRIVE_MODEL_PATH = '/content/drive/MyDrive/cd_waste_models/'
os.makedirs(DRIVE_MODEL_PATH, exist_ok=True)

# Copy weights
shutil.copy(BEST_MODEL_PATH, DRIVE_MODEL_PATH + 'best.pt')
shutil.copy(BEST_MODEL_PATH.replace('.pt', '.onnx'), DRIVE_MODEL_PATH + 'best.onnx')

print(f"Models copied to Google Drive: {DRIVE_MODEL_PATH}")

# Download directly
from google.colab import files
files.download(BEST_MODEL_PATH)
"""

# Cell 8.3 - Integration instructions
"""
print('''
=============================================================================
INTEGRATION WITH LOCAL FASTAPI APPLICATION
=============================================================================

1. Download the trained model (best.pt) from Google Drive or direct download

2. Place in your project:
   d:/ENVEL/models/waste_grading_v1.pt

3. Update config/settings.py:
   YOLO_MODEL: str = "models/waste_grading_v1.pt"

4. Update ml/models/waste_detector.py:
   - The model will auto-detect the grade-split classes
   - Update GRADE_CLASSES mapping to match training

5. Restart your FastAPI server:
   python -m uvicorn app.main:app --reload

6. Test with construction waste images!

=============================================================================
''')
"""
