"""
Single Image Inference for SAM2-Adapter-CDW
Construction and Demolition Waste Segmentation

Usage: python infer_single.py --image test.jpeg --model model_CDW-Seg.pth --config configs/demo.yaml
"""

import argparse
import os
import yaml
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import json

# Import model registration
import models

# CDW Class definitions
CDW_CLASSES = [
    'background',
    'bin', 
    'concrete',
    'fill dirt',
    'timber',
    'hard plastic',
    'soft plastic',
    'steel',
    'fabric',
    'cardboard',
    'plaster board'
]

CDW_PALETTE = [
    [0, 0, 0],        # background - black
    [128, 0, 0],      # bin - dark red
    [0, 128, 0],      # concrete - green
    [128, 128, 0],    # fill dirt - yellow
    [0, 0, 128],      # timber - dark blue
    [128, 0, 128],    # hard plastic - purple
    [0, 128, 128],    # soft plastic - cyan
    [128, 128, 128],  # steel - gray
    [64, 0, 0],       # fabric - darker red
    [192, 0, 0],      # cardboard - bright red
    [64, 128, 0]      # plaster board - olive green
]


def onehot_to_mask(mask, palette):
    """
    Converts a mask (C, H, W) to RGB mask (H, W, 3)
    """
    mask = mask.permute(1, 2, 0).numpy()
    x = np.argmax(mask, axis=-1)
    colour_codes = np.array(palette)
    x = np.uint8(colour_codes[x.astype(np.uint8)])
    return x


def onehot_to_class_indices(mask):
    """
    Converts a mask (C, H, W) to class index map (H, W)
    """
    mask = mask.permute(1, 2, 0).numpy()
    x = np.argmax(mask, axis=-1)
    return x


def preprocess_image(image_path, inp_size=1024):
    """
    Preprocess image for model inference
    """
    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (width, height)
    
    transform = transforms.Compose([
        transforms.Resize((inp_size, inp_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0)  # Add batch dimension
    return img_tensor, img, original_size


def generate_class_statistics(class_indices, classes, palette):
    """
    Generate statistics for detected classes
    """
    total_pixels = class_indices.size
    stats = []
    
    for idx, class_name in enumerate(classes):
        pixel_count = np.sum(class_indices == idx)
        percentage = (pixel_count / total_pixels) * 100
        if pixel_count > 0:
            stats.append({
                'class_id': idx,
                'class_name': class_name,
                'pixel_count': int(pixel_count),
                'percentage': round(percentage, 2),
                'color_rgb': palette[idx]
            })
    
    # Sort by pixel count descending
    stats.sort(key=lambda x: x['pixel_count'], reverse=True)
    return stats


def create_legend_image(stats, palette, width=300, row_height=30):
    """
    Create a legend image showing detected classes
    """
    detected_classes = [s for s in stats if s['percentage'] > 0.1]  # Filter tiny segments
    height = len(detected_classes) * row_height + 40
    
    legend = Image.new('RGB', (width, height), (255, 255, 255))
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(legend)
    
    # Title
    draw.text((10, 10), "Detected Classes:", fill=(0, 0, 0))
    
    y_offset = 35
    for stat in detected_classes:
        color = tuple(stat['color_rgb'])
        # Color box
        draw.rectangle([10, y_offset, 30, y_offset + 20], fill=color, outline=(0, 0, 0))
        # Class name and percentage
        text = f"{stat['class_name']}: {stat['percentage']:.1f}%"
        draw.text((40, y_offset + 2), text, fill=(0, 0, 0))
        y_offset += row_height
    
    return legend


def main():
    parser = argparse.ArgumentParser(description='SAM2-Adapter-CDW Single Image Inference')
    parser.add_argument('--image', required=True, help='Input image path')
    parser.add_argument('--model', required=True, help='Model checkpoint path (.pth)')
    parser.add_argument('--config', required=True, help='Config file path (.yaml)')
    parser.add_argument('--output', default='output', help='Output directory')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load config
    print(f"Loading config from {args.config}...")
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # Get model parameters from config
    model_config = config['model']
    num_classes = model_config['args']['num_classes']
    inp_size = model_config['args']['inp_size']
    
    print(f"Model: {num_classes} classes, input size: {inp_size}x{inp_size}")
    
    # Check CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = models.make(model_config).to(device)
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    print("Model loaded successfully!")
    
    # Preprocess image
    print(f"Processing image: {args.image}")
    img_tensor, original_img, original_size = preprocess_image(args.image, inp_size)
    img_tensor = img_tensor.to(device)
    
    # Run inference
    print("Running inference...")
    with torch.no_grad():
        output_masks = model.infer(img_tensor)
        pred = torch.sigmoid(output_masks)
    
    # Process output
    pred = pred[0].cpu()  # Remove batch dimension
    
    # Convert to color mask
    color_mask = onehot_to_mask(pred, CDW_PALETTE)
    class_indices = onehot_to_class_indices(pred)
    
    # Generate statistics
    stats = generate_class_statistics(class_indices, CDW_CLASSES, CDW_PALETTE)
    
    # Get base filename
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    
    # Save color mask
    mask_path = os.path.join(args.output, f"{base_name}_mask.png")
    Image.fromarray(color_mask).save(mask_path)
    print(f"Saved mask to: {mask_path}")
    
    # Create overlay (resize mask to original size for overlay)
    mask_resized = Image.fromarray(color_mask).resize(original_size, Image.NEAREST)
    overlay = Image.blend(original_img.convert('RGB'), mask_resized, alpha=0.5)
    overlay_path = os.path.join(args.output, f"{base_name}_overlay.png")
    overlay.save(overlay_path)
    print(f"Saved overlay to: {overlay_path}")
    
    # Create annotated image with legend
    legend = create_legend_image(stats, CDW_PALETTE)
    
    # Combine original, mask, overlay, and legend
    combined_width = original_img.width * 3 + legend.width + 30
    combined_height = max(original_img.height, legend.height)
    combined = Image.new('RGB', (combined_width, combined_height), (255, 255, 255))
    
    # Paste images
    combined.paste(original_img, (0, 0))
    combined.paste(mask_resized, (original_img.width + 10, 0))
    combined.paste(overlay, (original_img.width * 2 + 20, 0))
    combined.paste(legend, (original_img.width * 3 + 30, 10))
    
    annotated_path = os.path.join(args.output, f"{base_name}_annotated.png")
    combined.save(annotated_path)
    print(f"Saved annotated to: {annotated_path}")
    
    # Save statistics as JSON
    report = {
        'input_image': args.image,
        'model': args.model,
        'image_size': list(original_size),
        'num_classes': num_classes,
        'detected_classes': stats
    }
    
    report_path = os.path.join(args.output, f"{base_name}_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to: {report_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("SEGMENTATION RESULTS")
    print("="*60)
    print(f"{'Class':<20} {'Pixels':<12} {'Percentage':<10}")
    print("-"*42)
    for stat in stats:
        print(f"{stat['class_name']:<20} {stat['pixel_count']:<12} {stat['percentage']:.2f}%")
    print("="*60)
    print(f"\nOutput files saved to: {args.output}/")


if __name__ == '__main__':
    main()
