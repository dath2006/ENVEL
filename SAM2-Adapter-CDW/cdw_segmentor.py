import os
import yaml
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import models

class CDWSegmentor:
    """
    A wrapper class for the SAM2-Adapter-CDW Segmentation Model.
    """
    
    CLASSES = [
        'background', 'bin', 'concrete', 'fill dirt', 'timber', 
        'hard plastic', 'soft plastic', 'steel', 'fabric', 
        'cardboard', 'plaster board'
    ]
    
    PALETTE = [
        [0, 0, 0],        # background
        [128, 0, 0],      # bin
        [0, 128, 0],      # concrete
        [128, 128, 0],    # fill dirt
        [0, 0, 128],      # timber
        [128, 0, 128],    # hard plastic
        [0, 128, 128],    # soft plastic
        [128, 128, 128],  # steel
        [64, 0, 0],       # fabric
        [192, 0, 0],      # cardboard
        [64, 128, 0]      # plaster board
    ]

    def __init__(self, model_path, config_path, device=None):
        """
        Initialize the segmentor.
        
        Args:
            model_path (str): Path to .pth model file
            config_path (str): Path to .yaml config file
            device (str, optional): 'cuda' or 'cpu'. Defaults to auto-detect.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Initializing CDW Segmentor on {self.device}...")
        
        # Load Config
        with open(config_path, 'r') as f:
            self.config = yaml.load(f, Loader=yaml.FullLoader)
            
        model_config = self.config['model']
        self.inp_size = model_config['args']['inp_size']
        
        # Initialize Model
        self.model = models.make(model_config).to(self.device)
        
        # Load Weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint, strict=True)
        self.model.eval()
        print("Model loaded successfully.")
        
        # Preprocessing transform
        self.transform = transforms.Compose([
            transforms.Resize((self.inp_size, self.inp_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_input):
        """
        Run segmentation on an image.
        
        Args:
            image_input (str or PIL.Image): Path to image or PIL Image object
            
        Returns:
            dict: {
                'mask': np.array (H,W) with class indices,
                'color_mask': np.array (H,W,3) with RGB colors,
                'stats': list of dicts with usage statistics
            }
        """
        # Handle input
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        else:
            image = image_input.convert('RGB')
            
        original_size = image.size
        
        # Preprocess
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output_masks = self.model.infer(img_tensor)
            pred = torch.sigmoid(output_masks)
            
        pred = pred[0].cpu() # C, H, W
        
        # Post-process results
        class_mask = self._onehot_to_class_indices(pred)
        color_mask = self._onehot_to_rgb_mask(pred)
        
        # Resize masks back to original image size
        # Note: We resize the class mask using Nearest Neighbor to preserve integer classes
        class_mask_img = Image.fromarray(class_mask.astype(np.uint8))
        class_mask_resized = np.array(class_mask_img.resize(original_size, Image.NEAREST))
        
        color_mask_img = Image.fromarray(color_mask.astype(np.uint8))
        color_mask_resized = np.array(color_mask_img.resize(original_size, Image.NEAREST))

        stats = self._generate_statistics(class_mask_resized)
        
        return {
            'mask': class_mask_resized,
            'color_mask': color_mask_resized,
            'stats': stats
        }

    def _onehot_to_class_indices(self, mask):
        mask = mask.permute(1, 2, 0).numpy()
        return np.argmax(mask, axis=-1)

    def _onehot_to_rgb_mask(self, mask):
        mask = mask.permute(1, 2, 0).numpy()
        x = np.argmax(mask, axis=-1)
        colour_codes = np.array(self.PALETTE)
        return np.uint8(colour_codes[x.astype(np.uint8)])

    def _generate_statistics(self, class_indices):
        total_pixels = class_indices.size
        stats = []
        for idx, class_name in enumerate(self.CLASSES):
            pixel_count = np.sum(class_indices == idx)
            percentage = (pixel_count / total_pixels) * 100
            if pixel_count > 0:
                stats.append({
                    'class_id': idx,
                    'class_name': class_name,
                    'pixel_count': int(pixel_count),
                    'percentage': round(percentage, 2),
                    'color': self.PALETTE[idx]
                })
        return sorted(stats, key=lambda x: x['pixel_count'], reverse=True)
