"""
Dataset implementation for NEU Surface Defect Database.

Loads images from directory structure with categorical classification (single-label).
NEU dataset contains 6 types of surface defects with 300 samples each.
"""

import os
from typing import Optional, Tuple, List
from PIL import Image
import torch
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)


class NEUDataset(Dataset):
    """
    Dataset for NEU Surface Defect Database with single-label classification.
    
    NEU dataset structure:
    - 6 defect classes: crazing, inclusion, patches, pitted_surface, rolled_in_scale, scratches
    - 300 grayscale images per class (200x200 pixels)
    - Total: 1800 images
    - Typical split: 240 train + 60 validation per class
    
    Args:
        root_dir: Root directory containing class subdirectories
        class_names: List of class names (subdirectory names)
        transform: Torchvision transforms
        grayscale: Whether images are grayscale (default: True for NEU)
    """
    
    def __init__(
        self,
        root_dir: str,
        class_names: List[str],
        transform: Optional = None,
        grayscale: bool = True
    ):
        self.root_dir = root_dir
        self.class_names = class_names
        self.transform = transform
        self.grayscale = grayscale
        self.num_classes = len(class_names)
        
        # Create class to index mapping
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
        
        # Load all samples
        self.samples = []
        self._load_samples()
        
        logger.info(f"Loaded {len(self.samples)} samples from {self.num_classes} classes")
        self._log_class_distribution()
    
    def _load_samples(self) -> None:
        """Load all image paths and labels from directory structure."""
        for class_name in self.class_names:
            class_dir = os.path.join(self.root_dir, class_name)
            
            if not os.path.exists(class_dir):
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            # Load all images in this class directory
            image_files = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ]
            
            for img_file in image_files:
                img_path = os.path.join(class_dir, img_file)
                self.samples.append({
                    "image_path": img_path,
                    "label": class_idx,
                    "class_name": class_name
                })
    
    def _log_class_distribution(self) -> None:
        """Log the distribution of samples across classes."""
        class_counts = {class_name: 0 for class_name in self.class_names}
        
        for sample in self.samples:
            class_counts[sample["class_name"]] += 1
        
        logger.info("Class distribution:")
        for class_name, count in class_counts.items():
            logger.info(f"  {class_name}: {count} samples")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Tuple of (image_tensor, label)
        """
        sample = self.samples[idx]
        
        try:
            # Load image
            if self.grayscale:
                image_pil = Image.open(sample["image_path"]).convert("L")
                # Convert grayscale to 3-channel for pretrained models
                image_pil = image_pil.convert("RGB")
            else:
                image_pil = Image.open(sample["image_path"]).convert("RGB")
            
            # Apply transforms
            if self.transform:
                image_tensor = self.transform(image_pil)
            else:
                # Default: convert to tensor and normalize
                import torchvision.transforms as transforms
                default_transform = transforms.Compose([
                    transforms.ToTensor(),
                ])
                image_tensor = default_transform(image_pil)
            
            # Get label (single class index)
            label = sample["label"]
            
            return image_tensor, label
            
        except Exception as e:
            logger.error(f"Error loading sample {idx}: {sample['image_path']} - {e}")
            # Return dummy tensors
            dummy_image = torch.zeros(3, 200, 200)
            dummy_label = 0
            return dummy_image, dummy_label


if __name__ == "__main__":
    # Test dataset loading
    print("NEU Dataset implementation ready for use")
