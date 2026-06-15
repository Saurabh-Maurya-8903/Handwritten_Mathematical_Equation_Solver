"""
Step 1: Dataset Preparation
Following projectnotes.md roadmap for Phase 1 (Arithmetic + Algebra)
"""

import os
import cv2
import numpy as np
from pathlib import Path
import shutil
from collections import defaultdict
import random

class DatasetPreparer:
    def __init__(self, source_dir, target_dir):
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        
        # Map folder names to clean class names (19 classes total)
        self.class_mapping = {
            '0': '0', '1': '1', '2': '2', '3': '3', '4': '4',
            '5': '5', '6': '6', '7': '7', '8': '8', '9': '9',
            '+': 'plus', '-': 'minus', 'times': 'multiply', 'div': 'divide',
            '=': 'equal', '(': 'left_paren', ')': 'right_paren',
            'X': 'x', 'y': 'y'
        }
        
    def check_source_data(self):
        """Check available classes and sample counts"""
        print("🔍 Checking source data...")
        class_counts = {}
        
        for class_folder in self.source_dir.iterdir():
            if class_folder.is_dir():
                count = len(list(class_folder.glob('*')))
                class_counts[class_folder.name] = count
                print(f"  {class_folder.name}: {count} images")
        
        return class_counts
    
    def preprocess_image_with_padding(self, img, target_size=(32, 32)):
        """
        Preprocess image with proper padding to avoid distortion
        - Resize while maintaining aspect ratio
        - Add padding to reach target size
        - Normalize pixel values
        """
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Get original dimensions
        h, w = img.shape
        
        # Calculate scaling factor to fit within target size while maintaining aspect ratio
        scale = min(target_size[0] / h, target_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize with proper interpolation
        if new_h > 0 and new_w > 0:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_resized = img
        
        # Create canvas with target size and center the resized image
        canvas = np.zeros(target_size, dtype=img_resized.dtype)
        
        # Calculate padding to center the image
        y_offset = (target_size[0] - new_h) // 2
        x_offset = (target_size[1] - new_w) // 2
        
        # Place the resized image in the center
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized
        
        # Normalize to [0, 1]
        canvas = canvas.astype(np.float32) / 255.0
        
        return canvas
    
    def create_balanced_dataset(self, base_samples_per_class=None, augmentation_factor=5):
        """
        Create balanced dataset with augmentation for real-time scenarios
        Following recommended dataset sizes with 5x augmentation
        """
        # Recommended base samples per symbol type
        recommended_bases = {
            'plus': 600, 'minus': 600, 'equal': 600,  # Arithmetic (simple)
            'multiply': 900, 'divide': 900,  # Arithmetic (medium)
            'x': 1000, 'y': 1000,  # Algebra letters
            'left_paren': 800, 'right_paren': 800,  # Parentheses
        }
        
        # Set base counts for digits
        for digit in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']:
            recommended_bases[digit] = 800
        
        print(f"\n📊 Creating balanced dataset with {augmentation_factor}x augmentation...")
        print("📋 Recommended base samples per class:")
        for class_name, base_count in recommended_bases.items():
            total_count = base_count * augmentation_factor
            print(f"  {class_name}: {base_count} base → {total_count} total (with {augmentation_factor}x augmentation)")
        
        for source_class, target_class in self.class_mapping.items():
            source_path = self.source_dir / source_class
            target_path = self.target_dir / target_class
            
            if not source_path.exists():
                print(f"⚠️  Warning: {source_class} not found in source")
                continue
                
            target_path.mkdir(parents=True, exist_ok=True)
            
            # Get all image files
            image_files = list(source_path.glob('*.png')) + list(source_path.glob('*.jpg')) + list(source_path.glob('*.jpeg'))
            
            if len(image_files) == 0:
                print(f"⚠️  No images found for {source_class}")
                continue
            
            # Determine base sample count for this class
            base_count = recommended_bases.get(target_class, 800)
            
            # Sample base images
            if len(image_files) > base_count:
                image_files = random.sample(image_files, base_count)
            else:
                base_count = len(image_files)  # Use all available if less than recommended
            
            print(f"  Processing {source_class} -> {target_class}: {base_count} base images")
            
            # Process base images with augmentation
            processed_count = 0
            for img_idx, img_path in enumerate(image_files):
                try:
                    # Read original image
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    
                    # Process base image with proper padding
                    processed_img = self.preprocess_image_with_padding(img)
                    
                    # Save base image
                    base_filename = f"base_{img_idx:06d}.png"
                    base_filepath = target_path / base_filename
                    
                    # Convert back to uint8 for saving
                    img_save = (processed_img * 255).astype(np.uint8)
                    cv2.imwrite(str(base_filepath), img_save)
                    processed_count += 1
                    
                    # Create augmented versions
                    for aug_idx in range(1, augmentation_factor):
                        aug_img = self.apply_augmentation(processed_img)
                        aug_filename = f"aug_{img_idx:06d}_{aug_idx:02d}.png"
                        aug_filepath = target_path / aug_filename
                        
                        aug_img_save = (aug_img * 255).astype(np.uint8)
                        cv2.imwrite(str(aug_filepath), aug_img_save)
                        processed_count += 1
                    
                except Exception as e:
                    print(f"    Error processing {img_path}: {e}")
                    continue
            
            total_expected = base_count * augmentation_factor
            print(f"    ✅ Successfully processed {processed_count}/{total_expected} images")
    
    def apply_augmentation(self, img):
        """
        Apply real-time augmentation for better generalization
        - Small rotations ±5–10°
        - Slight scaling ±10%
        - Small translation/shifts
        - Slight noise addition
        """
        # Convert back to uint8 for OpenCV operations
        img_uint8 = (img * 255).astype(np.uint8)
        
        try:
            # Random rotation (-10 to +10 degrees)
            angle = random.uniform(-10, 10)
            h, w = img_uint8.shape
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(img_uint8, rotation_matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            
            # Random scaling (0.9 to 1.1)
            scale = random.uniform(0.9, 1.1)
            new_h, new_w = int(h * scale), int(w * scale)
            if new_h > 0 and new_w > 0:
                scaled = cv2.resize(rotated, (new_w, new_h), interpolation=cv2.INTER_AREA)
                # Pad back to original size
                canvas = np.zeros_like(img_uint8)
                y_offset = max(0, (h - new_h) // 2)
                x_offset = max(0, (w - new_w) // 2)
                
                # Ensure we don't go out of bounds
                end_y = min(y_offset + new_h, h)
                end_x = min(x_offset + new_w, w)
                
                canvas[y_offset:end_y, x_offset:end_x] = scaled[:end_y-y_offset, :end_x-x_offset]
                scaled = canvas
            else:
                scaled = rotated
            
            # Random translation (±2 pixels)
            tx = random.randint(-2, 2)
            ty = random.randint(-2, 2)
            translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
            translated = cv2.warpAffine(scaled, translation_matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            
            # Random noise addition (safer approach)
            if random.random() > 0.5:  # Only add noise 50% of the time
                noise = np.random.normal(0, 5, translated.shape)  # Smaller noise
                noisy = translated.astype(np.float32) + noise
                noisy = np.clip(noisy, 0, 255).astype(np.uint8)
            else:
                noisy = translated
            
            # Normalize back to [0, 1]
            return noisy.astype(np.float32) / 255.0
            
        except Exception as e:
            print(f"    Augmentation failed, using original image: {e}")
            return img  # Return original image if augmentation fails
    
    def create_dataset_splits(self, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
        """
        Create train/validation/test splits
        Following projectnotes.md: 80% training, 10% validation, 10% test
        """
        print(f"\n🎲 Creating dataset splits ({train_ratio}/{val_ratio}/{test_ratio})...")
        
        # Create split directories
        splits_dir = self.target_dir.parent / "splits"
        for split in ['train', 'val', 'test']:
            (splits_dir / split).mkdir(parents=True, exist_ok=True)
        
        # Process each class
        for class_name in self.class_mapping.values():
            class_dir = self.target_dir / class_name
            if not class_dir.exists():
                continue
                
            images = list(class_dir.glob('*.png'))
            random.shuffle(images)
            
            n_total = len(images)
            n_train = int(n_total * train_ratio)
            n_val = int(n_total * val_ratio)
            
            train_images = images[:n_train]
            val_images = images[n_train:n_train + n_val]
            test_images = images[n_train + n_val:]
            
            # Copy images to split directories
            for split_images, split_name in [(train_images, 'train'), (val_images, 'val'), (test_images, 'test')]:
                split_class_dir = splits_dir / split_name / class_name
                split_class_dir.mkdir(parents=True, exist_ok=True)
                
                for img_path in split_images:
                    target_path = split_class_dir / img_path.name
                    shutil.copy2(img_path, target_path)
            
            print(f"  {class_name}: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")
    
    def generate_class_mapping_file(self):
        """Generate class mapping for model training"""
        print(f"\n📝 Generating class mapping file...")
        
        class_list = sorted(self.class_mapping.values())
        mapping_file = self.target_dir.parent / "class_mapping.txt"
        
        with open(mapping_file, 'w') as f:
            for idx, class_name in enumerate(class_list):
                f.write(f"{idx}:{class_name}\n")
        
        print(f"  ✅ Class mapping saved to {mapping_file}")
        print(f"  Classes ({len(class_list)}): {class_list}")

def main():
    # Paths
    source_dir = "c:/Users/rajan/Desktop/major1/data/new_data"
    target_dir = "c:/Users/rajan/Desktop/major1/data/dataset_phase1"
    
    print("🚀 Starting Step 1: Dataset Preparation")
    print("=" * 50)
    
    preparer = DatasetPreparer(source_dir, target_dir)
    
    # Step 1.1: Check source data
    class_counts = preparer.check_source_data()
    
    # Step 1.2: Create balanced dataset with augmentation
    preparer.create_balanced_dataset()
    
    # Step 1.3: Create train/val/test splits
    preparer.create_dataset_splits()
    
    # Step 1.4: Generate class mapping
    preparer.generate_class_mapping_file()
    
    print("\n✅ Step 1 Complete! Dataset ready for CNN training")
    print("📁 Dataset location:", target_dir)

if __name__ == "__main__":
    main()
