"""
Step 4: Symbol Segmentation (Before Recognition)
Following projectnotes.md roadmap for Phase 1 (Arithmetic + Algebra)

Process:
1. Convert equation image to grayscale (if not already)
2. Threshold (Otsu's or adaptive)
3. Find contours for individual symbols
4. Extract bounding boxes
5. Sort boxes left-to-right, top-to-bottom for multi-line equations
6. Resize each symbol image → model input size (32x32)
7. Optional: filter out tiny contours (noise)
"""

import cv2
import numpy as np
from pathlib import Path
import os

class SymbolSegmenter:
    def __init__(self, target_size=(32, 32)):
        self.target_size = target_size
        
    def preprocess_equation_image(self, image):
        """
        Advanced preprocessing for photos of handwritten equations
        Designed to extract clean symbols from real-world images
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        print(f"[PREPROCESS] Input: {gray.shape}, range: {gray.min()}-{gray.max()}")
        
        # Step 1: Denoise the image to remove paper texture
        denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # Step 2: Equalize histogram for better contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Step 3: Gaussian blur
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 1)
        
        # Step 4: Multi-level thresholding to find best result
        # Try both Otsu's and manual threshold
        _, binary_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary_manual = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        
        # Use Otsu's result
        binary = binary_otsu
        
        # Step 5: Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Step 6: Check if inversion is needed
        white_pixels = np.sum(binary == 255)
        total = binary.shape[0] * binary.shape[1]
        white_ratio = white_pixels / total
        
        print(f"[PREPROCESS] Otsu result - white ratio: {white_ratio:.2%}")
        
        # If mostly white (>70%), we probably want black symbols, so invert
        if white_ratio > 0.7:
            print(f"[PREPROCESS] Inverting (too much white)")
            binary = cv2.bitwise_not(binary)
        
        return gray, binary
    
    def find_symbol_contours(self, binary_image):
        """
        Enhanced contour detection for real photos
        More robust to noise and variations
        """
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        filtered_contours = []
        
        # For photos, we need more lenient filtering
        image_area = binary_image.shape[0] * binary_image.shape[1]
        min_area = max(10, image_area // 50000)  # At least tiny symbols    
        max_area = image_area // 10  # At most 10% of image
        
        print(f"[SEGMENTATION] Image area: {image_area}, area range: {min_area}-{max_area}")
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(contour)
                if h > 0 and w > 0:
                    aspect_ratio = w / h
                    # Allow symbols with various shapes
                    if 0.1 <= aspect_ratio <= 10.0:
                        filtered_contours.append(contour)
        
        print(f"[SEGMENTATION] Found {len(contours)} contours, kept {len(filtered_contours)}")
        
        return filtered_contours
    
    def extract_bounding_boxes(self, contours, image_shape):
        """
        Extract bounding boxes from contours
        Returns list of (x, y, w, h) tuples
        """
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Add small padding around the symbol
            padding = 5
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image_shape[1] - x, w + 2 * padding)
            h = min(image_shape[0] - y, h + 2 * padding)
            
            boxes.append((x, y, w, h))
        
        return boxes
    
    def sort_bounding_boxes(self, boxes):
        """
        Sort bounding boxes left-to-right (primarily by x-coordinate)
        For simple single-line equations, just sort by x-coordinate
        """
        if not boxes:
            return []
        
        # For most handwritten equations, simply sorting left-to-right works best
        # Sort primarily by x-coordinate (left to right)
        sorted_boxes = sorted(boxes, key=lambda b: b[0])
        
        return sorted_boxes
    
    def segment_symbols(self, image):
        """
        Complete segmentation pipeline
        Returns list of segmented symbol images and their bounding boxes
        """
        # Preprocess image
        gray, binary = self.preprocess_equation_image(image)
        
        # Find contours
        contours = self.find_symbol_contours(binary)
        
        if len(contours) == 0:
            print("[SEGMENT] No contours found - check image preprocessing")
            return [], [], gray, binary
        
        # Extract bounding boxes
        boxes = self.extract_bounding_boxes(contours, image.shape)
        
        # Sort boxes
        sorted_boxes = self.sort_bounding_boxes(boxes)
        
        # Extract symbol images
        symbol_images = []
        for idx, (x, y, w, h) in enumerate(sorted_boxes):
            # Extract symbol from grayscale image
            padding = 2
            y_padded = max(0, y - padding)
            x_padded = max(0, x - padding)
            h_padded = min(gray.shape[0] - y_padded, h + 2 * padding)
            w_padded = min(gray.shape[1] - x_padded, w + 2 * padding)
            
            symbol = gray[y_padded:y_padded + h_padded, x_padded:x_padded + w_padded]
            
            # Resize to target size
            symbol_resized = self.resize_with_padding_enhanced(symbol)
            
            # Enhance symbol quality
            symbol_resized = self.enhance_symbol_quality(symbol_resized)
            
            symbol_images.append(symbol_resized)
        
        print(f"[SEGMENT] Extracted {len(symbol_images)} symbols")
        
        return symbol_images, sorted_boxes, gray, binary
    
    def resize_with_padding_enhanced(self, img, target_size=None):
        """
        Enhanced resizing with better interpolation to match training data
        """
        if target_size is None:
            target_size = self.target_size
            
        h, w = img.shape
        
        # Calculate scaling factor
        scale = min(target_size[0] / h, target_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Use INTER_AREA interpolation - SAME AS TRAINING DATA
        if new_h > 0 and new_w > 0:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_resized = img
        
        # CRITICAL: Create BLACK canvas (0) to match training data format!
        # Training data preprocessing uses np.zeros() for padding
        canvas = np.zeros(target_size, dtype=img_resized.dtype)
        y_offset = (target_size[0] - new_h) // 2
        x_offset = (target_size[1] - new_w) // 2
        
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized
        
        return canvas
    
    def enhance_symbol_quality(self, symbol):
        """
        Minimal enhancement - just ensure smooth edges like training data
        """
        # Training data already has good quality, so we minimize processing
        # Just apply very gentle smoothing to reduce any jagged edges from resize
        symbol_smooth = cv2.GaussianBlur(symbol, (1, 1), 0.2)
        
        return symbol_smooth.astype(np.uint8)
    
    def resize_with_padding(self, img, target_size=None):
        """
        Resize image while maintaining aspect ratio with padding
        Same approach as dataset preparation
        """
        if target_size is None:
            target_size = self.target_size
            
        h, w = img.shape
        
        # Calculate scaling factor
        scale = min(target_size[0] / h, target_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize
        if new_h > 0 and new_w > 0:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_resized = img
        
        # Create canvas and center the image
        canvas = np.zeros(target_size, dtype=img_resized.dtype)
        y_offset = (target_size[0] - new_h) // 2
        x_offset = (target_size[1] - new_w) // 2
        
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized
        
        return canvas
    
    def visualize_segmentation(self, original_image, boxes, save_path=None):
        """
        Visualize segmentation results on original image
        """
        vis_image = original_image.copy()
        if len(vis_image.shape) == 2:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
        
        # Draw bounding boxes
        for i, (x, y, w, h) in enumerate(boxes):
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis_image, str(i), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        if save_path:
            cv2.imwrite(save_path, vis_image)
        
        return vis_image

def test_segmentation():
    """
    Test symbol segmentation with sample images from test_equations folder
    """
    print("🧪 Testing Symbol Segmentation")
    print("=" * 40)
    
    segmenter = SymbolSegmenter()
    
    # Check test equations folder
    test_dir = Path("c:/Users/rajan/Desktop/major1/test_equations")
    if test_dir.exists():
        test_images = list(test_dir.glob("*.png"))
        if test_images:
            print(f"Found {len(test_images)} test images in test_equations folder")
            
            for img_path in test_images:
                print(f"\n📸 Processing: {img_path.name}")
                
                # Load image
                img = cv2.imread(str(img_path))
                if img is None:
                    print(f"  ❌ Could not load image")
                    continue
                
                # Segment symbols
                symbol_images, boxes, gray, binary = segmenter.segment_symbols(img)
                
                print(f"  Found {len(symbol_images)} symbols")
                
                # Print bounding box details
                for i, (x, y, w, h) in enumerate(boxes):
                    print(f"    Symbol {i}: x={x}, y={y}, w={w}, h={h}")
                
                # Visualize results
                vis_img = segmenter.visualize_segmentation(gray, boxes)
                output_path = f"c:/Users/rajan/Desktop/major1/ml/segmentation_result_{img_path.stem}.png"
                cv2.imwrite(output_path, vis_img)
                print(f"  ✅ Visualization saved to: {output_path}")
                
                # Save individual symbols
                symbols_dir = Path(f"c:/Users/rajan/Desktop/major1/ml/segmented_symbols_{img_path.stem}")
                symbols_dir.mkdir(exist_ok=True)
                
                for i, symbol_img in enumerate(symbol_images):
                    symbol_path = symbols_dir / f"symbol_{i:02d}.png"
                    # Convert to uint8 for saving
                    symbol_save = (symbol_img * 255).astype(np.uint8)
                    cv2.imwrite(str(symbol_path), symbol_save)
                
                print(f"  ✅ Individual symbols saved to: {symbols_dir}")
        else:
            print("No test images found in test_equations folder")
    else:
        print("test_equations directory not found")
    
    print("\n✅ Symbol segmentation testing complete")

if __name__ == "__main__":
    test_segmentation()
