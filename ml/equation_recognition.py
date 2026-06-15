"""
Step 5: Symbol Recognition + Step 6: Superscript Handling + Step 7: Equation Reconstruction
Complete pipeline for handwritten equation recognition
Following projectnotes.md roadmap for Phase 1 (Arithmetic + Algebra)
"""

import os
import cv2
import numpy as np
from pathlib import Path
import tensorflow as tf

from symbol_segmentation import SymbolSegmenter
from cnn_model import SymbolRecognitionCNN
from layout_analysis import LayoutAnalyzer

class EquationRecognizer:
    def __init__(self, model_path, class_mapping_path, superscript_bases=None):
        """
        Initialize the complete equation recognition pipeline
        """
        print("[INIT] Initializing Equation Recognition Pipeline...")
        
        # Initialize symbol segmenter
        self.segmenter = SymbolSegmenter()

        # Initialize 2D layout analyzer
        self.layout_analyzer = LayoutAnalyzer()
        
        # Initialize CNN model
        self.cnn = SymbolRecognitionCNN()
        self.cnn.load_class_mapping(class_mapping_path)
        self.cnn.load_model(model_path)
        
        # Superscripts are only valid after these base symbols (class names)
        self.superscript_bases = superscript_bases or ['x', 'y']

        print("[INIT] Pipeline initialized successfully")
    
    def detect_superscripts(self, boxes, symbols):
        """
        Step 6: Superscript Handling (Geometry)
        Detect when a symbol is positioned as a superscript above the previous symbol
        CRITICAL: Superscripts should only appear after variables (x, y), NOT after digits
        Rules:
        1. Previous symbol must be a variable (x or y)
        2. Current symbol must be positioned higher
        3. Current symbol must be smaller in size
        4. Must be close to previous symbol horizontally
        """
        if len(boxes) < 2:
            return [False] * len(boxes)
        
        superscript_flags = [False] * len(boxes)
        
        for i in range(1, len(boxes)):
            current_box = boxes[i]
            prev_box = boxes[i-1]
            prev_symbol = symbols[i-1]
            curr_symbol = symbols[i]
            
            curr_x, curr_y, curr_w, curr_h = current_box
            prev_x, prev_y, prev_w, prev_h = prev_box
            
            # Calculate vertical center positions
            curr_center_y = curr_y + curr_h / 2
            prev_center_y = prev_y + prev_h / 2
            
            # CRITICAL: Previous symbol MUST be a valid base symbol for superscript detection
            # This prevents "10" from being detected as "1^0"
            is_after_variable = prev_symbol in self.superscript_bases
            
            # CRITICAL: Current symbol must be a DIGIT (0-9)
            # Operators like +, -, *, / should NOT be superscripts
            is_digit = curr_symbol in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
            
            if not (is_after_variable and is_digit):
                continue  # Skip - superscripts only digits after variables
            
            # Check for superscript pattern
            # 1. Current symbol must be HIGHER (center_y significantly higher)
            # This is the PRIMARY indicator
            is_higher = curr_center_y < (prev_center_y - prev_h * 0.2)
            
            # 2. Current symbol should ideally be SMALLER, but allow similar sizes
            # Relaxed: allow up to 110% of previous height (slightly larger is OK)
            is_smaller_or_similar = curr_h <= prev_h * 1.1
            
            # 3. Current symbol must be CLOSE horizontally
            horizontal_gap = curr_x - (prev_x + prev_w)
            is_close_horizontal = horizontal_gap < prev_w * 1.5
            
            # Must be to the right
            is_to_right = curr_x >= (prev_x - prev_w)
            
            # DEBUG: Print all conditions
            print(f"[SUPERSCRIPT CHECK] Symbol {i} after '{prev_symbol}':")
            print(f"  is_after_variable={is_after_variable}")
            print(f"  is_higher={is_higher} (curr_center_y={curr_center_y:.1f} < threshold={prev_center_y - prev_h*0.2:.1f})")
            print(f"  is_smaller_or_similar={is_smaller_or_similar} (curr_h={curr_h} <= threshold={prev_h*1.1:.1f})")
            print(f"  is_close_horizontal={is_close_horizontal} (gap={horizontal_gap} < threshold={prev_w*1.5:.1f})")
            print(f"  is_to_right={is_to_right}")
            
            # Mark as superscript if ALL conditions met
            # PRIMARY: is_higher is most important - if it's positioned higher, it's likely a superscript
            if is_higher and is_smaller_or_similar and is_close_horizontal and is_to_right:
                superscript_flags[i] = True
                print(f"  -> SUPERSCRIPT DETECTED!")
        
        return superscript_flags

    def _build_linear_expression(self, symbol_items):
        """
        Build an expression string from a list of (box, symbol) pairs.
        """
        if not symbol_items:
            return ""

        symbol_items_sorted = sorted(symbol_items, key=lambda item: item[0][0])
        boxes = [item[0] for item in symbol_items_sorted]
        symbols = [item[1] for item in symbol_items_sorted]
        superscript_flags = self.detect_superscripts(boxes, symbols)

        return self.reconstruct_equation(symbols, boxes, superscript_flags)
    
    def reconstruct_equation(self, symbols, boxes, superscript_flags):
        """
        Step 7: Equation Reconstruction
        Combine predicted symbols with superscript handling
        """
        equation_parts = []
        
        for i, (symbol, box, is_superscript) in enumerate(zip(symbols, boxes, superscript_flags)):
            if is_superscript:
                # Handle superscript (e.g., x^2)
                if equation_parts:  # If there's a previous symbol
                    equation_parts[-1] += f"^{symbol}"
                else:
                    equation_parts.append(f"^{symbol}")
            else:
                # Regular symbol handling
                if symbol == 'plus':
                    equation_parts.append('+')
                elif symbol == 'minus':
                    equation_parts.append('-')
                elif symbol == 'multiply':
                    equation_parts.append('*')
                elif symbol == 'divide':
                    equation_parts.append('/')
                elif symbol == 'left_paren':
                    equation_parts.append('(')
                elif symbol == 'right_paren':
                    equation_parts.append(')')
                elif symbol == 'equal':
                    equation_parts.append('=')
                elif symbol == 'int':
                    equation_parts.append("\u222b")
                elif symbol == 'pi':
                    equation_parts.append('pi')
                elif symbol == 'infty':
                    equation_parts.append('oo')
                elif symbol == 'sin':
                    equation_parts.append('sin')
                elif symbol == 'cos':
                    equation_parts.append('cos')
                elif symbol == 'tan':
                    equation_parts.append('tan')
                elif symbol == 'log':
                    equation_parts.append('log')
                else:
                    equation_parts.append(symbol)
        
        # Join parts to form equation string
        equation = ''.join(equation_parts)
        
        # Clean up common patterns
        equation = equation.replace('**', '*')  # Fix double asterisks
        equation = equation.replace('*/', '/')  # Fix multiply/divide
        equation = equation.replace('/*', '/')  # Fix multiply/divide
        
        # CRITICAL FIX: Equals sign detected as two minus signs
        # The "=" symbol (two horizontal lines) gets detected as two separate "minus" symbols
        # So we replace "--" with "=" in post-processing
        equation = equation.replace('--', '=')
        
        return equation
    
    def recognize_equation(self, image):
        """
        Complete pipeline: Segmentation -> Recognition -> Reconstruction
        """
        print("[RECOGNIZE] Starting equation recognition...")
        
        # Step 4: Symbol Segmentation
        symbol_images, boxes, gray, binary = self.segmenter.segment_symbols(image)
        print(f"  Found {len(symbol_images)} symbols")
        
        if len(symbol_images) == 0:
            return {
                'error': 'No symbols detected',
                'equation': '',
                'symbols': [],
                'boxes': []
            }
        
        # Step 5: Symbol Recognition
        symbols = []
        confidences = []
        
        for i, symbol_img in enumerate(symbol_images):
            # Ensure correct shape and normalization
            if len(symbol_img.shape) == 2:
                # Normalize from [0,255] to [0,1] and add channel
                symbol_input = symbol_img / 255.0
                symbol_input = np.expand_dims(symbol_input, axis=-1)
            elif len(symbol_img.shape) == 3:
                # Assume already normalized
                symbol_input = symbol_img
            else:
                # Remove extra dimensions and normalize
                symbol_input = np.squeeze(symbol_img)
                if len(symbol_input.shape) == 2:
                    symbol_input = symbol_input / 255.0
                    symbol_input = np.expand_dims(symbol_input, axis=-1)
            
            # Add batch dimension for prediction
            symbol_batch = np.expand_dims(symbol_input, axis=0)
            
            # Predict symbol (pass single image, not batch)
            symbol, confidence = self.cnn.predict_symbol(symbol_input)
            symbols.append(symbol)
            confidences.append(confidence)
            
            print(f"    Symbol {i}: {symbol} (confidence: {confidence:.3f})")
        
        # Step 6: Superscript Detection (needs symbols list)
        superscript_flags = self.detect_superscripts(boxes, symbols)

        # 2D Layout Analysis for fraction bars
        bar_boxes = self.layout_analyzer.detect_fraction_bars(binary)
        fraction_structure = self.layout_analyzer.build_fraction_structure(boxes, symbols, bar_boxes)

        if fraction_structure:
            numerator_expr = self._build_linear_expression(fraction_structure["numerator"])
            denominator_expr = self._build_linear_expression(fraction_structure["denominator"])
            left_expr = self._build_linear_expression(fraction_structure["left"])
            right_expr = self._build_linear_expression(fraction_structure["right"])

            if numerator_expr and denominator_expr:
                fraction_expr = f"({numerator_expr})/({denominator_expr})"
                equation = f"{left_expr}{fraction_expr}{right_expr}"
            else:
                # Fallback to linear reconstruction if grouping was not clean
                equation = self.reconstruct_equation(symbols, boxes, superscript_flags)
        else:
            # Step 7: Equation Reconstruction
            equation = self.reconstruct_equation(symbols, boxes, superscript_flags)
        
        print(f"  Reconstructed equation: {equation}")
        
        # Calculate average confidence
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return {
            'equation': equation,
            'symbols': [{'class': s, 'confidence': c} for s, c in zip(symbols, confidences)],
            'avg_confidence': avg_confidence,
            'boxes': boxes,
            'superscripts': superscript_flags,
            'gray_image': gray,
            'binary_image': binary,
            'fraction_bars': bar_boxes
        }
    
    def visualize_recognition(self, image, result, save_path=None):
        """
        Visualize recognition results with symbols and predictions
        """
        vis_image = image.copy()
        if len(vis_image.shape) == 2:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
        
        symbols = result['symbols']
        boxes = result['boxes']
        confidences = result['confidences']
        superscripts = result['superscripts']
        
        # Draw bounding boxes with predictions
        for i, (box, symbol, conf, is_super) in enumerate(zip(boxes, symbols, confidences, superscripts)):
            x, y, w, h = box
            
            # Color based on confidence
            if conf > 0.8:
                color = (0, 255, 0)  # Green for high confidence
            elif conf > 0.6:
                color = (0, 255, 255)  # Yellow for medium confidence
            else:
                color = (0, 0, 255)  # Red for low confidence
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)
            
            # Draw label
            label = f"{symbol}"
            if is_super:
                label += "^"
            label += f" ({conf:.2f})"
            
            cv2.putText(vis_image, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Add equation text at the top
        equation = result['equation']
        cv2.putText(vis_image, f"Equation: {equation}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis_image, f"Equation: {equation}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        
        if save_path:
            cv2.imwrite(save_path, vis_image)
            print(f"  Visualization saved to: {save_path}")
        
        return vis_image

def test_recognition():
    """
    Test the complete recognition pipeline
    """
    print("[TEST] Testing Complete Equation Recognition Pipeline")
    print("=" * 60)

    project_root = Path(__file__).resolve().parents[1]
    
    # Check if model exists
    model_path = project_root / "ml" / "full_models" / "best_model.h5"
    class_mapping_path = project_root / "data" / "class_mapping.txt"
    
    if not model_path.exists():
        print(f"[ERROR] Model not found at: {model_path}")
        print("Please train the model first using: python ml/train_model.py")
        return
    
    # Initialize recognizer
    recognizer = EquationRecognizer(str(model_path), str(class_mapping_path))
    
    # Test with sample equations
    test_dir = project_root / "test_equations"
    if test_dir.exists():
        test_images = list(test_dir.glob("*.png"))
        
        for img_path in test_images:
            print(f"\n[PROCESS] Processing: {img_path.name}")
            print("-" * 40)
            
            # Load image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [ERROR] Could not load image")
                continue
            
            # Recognize equation
            result = recognizer.recognize_equation(img)
            
            if 'error' in result:
                print(f"  [ERROR] {result['error']}")
                continue
            
            # Visualize results
            vis_path = project_root / "ml" / f"recognition_result_{img_path.stem}.png"
            recognizer.visualize_recognition(img, result, vis_path)
            
            print(f"  [SUCCESS] Final equation: {result['equation']}")
    
    print("\n[SUCCESS] Recognition testing complete")

if __name__ == "__main__":
    test_recognition()
