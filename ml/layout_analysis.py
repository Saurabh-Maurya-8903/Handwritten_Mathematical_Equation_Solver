"""
2D layout analysis for handwritten math expressions.
Detect fraction bars and group symbols into numerator/denominator regions.
"""

import cv2
import numpy as np


class LayoutAnalyzer:
    def __init__(self):
        pass

    def detect_fraction_bars(self, binary_image, min_width_ratio=0.15, max_height=6):
        """
        Detect horizontal fraction bars in a binary image.
        Returns list of bar boxes (x, y, w, h).
        """
        if binary_image is None or binary_image.size == 0:
            return []

        height, width = binary_image.shape
        kernel_width = max(15, width // 15)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))

        # Extract long horizontal strokes
        lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
        contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bar_boxes = []
        min_width = int(width * min_width_ratio)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w >= min_width and h <= max_height:
                bar_boxes.append((x, y, w, h))

        return bar_boxes

    def build_fraction_structure(self, boxes, symbols, bar_boxes, y_tolerance=3, x_margin=5):
        """
        Build a simple fraction structure around the widest bar.
        Returns dict with left/right/numerator/denominator symbol items.
        Each item is a (box, symbol) pair.
        """
        if not bar_boxes:
            return None

        bar = max(bar_boxes, key=lambda b: b[2])
        bar_x, bar_y, bar_w, bar_h = bar

        numerator = []
        denominator = []
        middle = []

        for box, symbol in zip(boxes, symbols):
            x, y, w, h = box
            center_y = y + h / 2
            if center_y < (bar_y - y_tolerance):
                numerator.append((box, symbol))
            elif center_y > (bar_y + bar_h + y_tolerance):
                denominator.append((box, symbol))
            else:
                middle.append((box, symbol))

        if not numerator or not denominator:
            return None

        # Compute fraction bounds to split left/right context
        all_boxes = [bar] + [b for b, _ in numerator] + [b for b, _ in denominator]
        min_x = min(b[0] for b in all_boxes)
        max_x = max(b[0] + b[2] for b in all_boxes)

        left = []
        right = []

        for box, symbol in zip(boxes, symbols):
            if (box, symbol) in numerator or (box, symbol) in denominator:
                continue

            center_x = box[0] + box[2] / 2
            if center_x < (min_x - x_margin):
                left.append((box, symbol))
            elif center_x > (max_x + x_margin):
                right.append((box, symbol))
            else:
                # Symbols overlapping the bar region are ignored for now
                pass

        return {
            "bar": bar,
            "numerator": numerator,
            "denominator": denominator,
            "left": left,
            "right": right,
            "middle": middle,
        }
