"""
Dataset Preparation for Calculus Symbols
Builds a balanced dataset for calculus recognition using existing sources
and user-provided samples.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import random

TARGET_SIZE = (45, 45)
AUGMENT_FACTOR = 5

# Target class order (must match training class_names)
CALCULUS_CLASSES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'divide', 'equal', 'left_paren', 'minus', 'multiply', 'plus', 'right_paren',
    'x', 'y',
    'd', 'e', 'int', 'infty', 'pi',
    'sin', 'cos', 'tan', 'log'
]

# Map target classes to possible source folder names (ordered by preference)
CLASS_SOURCES = {
    '0': ['0'],
    '1': ['1'],
    '2': ['2'],
    '3': ['3'],
    '4': ['4'],
    '5': ['5'],
    '6': ['6'],
    '7': ['7'],
    '8': ['8'],
    '9': ['9'],
    'plus': ['+'],
    'minus': ['-'],
    'multiply': ['times', 'multiply'],
    'divide': ['div', 'divide', 'forward_slash'],
    'equal': ['='],
    'left_paren': ['('],
    'right_paren': [')'],
    'x': ['x', 'X'],
    'y': ['y', 'Y'],
    'd': ['d', 'D'],
    'e': ['e', 'E'],
    'int': ['int'],
    'pi': ['pi'],
    'infty': ['infty'],
    'sin': ['sin'],
    'cos': ['cos'],
    'tan': ['tan'],
    'log': ['log']
}


class CalculusDatasetPreparer:
    def __init__(self, sources, target_dir):
        self.sources = [Path(p) for p in sources]
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)

    def _find_source_images(self, class_name):
        candidates = CLASS_SOURCES.get(class_name, [class_name])
        images = []

        for source_dir in self.sources:
            for folder_name in candidates:
                folder_path = source_dir / folder_name
                if not folder_path.exists():
                    continue
                files = list(folder_path.glob('*.png')) + list(folder_path.glob('*.jpg')) + list(folder_path.glob('*.jpeg'))
                images.extend(files)

        return images

    def _preprocess(self, img, target_size=TARGET_SIZE):
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        h, w = img.shape
        scale = min(target_size[0] / h, target_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        if new_h > 0 and new_w > 0:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_resized = img

        canvas = np.zeros(target_size, dtype=img_resized.dtype)
        y_offset = (target_size[0] - new_h) // 2
        x_offset = (target_size[1] - new_w) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized
        canvas = canvas.astype(np.float32) / 255.0
        return canvas

    def _augment(self, img):
        img_uint8 = (img * 255).astype(np.uint8)
        h, w = img_uint8.shape

        angle = random.uniform(-10, 10)
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img_uint8, rotation_matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        scale = random.uniform(0.9, 1.1)
        new_h, new_w = int(h * scale), int(w * scale)
        if new_h > 0 and new_w > 0:
            scaled = cv2.resize(rotated, (new_w, new_h), interpolation=cv2.INTER_AREA)
            canvas = np.zeros_like(img_uint8)
            y_offset = max(0, (h - new_h) // 2)
            x_offset = max(0, (w - new_w) // 2)
            end_y = min(y_offset + new_h, h)
            end_x = min(x_offset + new_w, w)
            canvas[y_offset:end_y, x_offset:end_x] = scaled[:end_y - y_offset, :end_x - x_offset]
            scaled = canvas
        else:
            scaled = rotated

        tx = random.randint(-2, 2)
        ty = random.randint(-2, 2)
        translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv2.warpAffine(scaled, translation_matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if random.random() > 0.5:
            noise = np.random.normal(0, 5, translated.shape)
            noisy = translated.astype(np.float32) + noise
            noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        else:
            noisy = translated

        return noisy.astype(np.float32) / 255.0

    def create_dataset(self, augmentation_factor=AUGMENT_FACTOR, max_per_class=None):
        print("[INFO] Preparing calculus dataset...")
        for class_name in CALCULUS_CLASSES:
            images = self._find_source_images(class_name)
            if not images:
                print(f"[WARN] No images found for class '{class_name}'")
                continue

            target_path = self.target_dir / class_name
            target_path.mkdir(parents=True, exist_ok=True)

            if max_per_class and len(images) > max_per_class:
                images = random.sample(images, max_per_class)

            print(f"[INFO] {class_name}: {len(images)} base images")

            for idx, img_path in enumerate(images):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                processed = self._preprocess(img)

                base_filename = f"base_{idx:06d}.png"
                cv2.imwrite(str(target_path / base_filename), (processed * 255).astype(np.uint8))

                for aug_idx in range(1, augmentation_factor):
                    aug_img = self._augment(processed)
                    aug_filename = f"aug_{idx:06d}_{aug_idx:02d}.png"
                    cv2.imwrite(str(target_path / aug_filename), (aug_img * 255).astype(np.uint8))

    def create_balanced_dataset(self, base_samples_per_class=None, total_samples_per_class=None, augmentation_factor=AUGMENT_FACTOR):
        if base_samples_per_class is None:
            base_samples_per_class = {
                # Group A: simple symbols
                'plus': 900, 'minus': 900, 'equal': 900,
                'd': 900, 'e': 900,

                # Group B: medium complexity
                'pi': 1100, 'infty': 1100, 'int': 1100,

                # Group C: multi-character / high-risk
                'sin': 1300, 'cos': 1300, 'tan': 1300, 'log': 1300,

                # Group D: standard symbols (keep current)
                'multiply': 1350, 'divide': 1350,
                'left_paren': 1200, 'right_paren': 1200,
                'x': 1500, 'y': 1500
            }
            for digit in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']:
                base_samples_per_class[digit] = 1200

        if total_samples_per_class is None:
            total_samples_per_class = {
                # Group A: total 2000
                'plus': 2000, 'minus': 2000, 'equal': 2000,
                'd': 2000, 'e': 2000,

                # Group B: total 2600
                'pi': 2600, 'infty': 2600, 'int': 2600,

                # Group C: total 2000
                'sin': 2000, 'cos': 2000, 'tan': 2000, 'log': 2000
            }

        print("[INFO] Preparing balanced calculus dataset...")
        for class_name in CALCULUS_CLASSES:
            images = self._find_source_images(class_name)
            if not images:
                print(f"[WARN] No images found for class '{class_name}'")
                continue

            target_path = self.target_dir / class_name
            target_path.mkdir(parents=True, exist_ok=True)

            base_count = base_samples_per_class.get(class_name, 800)
            target_total = total_samples_per_class.get(class_name)

            if len(images) > base_count:
                images = random.sample(images, base_count)
            else:
                base_count = len(images)

            if target_total is None:
                augmentations_per_image = max(0, augmentation_factor - 1)
            else:
                target_total = max(target_total, base_count)
                target_aug = max(0, target_total - base_count)
                augmentations_per_image = int(np.ceil(target_aug / base_count))

            print(f"[INFO] {class_name}: {base_count} base images")

            for idx, img_path in enumerate(images):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                processed = self._preprocess(img)

                base_filename = f"base_{idx:06d}.png"
                cv2.imwrite(str(target_path / base_filename), (processed * 255).astype(np.uint8))

                for aug_idx in range(1, augmentations_per_image + 1):
                    aug_img = self._augment(processed)
                    aug_filename = f"aug_{idx:06d}_{aug_idx:02d}.png"
                    cv2.imwrite(str(target_path / aug_filename), (aug_img * 255).astype(np.uint8))

                if (idx + 1) % 100 == 0:
                    print(f"[PROGRESS] {class_name}: {idx + 1}/{base_count} base images processed")

    def create_splits(self, splits_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
        splits_dir = Path(splits_dir)
        for split in ['train', 'val', 'test']:
            (splits_dir / split).mkdir(parents=True, exist_ok=True)

        for class_name in CALCULUS_CLASSES:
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

            for split_images, split_name in [(train_images, 'train'), (val_images, 'val'), (test_images, 'test')]:
                split_class_dir = splits_dir / split_name / class_name
                split_class_dir.mkdir(parents=True, exist_ok=True)
                for img_path in split_images:
                    target_path = split_class_dir / img_path.name
                    if not target_path.exists():
                        target_path.write_bytes(img_path.read_bytes())


def main():
    project_root = Path(__file__).resolve().parents[1]
    raw_extracted = project_root / 'data' / 'raw' / 'extracted_images'
    crohme_extracted = project_root / 'data' / 'crohme_extracted'
    dataset_dir = project_root / 'data' / 'dataset_calculus'
    splits_dir = project_root / 'data' / 'splits_calculus'

    preparer = CalculusDatasetPreparer(
        sources=[raw_extracted, crohme_extracted],
        target_dir=dataset_dir
    )

    preparer.create_balanced_dataset(augmentation_factor=AUGMENT_FACTOR)
    preparer.create_splits(splits_dir)
    print("[DONE] Calculus dataset prepared.")


if __name__ == '__main__':
    main()
