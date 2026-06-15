"""
CNN Model and Data Generators - Required for training and recognition
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import os

class SymbolRecognitionCNN:
    def __init__(self, num_classes=19, input_shape=(32, 32, 1)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.class_mapping = {}
        
    def build_model(self):
        """Build CNN architecture as specified in projectnotes.md"""
        model = keras.Sequential([
            # Input layer
            keras.layers.Input(shape=self.input_shape),
            
            # First Conv block
            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),
            
            # Second Conv block
            keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),
            
            # Dense layers
            keras.layers.Flatten(),
            keras.layers.Dense(256, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model with projectnotes.md specifications
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def load_class_mapping(self, mapping_file):
        """Load class mapping from file"""
        self.class_mapping = {}
        with open(mapping_file, 'r') as f:
            for line in f:
                idx, class_name = line.strip().split(':')
                self.class_mapping[int(idx)] = class_name
        return self.class_mapping
    
    def predict_symbol(self, image):
        """
        Predict single symbol
        Args:
            image: Preprocessed image (32x32x1 or 32x32x3) or batch
        Returns:
            predicted_class, confidence
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        # Handle input shape
        if len(image.shape) == 4:  # Already batch dimension
            image_batch = image
        elif len(image.shape) == 3:  # Single image, add batch dimension
            image_batch = np.expand_dims(image, axis=0)
        elif len(image.shape) == 2:  # Grayscale without channel dimension
            image_batch = np.expand_dims(np.expand_dims(image, axis=-1), axis=0)
        else:
            raise ValueError(f"Invalid image shape: {image.shape}")
        
        # Convert grayscale to RGB if needed (new model expects 3 channels)
        if image_batch.shape[-1] == 1:
            image_batch = np.repeat(image_batch, 3, axis=-1)
        
        # Resize to expected input size (45x45 for new model)
        expected_size = 45
        if image_batch.shape[1] != expected_size or image_batch.shape[2] != expected_size:
            import cv2
            resized_batch = []
            for img in image_batch:
                resized = cv2.resize(img, (expected_size, expected_size))
                resized_batch.append(resized)
            image_batch = np.array(resized_batch)
        
        # CRITICAL: Normalize to [0, 1] range (model was trained on normalized data)
        if image_batch.max() > 1.0:
            image_batch = image_batch / 255.0
        
        # Predict
        predictions = self.model.predict(image_batch, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        predicted_class = self.class_mapping.get(predicted_idx, "unknown")
        
        return predicted_class, confidence
    
    def save_model(self, filepath):
        """Save trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model

def create_data_generators(data_dir, batch_size=32, img_size=(32, 32)):
    """
    Create data generators for training
    """
    print("🔄 Creating data generators...")
    
    # Data augmentation
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        fill_mode='nearest'
    )
    
    val_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    test_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=img_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical'
    )
    
    val_generator = val_datagen.flow_from_directory(
        os.path.join(data_dir, 'val'),
        target_size=img_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical'
    )
    
    test_generator = test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=img_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"✅ Data generators created:")
    print(f"  Train: {train_generator.samples} samples")
    print(f"  Validation: {val_generator.samples} samples")
    print(f"  Test: {test_generator.samples} samples")
    
    return train_generator, val_generator, test_generator
