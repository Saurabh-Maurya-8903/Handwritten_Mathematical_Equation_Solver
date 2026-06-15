# -*- coding: utf-8 -*-
"""
Simplified Training Script - Windows Compatible (No Emoji)
"""

import os
import sys
import warnings
import json

# Set environment variables BEFORE any imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Suppress all warnings
warnings.filterwarnings('ignore')

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau

class SimpleTrainer:
    def __init__(self, data_dir, model_save_dir):
        self.data_dir = data_dir
        self.model_save_dir = model_save_dir
        os.makedirs(model_save_dir, exist_ok=True)
        
        self.model = None
        self.training_state_file = os.path.join(model_save_dir, "training_state.json")
        self.state = {
            'completed_epochs': 0,
            'best_val_accuracy': 0.0,
            'best_epoch': 0,
            'no_improvement_count': 0,
        }
        self.load_state()
        
    def load_state(self):
        if os.path.exists(self.training_state_file):
            with open(self.training_state_file, 'r') as f:
                loaded_state = json.load(f)
            # Merge with defaults to handle old state files
            self.state.update(loaded_state)
            # Ensure no_improvement_count exists
            if 'no_improvement_count' not in self.state:
                self.state['no_improvement_count'] = 0
            print(f"[RESUME] Previous state loaded: {self.state['completed_epochs']} epochs completed")
    
    def save_state(self):
        with open(self.training_state_file, 'w') as f:
            json.dump(self.state, f)
    
    def build_model(self):
        print("[BUILD] Creating CNN model...")
        model = keras.Sequential([
            keras.layers.Input(shape=(45, 45, 3)),
            
            # Conv block 1
            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),
            
            # Conv block 2
            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),
            
            # Conv block 3
            keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),
            
            # Dense layers
            keras.layers.Flatten(),
            keras.layers.Dense(256, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(19, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0005),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[BUILD] Model created with {model.count_params():,} parameters")
        return model
    
    def load_datasets(self):
        print("[DATA] Loading datasets...")
        
        train_ds = keras.preprocessing.image_dataset_from_directory(
            os.path.join(self.data_dir, 'train'),
            seed=42,
            image_size=(45, 45),
            batch_size=64,
            label_mode='categorical'
        )
        
        val_ds = keras.preprocessing.image_dataset_from_directory(
            os.path.join(self.data_dir, 'val'),
            seed=42,
            image_size=(45, 45),
            batch_size=64,
            label_mode='categorical'
        )
        
        # Normalize
        def normalize(image, label):
            return image / 255.0, label
        
        train_ds = train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        
        print(f"[DATA] Datasets loaded successfully")
        return train_ds, val_ds
    
    def train(self, epochs=30):
        print(f"\n[TRAIN] Starting training for {epochs} epochs...")
        print(f"[TRAIN] Data directory: {self.data_dir}")
        print(f"[TRAIN] Model save directory: {self.model_save_dir}\n")
        
        # Always rebuild model (avoids graph mode issues with loaded models)
        self.model = self.build_model()
        
        # Load data
        train_ds, val_ds = self.load_datasets()
        
        # Callbacks
        class EpochCallback(Callback):
            def __init__(self, trainer):
                self.trainer = trainer
                self.early_stop = False
            
            def on_epoch_end(self, epoch, logs=None):
                epoch_num = epoch + 1
                val_acc = logs.get('val_accuracy', 0)
                
                # Save epoch
                epoch_path = os.path.join(self.trainer.model_save_dir, f"epoch_{epoch_num:02d}.h5")
                self.model.save(epoch_path)
                
                # Track best and check for improvement
                if val_acc > self.trainer.state['best_val_accuracy']:
                    self.trainer.state['best_val_accuracy'] = val_acc
                    self.trainer.state['best_epoch'] = epoch_num
                    self.trainer.state['no_improvement_count'] = 0
                    best_path = os.path.join(self.trainer.model_save_dir, "best_model.h5")
                    self.model.save(best_path)
                    print(f"[BEST] Epoch {epoch_num}: New best accuracy {val_acc:.4f}")
                else:
                    self.trainer.state['no_improvement_count'] += 1
                    print(f"[NO_IMPROVE] Epoch {epoch_num}: {self.trainer.state['no_improvement_count']}/5 epochs without improvement")
                    if self.trainer.state['no_improvement_count'] >= 5:
                        print(f"[EARLY_STOP] No improvement for 5 epochs - stopping training")
                        self.model.stop_training = True
                        self.early_stop = True
                
                self.trainer.state['completed_epochs'] = epoch_num
                self.trainer.save_state()
        
        callbacks = [
            EpochCallback(self),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7, verbose=1)
        ]
        
        # Train
        try:
            self.model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                initial_epoch=self.state['completed_epochs'],
                callbacks=callbacks,
                verbose=1
            )
            print(f"\n[SUCCESS] Training completed!")
            print(f"[BEST] Best model accuracy: {self.state['best_val_accuracy']:.4f} (epoch {self.state['best_epoch']})")
        except KeyboardInterrupt:
            print(f"\n[INTERRUPTED] Saving checkpoint at epoch {self.state['completed_epochs']}...")
            self.model.save(os.path.join(self.model_save_dir, "interrupted_model.h5"))
            self.save_state()
            print(f"[SAVED] Run again to resume from epoch {self.state['completed_epochs'] + 1}")

def main():
    print("\n" + "="*60)
    print("[CNN] MATH HANDWRITING RECOGNITION TRAINING")
    print("="*60)
    print("[INFO] Training merged diverse dataset (169,454 images)")
    print("[INFO] Target: 95%+ validation accuracy")
    print("="*60 + "\n")
    
    data_dir = "../data/merged_dataset"
    model_save_dir = "../ml/diverse_models"
    
    if not os.path.exists(data_dir):
        print(f"[ERROR] Data directory not found: {data_dir}")
        return
    
    trainer = SimpleTrainer(data_dir, model_save_dir)
    trainer.train(epochs=30)

if __name__ == "__main__":
    main()
