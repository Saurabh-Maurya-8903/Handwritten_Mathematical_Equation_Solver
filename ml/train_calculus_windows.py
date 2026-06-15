"""
Training script for calculus symbol recognition (Windows-friendly).
"""

import os
import json
import warnings
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

warnings.filterwarnings('ignore')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau

from dataset_preparation_calculus import CALCULUS_CLASSES


class CalculusTrainer:
    def __init__(self, data_dir, model_save_dir, mapping_path):
        self.data_dir = data_dir
        self.model_save_dir = model_save_dir
        self.mapping_path = mapping_path
        os.makedirs(model_save_dir, exist_ok=True)

        self.model = None
        self.training_state_file = os.path.join(model_save_dir, 'training_state.json')
        self.state = {
            'completed_epochs': 0,
            'best_val_accuracy': 0.0,
            'best_epoch': 0,
            'no_improvement_count': 0
        }
        self._load_state()

    def _load_state(self):
        if os.path.exists(self.training_state_file):
            with open(self.training_state_file, 'r') as f:
                loaded_state = json.load(f)
            self.state.update(loaded_state)
            if 'no_improvement_count' not in self.state:
                self.state['no_improvement_count'] = 0
            print(f"[RESUME] Previous state loaded: {self.state['completed_epochs']} epochs completed")

    def _save_state(self):
        with open(self.training_state_file, 'w') as f:
            json.dump(self.state, f)

    def _build_model(self, num_classes):
        model = keras.Sequential([
            keras.layers.Input(shape=(45, 45, 3)),

            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),

            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),

            keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Dropout(0.25),

            keras.layers.Flatten(),
            keras.layers.Dense(256, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0005),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def _write_mapping(self, class_names):
        with open(self.mapping_path, 'w') as f:
            for idx, name in enumerate(class_names):
                f.write(f"{idx}:{name}\n")

    def _load_datasets(self):
        train_ds = keras.preprocessing.image_dataset_from_directory(
            os.path.join(self.data_dir, 'train'),
            seed=42,
            image_size=(45, 45),
            batch_size=64,
            label_mode='categorical',
            class_names=CALCULUS_CLASSES
        )

        val_ds = keras.preprocessing.image_dataset_from_directory(
            os.path.join(self.data_dir, 'val'),
            seed=42,
            image_size=(45, 45),
            batch_size=64,
            label_mode='categorical',
            class_names=CALCULUS_CLASSES
        )

        def normalize(image, label):
            return image / 255.0, label

        train_ds = train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)

        return train_ds, val_ds

    def train(self, epochs=30):
        num_classes = len(CALCULUS_CLASSES)
        self.model = self._build_model(num_classes)

        train_ds, val_ds = self._load_datasets()
        self._write_mapping(CALCULUS_CLASSES)

        class EpochCallback(Callback):
            def __init__(self, trainer):
                self.trainer = trainer

            def on_epoch_end(self, epoch, logs=None):
                epoch_num = epoch + 1
                val_acc = logs.get('val_accuracy', 0)

                epoch_path = os.path.join(self.trainer.model_save_dir, f"epoch_{epoch_num:02d}.h5")
                self.model.save(epoch_path)

                if val_acc > self.trainer.state['best_val_accuracy']:
                    self.trainer.state['best_val_accuracy'] = val_acc
                    self.trainer.state['best_epoch'] = epoch_num
                    self.trainer.state['no_improvement_count'] = 0
                    best_path = os.path.join(self.trainer.model_save_dir, 'best_model.h5')
                    self.model.save(best_path)
                    print(f"[BEST] Epoch {epoch_num}: New best accuracy {val_acc:.4f}")
                else:
                    self.trainer.state['no_improvement_count'] += 1
                    print(f"[NO_IMPROVE] Epoch {epoch_num}: {self.trainer.state['no_improvement_count']}/5 epochs without improvement")
                    if self.trainer.state['no_improvement_count'] >= 5:
                        print("[EARLY_STOP] No improvement for 5 epochs - stopping training")
                        self.model.stop_training = True

                self.trainer.state['completed_epochs'] = epoch_num
                self.trainer._save_state()

        callbacks = [
            EpochCallback(self),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7, verbose=1)
        ]

        try:
            self.model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                initial_epoch=self.state['completed_epochs'],
                callbacks=callbacks,
                verbose=1
            )
            print(f"[SUCCESS] Training completed")
            print(f"[BEST] Best model accuracy: {self.state['best_val_accuracy']:.4f} (epoch {self.state['best_epoch']})")
        except KeyboardInterrupt:
            print(f"[INTERRUPTED] Saving checkpoint at epoch {self.state['completed_epochs']}...")
            self.model.save(os.path.join(self.model_save_dir, 'interrupted_model.h5'))
            self._save_state()
            print(f"[SAVED] Run again to resume from epoch {self.state['completed_epochs'] + 1}")


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_dir = os.path.join(project_root, 'data', 'splits_calculus')
    model_save_dir = os.path.join(project_root, 'ml', 'calculus_models')
    mapping_path = os.path.join(project_root, 'data', 'class_mapping_calculus.txt')

    if not os.path.exists(data_dir):
        print(f"[ERROR] Data directory not found: {data_dir}")
        return

    trainer = CalculusTrainer(data_dir, model_save_dir, mapping_path)
    trainer.train(epochs=30)


if __name__ == '__main__':
    main()
