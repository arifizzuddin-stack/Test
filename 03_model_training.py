"""
03_model_training.py - CNN Model Training
Role: Data Scientist
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import ResNet50, DenseNet121, MobileNetV3Large
import warnings
warnings.filterwarnings('ignore')

TRAIN_DIR = 'data/processed/train'
VAL_DIR = 'data/processed/val'
TEST_DIR = 'data/processed/test'
MODELS_DIR = 'models'
RESULTS_DIR = 'results'
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
FRUIT_CLASSES = ['apple', 'banana', 'mango', 'orange', 'strawberry']
NUM_CLASSES = len(FRUIT_CLASSES)
RANDOM_SEED = 42


def setup_gpu():
    print("\n" + "="*60)
    print("GPU CONFIGURATION")
    print("="*60)
    
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"  ✓ Found {len(gpus)} GPU(s):")
            for gpu in gpus:
                print(f"    - {gpu}")
        except RuntimeError as e:
            print(f"  ⚠ GPU setup error: {e}")
    else:
        print("  ⚠ No GPU found. Training will use CPU (slower).")
    
    return len(gpus) > 0


def create_data_generators():
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    print(f"\n  Loading training data from: {TRAIN_DIR}")
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=FRUIT_CLASSES,
        shuffle=True,
        seed=RANDOM_SEED
    )
    
    print(f"  Loading validation data from: {VAL_DIR}")
    val_generator = val_test_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=FRUIT_CLASSES,
        shuffle=False
    )
    
    print(f"  Loading test data from: {TEST_DIR}")
    test_generator = val_test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=FRUIT_CLASSES,
        shuffle=False
    )
    
    print(f"\n  ✓ Training samples:   {train_generator.samples}")
    print(f"  ✓ Validation samples: {val_generator.samples}")
    print(f"  ✓ Test samples:       {test_generator.samples}")
    print(f"  ✓ Classes: {FRUIT_CLASSES}")
    
    return train_generator, val_generator, test_generator


def create_resnet50_model():
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def create_densenet121_model():
    base_model = DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def create_mobilenetv3_model():
    base_model = MobileNetV3Large(
        weights='imagenet',
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def train_model(model, model_name, train_gen, val_gen):
    print(f"\n{'─'*60}")
    print(f"TRAINING: {model_name.upper()}")
    print(f"{'─'*60}")
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    total_params = model.count_params()
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print(f"\n  Total parameters:       {total_params:,}")
    print(f"  Trainable parameters:   {trainable_params:,}")
    print(f"  Non-trainable:          {non_trainable_params:,}")
    
    model_path = os.path.join(MODELS_DIR, f'{model_name}_fruits.keras')
    
    callbacks = [
        ModelCheckpoint(model_path, monitor='val_accuracy', mode='max', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
    ]
    
    print(f"\n  Starting training for {EPOCHS} epochs...")
    start_time = time.time()
    
    history = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen),
        epochs=EPOCHS,
        validation_data=val_gen,
        validation_steps=len(val_gen),
        callbacks=callbacks,
        verbose=1
    )
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print(f"\n  ✓ Training completed in {training_time/60:.2f} minutes")
    print(f"  ✓ Model saved to: {model_path}")
    
    return history, training_time, total_params


def evaluate_model(model, model_name, test_gen):
    print(f"\n  Evaluating {model_name} on test data...")
    
    test_gen.reset()
    predictions = model.predict(test_gen, steps=len(test_gen), verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes
    
    test_loss, test_accuracy = model.evaluate(test_gen, steps=len(test_gen), verbose=0)
    
    from sklearn.metrics import precision_score, confusion_matrix
    
    precision_per_class = precision_score(true_classes, predicted_classes, average=None, zero_division=0)
    mAP = np.mean(precision_per_class)
    cm = confusion_matrix(true_classes, predicted_classes)
    
    print(f"  ✓ Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"  ✓ Test Loss:     {test_loss:.4f}")
    print(f"  ✓ mAP:           {mAP*100:.2f}%")
    
    return {
        'test_accuracy': test_accuracy,
        'test_loss': test_loss,
        'mAP': mAP,
        'confusion_matrix': cm.tolist(),
        'predictions': predictions,
        'true_classes': true_classes,
        'predicted_classes': predicted_classes
    }


def main():
    print("\n" + "="*60)
    print("FRUIT CLASSIFICATION - MODEL TRAINING")
    print("Data Scientist Script")
    print("="*60)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    has_gpu = setup_gpu()
    train_gen, val_gen, test_gen = create_data_generators()
    
    all_results = {}
    
    models_to_train = [
        ('resnet50', create_resnet50_model),
        ('densenet121', create_densenet121_model),
        ('mobilenetv3', create_mobilenetv3_model)
    ]
    
    for model_name, create_fn in models_to_train:
        model, base_model = create_fn()
        history, training_time, total_params = train_model(model, model_name, train_gen, val_gen)
        eval_results = evaluate_model(model, model_name, test_gen)
        
        all_results[model_name] = {
            'training_history': {
                'accuracy': history.history['accuracy'],
                'val_accuracy': history.history['val_accuracy'],
                'loss': history.history['loss'],
                'val_loss': history.history['val_loss']
            },
            'training_time_seconds': training_time,
            'total_params': total_params,
            'test_accuracy': eval_results['test_accuracy'],
            'test_loss': eval_results['test_loss'],
            'mAP': eval_results['mAP'],
            'confusion_matrix': eval_results['confusion_matrix']
        }
        
        history_path = os.path.join(RESULTS_DIR, f'{model_name}_history.json')
        with open(history_path, 'w') as f:
            json.dump(all_results[model_name], f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
        print(f"  ✓ History saved to: {history_path}")
        
        del model
        del base_model
        tf.keras.backend.clear_session()
    
    results_path = os.path.join(RESULTS_DIR, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"\n  {'Model':<15} {'Accuracy':>10} {'mAP':>10} {'Time (min)':>12} {'Params':>15}")
    print(f"  {'-'*62}")
    
    for model_name in ['resnet50', 'densenet121', 'mobilenetv3']:
        r = all_results[model_name]
        print(f"  {model_name:<15} {r['test_accuracy']*100:>9.2f}% {r['mAP']*100:>9.2f}% {r['training_time_seconds']/60:>11.1f} {r['total_params']:>15,}")
    
    print(f"\n  ✓ All results saved to: {results_path}")
    print("\n  Next step: Run 04_visualization.py to generate graphs and analysis.")
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
