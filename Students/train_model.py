"""
Student Training Script: Object Detection Model
===============================================

This is a student-friendly baseline training script. 
It provides a simple, clear training pipeline for object detection.

Structure:
  Step 1: Load Student_Data with annotations
  Step 2: Split data into train/val/test
  Step 3: Create a simple transfer learning model
  Step 4: Compile with Adam optimizer
  Step 5: Train with early stopping
  Step 6: Evaluate performance
  Step 7: Save model in benchmark-compatible format

You can modify:
  - BATCH_SIZE, EPOCHS, LEARNING_RATE (hyperparameters)
  - Model architecture (add/remove layers, change layer sizes)
  - Loss function or metrics

The model MUST output (N, 4) normalized bounding boxes [x, y, w, h] to work with the benchmark.

Output: Trained model saved in Students/Models/
"""

import os
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import cv2

print("Libraries imported successfully")
print(f"  TensorFlow: {tf.__version__}")

# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_SEED = 42
BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 0.001

# Paths are resolved relative to this file, so the script runs from any directory.
# Override the data location with the PEDDET_DATA_DIR environment variable if needed.
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PEDDET_DATA_DIR", SCRIPT_DIR / "Student_Data"))
OUTPUT_MODEL_PATH = SCRIPT_DIR / "Models"

# Image specifications
IMAGE_SIZE = (416, 416)
OUTPUT_DIM = 4  # [x, y, w, h] bounding box

# Data split ratios
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

print(f"""
{'='*70}
OBJECT DETECTION MODEL TRAINING
{'='*70}
Configuration:
  Batch size: {BATCH_SIZE}
  Max epochs: {EPOCHS}
  Learning rate: {LEARNING_RATE}
  Image size: {IMAGE_SIZE}
""")

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

def load_student_data():
    """Load images and annotations from Student_Data."""
    
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Student_Data not found at {DATA_DIR}")
    
    annotations_path = os.path.join(DATA_DIR, 'annotations.json')
    images_dir = os.path.join(DATA_DIR, 'images')
    
    if not os.path.exists(annotations_path):
        raise FileNotFoundError(f"annotations.json not found at {annotations_path}")
    
    print(f"Loading from {DATA_DIR}...")
    
    # Load annotations
    with open(annotations_path, 'r') as f:
        data = json.load(f)
    
    images_list = data.get('images', [])
    
    images = []
    bboxes = []
    
    for idx, img_info in enumerate(images_list):
        # Show progress
        if idx % max(1, len(images_list) // 5) == 0:
            print(f"  Processing {idx}/{len(images_list)}...")
        
        try:
            # Load image
            img_path = os.path.join(images_dir, img_info['filename'])
            
            if not os.path.exists(img_path):
                continue
            
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            # Prepare image
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE)
            img = img / 255.0  # Normalize to [0, 1]
            
            # Extract bounding box
            objects = img_info.get('objects', [])
            
            if objects:
                # Use the largest object
                obj = max(objects, 
                         key=lambda o: (o['box2d']['x2'] - o['box2d']['x1']) * 
                                      (o['box2d']['y2'] - o['box2d']['y1']))
                
                bbox = obj['box2d']
                x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
                
                # Normalize coordinates to [0, 1] (BDD100K is 1280x720)
                x = (x1 + x2) / 2 / 1280
                y = (y1 + y2) / 2 / 720
                w = (x2 - x1) / 1280
                h = (y2 - y1) / 720
                
                bbox_norm = np.array([x, y, w, h], dtype=np.float32)
            else:
                # No objects - use empty bbox
                bbox_norm = np.array([0, 0, 0, 0], dtype=np.float32)
            
            images.append(img.astype(np.float32))
            bboxes.append(bbox_norm)
        
        except Exception as e:
            continue
    
    print(f"[OK] Loaded {len(images)} images")
    return np.array(images), np.array(bboxes)

try:
    X, y = load_student_data()
    print(f"  Images shape: {X.shape}")
    print(f"  Bboxes shape: {y.shape}")
except Exception as e:
    print(f"[FAIL] Error: {e}")
    sys.exit(1)


# ============================================================================
# STEP 2: SPLIT DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 2: SPLITTING DATA")
print("="*70)

# Split: train vs test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED
)

# Split: train vs validation
val_ratio = VALIDATION_SPLIT / (1 - TEST_SPLIT)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=val_ratio, random_state=RANDOM_SEED
)

print(f"  Train: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
print(f"  Val:   {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
print(f"  Test:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")


# ============================================================================
# STEP 3: CREATE MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 3: CREATING MODEL")
print("="*70)

def create_model():
    """
    Create a simple transfer learning model for object detection.
    
    Architecture:
    - Input: (416, 416, 3) normalized images
    - Backbone: MobileNetV2 (pre-trained on ImageNet)
    - Head: Dense layers for bounding box regression
    - Output: (4,) normalized bounding box [x, y, w, h]
    """
    
    # Input
    inputs = keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    
    # Load MobileNetV2 (pre-trained backbone)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze backbone (don't train pre-trained weights)
    base_model.trainable = False
    
    # Forward pass
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    
    # Global average pooling
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense layers for regression
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dense(128, activation='relu')(x)
    
    # Output layer - bounding box coordinates [x, y, w, h]
    outputs = layers.Dense(OUTPUT_DIM, activation='sigmoid')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

print("Creating model using MobileNetV2 transfer learning...")
model = create_model()


# ============================================================================
# STEP 4: COMPILE MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 4: COMPILING MODEL")
print("="*70)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='mse',
    metrics=['mae']
)

print(model.summary())


# ============================================================================
# STEP 5: TRAIN MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 5: TRAINING MODEL")
print("="*70)

callbacks = [
    # Stop training if validation loss stops improving
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
]

print(f"Training for up to {EPOCHS} epochs with early stopping...\n")

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)


# ============================================================================
# STEP 6: EVALUATE MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 6: EVALUATING MODEL")
print("="*70)

val_loss, val_mae = model.evaluate(X_val, y_val, verbose=0)
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

print(f"Validation Loss: {val_loss:.6f} | MAE: {val_mae:.6f}")
print(f"Test Loss:       {test_loss:.6f} | MAE: {test_mae:.6f}")


# ============================================================================
# STEP 7: SAVE MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 7: SAVING MODEL")
print("="*70)

os.makedirs(OUTPUT_MODEL_PATH, exist_ok=True)
print(f"Output directory: {OUTPUT_MODEL_PATH}")

# Primary: single-file .keras format (recommended, loads cleanly with Keras 3).
# Fallback: config + weights, in case .keras saving is unavailable.
save_success = False

try:
    model.save(OUTPUT_MODEL_PATH / "model.keras")
    print("Model saved as model.keras")
    save_success = True
except Exception as e:
    print(f"Could not save .keras ({str(e)[:100]}); trying config + weights...")

if not save_success:
    try:
        with open(OUTPUT_MODEL_PATH / "model_config.json", "w") as f:
            json.dump(model.get_config(), f)
        model.save_weights(OUTPUT_MODEL_PATH / "model.weights.h5")
        print("Model saved as config + weights")
        save_success = True
    except Exception as e:
        print(f"All save strategies failed: {e}")
        sys.exit(1)

# Show saved files
print("\nSaved files:")
for root, dirs, files in os.walk(OUTPUT_MODEL_PATH):
    for file in files:
        size_kb = os.path.getsize(os.path.join(root, file)) / 1024
        print(f"  {file} ({size_kb:.1f} KB)")


# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("TRAINING COMPLETE")
print("="*70)

print(f"""
Results:
  Train samples: {len(X_train)}
  Val loss: {val_loss:.6f} | Val MAE: {val_mae:.6f}
  Test loss: {test_loss:.6f} | Test MAE: {test_mae:.6f}

Model saved to: {OUTPUT_MODEL_PATH}

Next step - check your model with the self-check benchmark:
     streamlit run Students/testbenchmark/benchmark_app.py

Tips for improvement:
  - Add data augmentation in the model
  - Train longer (increase EPOCHS)
  - Try different learning rates
  - Experiment with model architecture
  - Use different base models (ResNet50, EfficientNet, etc.)
""")

print("="*70)
