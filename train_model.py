

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import classification_report

# Try different import methods for TensorFlow compatibility
try:
    # Try TensorFlow 2.15+ style
    import tensorflow as tf
    from tensorflow import keras
    print(f"[INFO] Using TensorFlow {tf.__version__}")
except ImportError:
    print("[ERROR] TensorFlow not installed!")
    print("Run: pip install tensorflow")
    exit()

# Configuration
IMG_SIZE = 128 
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 0.001

# Dataset paths
DATASET_PATH = "dataset"
CATEGORIES = ["with_mask", "without_mask"]

print("[INFO] Loading and preprocessing images...")

data = []
labels = []

# Load images
for category_idx, category in enumerate(CATEGORIES):
    path = os.path.join(DATASET_PATH, category)
    
    if not os.path.exists(path):
        print(f"[ERROR] Path {path} does not exist!")
        print(f"Please create the folder and add images.")
        exit()
    
    image_count = 0
    for img_name in os.listdir(path):
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
            
        img_path = os.path.join(path, img_name)
        
        try:
            # Load and resize image
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            
            data.append(image)
            labels.append(category_idx)
            image_count += 1
            
        except Exception as e:
            print(f"[WARNING] Could not load {img_path}: {e}")
            continue
    
    print(f"[INFO] Loaded {image_count} images from {category}")

if len(data) == 0:
    print("[ERROR] No images found! Please add images to the dataset folders.")
    exit()

print(f"[INFO] Total images loaded: {len(data)}")

# Convert to numpy arrays and normalize
data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)

# Split data
trainX, testX, trainY, testY = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"[INFO] Training samples: {len(trainX)}")
print(f"[INFO] Testing samples: {len(testX)}")

# Data augmentation
datagen = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.1,
    shear_range=0.1,
    fill_mode='nearest'
)

# Build CNN model
print("[INFO] Building model...")
model = keras.Sequential([
    # First convolutional block
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Dropout(0.25),
    
    # Second convolutional block
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Dropout(0.25),
    
    # Third convolutional block
    keras.layers.Conv2D(128, (3, 3), activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Dropout(0.25),
    
    # Flatten and dense layers
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("[INFO] Model architecture:")
model.summary()

# Train the model
print(f"[INFO] Training model for {EPOCHS} epochs...")
print("[INFO] This may take 10-20 minutes depending on your hardware...")

history = model.fit(
    datagen.flow(trainX, trainY, batch_size=BATCH_SIZE),
    validation_data=(testX, testY),
    epochs=EPOCHS,
    verbose=1
)

# Evaluate
print("\n[INFO] Evaluating model...")
loss, accuracy = model.evaluate(testX, testY, verbose=0)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# Make predictions
predictions = model.predict(testX, verbose=0)
predictions = (predictions > 0.5).astype(int).flatten()

# Classification report
print("\n[INFO] Classification Report:")
print(classification_report(testY, predictions, target_names=CATEGORIES))

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/face_mask_model.h5")
print("\n[SUCCESS] Model saved to: models/face_mask_model.h5")

# Plot training history
plt.style.use("ggplot")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("models/training_history.png", dpi=100, bbox_inches='tight')
print("[SUCCESS] Training plot saved to: models/training_history.png")
plt.show()

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Final Test Accuracy: {accuracy * 100:.2f}%")
print("\nNext steps:")
print("1. Run real-time detection: python detect_mask.py")
print("2. Test on image: python test_image.py path/to/image.jpg")
print("="*60)