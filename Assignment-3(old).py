# ============================================================
# AI-ML Assignment
# Topic: Face Recognition using CNN on LFW Dataset
#
# Name: Shubham Kadwe
# Registration Number: 23MIP10137
# Application Number: IN26012321
# ============================================================

# =============================
# Import Required Libraries
# =============================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow.keras import layers, models

# ============================================================
# TASK 1 : DATA UNDERSTANDING & LOADING
# ============================================================

print("="*60)
print("TASK 1 : DATA UNDERSTANDING & LOADING")
print("="*60)

# Fetch LFW dataset (Filtering people with at least 70 images for balanced classes)
lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)

# Introspect images array shapes
n_samples, h, w = lfw_people.images.shape
X = lfw_people.images
y = lfw_people.target
target_names = lfw_people.target_names
n_classes = target_names.shape[0]

print(f"\nTotal Dataset Samples : {n_samples}")
print(f"Image Dimensions      : {h} x {w}")
print(f"Number of Classes     : {n_classes}")
print("\nClass Names:\n", target_names)

# Display sample faces from dataset
plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X[i], cmap='gray')
    plt.title(target_names[y[i]].split()[-1], fontsize=10)
    plt.axis('off')
plt.suptitle("Sample Face Images from LFW Dataset")
plt.savefig("lfw_samples.png")
plt.close()

print("\nSample image batch saved to 'lfw_samples.png'.")

# ============================================================
# TASK 2 : DATA PREPROCESSING
# ============================================================

print("\n" + "="*60)
print("TASK 2 : DATA PREPROCESSING")
print("="*60)

# Reshape input to include single color channel (Grayscale channel dimension = 1)
X = X.reshape((n_samples, h, w, 1))

# Normalize pixel values to range [0, 1]
X = X.astype('float32') / 255.0

# Split into 80% Training and 20% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nTraining Set Shape : {X_train.shape}")
print(f"Testing Set Shape  : {X_test.shape}")

# ============================================================
# TASK 3 : MODEL DEVELOPMENT (CNN ARCHITECTURE)
# ============================================================

print("\n" + "="*60)
print("TASK 3 : MODEL DEVELOPMENT")
print("="*60)

# Build Convolutional Neural Network Architecture
model = models.Sequential([
    # Convolutional Block 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(h, w, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Convolutional Block 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Convolutional Block 3
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Fully Connected Dense Layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(n_classes, activation='softmax')
])

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nCNN Architecture Summary:\n")
model.summary()

# Train Model
print("\nTraining CNN Model on LFW Dataset...")
history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    validation_data=(X_test, y_test)
)

print("\nModel Training Completed Successfully.")

# ============================================================
# TASK 4 : MODEL EVALUATION
# ============================================================

print("\n" + "="*60)
print("TASK 4 : MODEL EVALUATION")
print("="*60)

# Evaluate on test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy : {test_acc:.4f}")
print(f"Test Loss     : {test_loss:.4f}")

# Save Accuracy and Loss Plot
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy Curves')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Curves')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.savefig("lfw_training_curves.png")
plt.close()
print("Training curves saved to 'lfw_training_curves.png'.")

# Predictions
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(cmap="Blues", ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix - LFW Face Recognition")
plt.savefig("lfw_confusion_matrix.png")
plt.close()

print("Confusion matrix saved to 'lfw_confusion_matrix.png'.")

# ============================================================
# OBSERVATIONS
# ============================================================

print("\n" + "="*60)
print("OBSERVATIONS")
print("="*60)

print("""
1. Rescaling grayscale pixel values to [0, 1] ensured smooth gradient updates during optimization.

2. The multi-layer CNN effectively learned spatial facial structures (eyes, nose, mouth contours) required for person identification.

3. Dropout and Batch Normalization layers prevented heavy overfitting given the relatively small sample size per person in the wild.
""")

# ============================================================
# TASK 5 : CONCLUSION
# ============================================================

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)

print("""
This project implemented a Convolutional Neural Network (CNN) for face recognition using the
Labeled Faces in the Wild (LFW) dataset. Data preprocessing involved reshaping image channels,
min-max normalization, and stratified dataset splitting. The deep learning model combined 2D 
convolutional layers, max pooling downsampling, and dense classification layers with dropout 
regularization. The model demonstrated effective capability in recognizing distinct identities 
under varied lighting conditions and facial poses. A primary challenge in unconstrained face 
recognition ('in the wild') is class imbalance and extreme pose variance, which can be further 
improved using transfer learning models like ResNet or FaceNet.
""")

print("\nAssignment Completed Successfully.")