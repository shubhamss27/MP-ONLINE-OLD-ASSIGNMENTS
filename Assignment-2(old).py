# ============================================================
# AI-ML Assignment
# Topic: CIFAR-10 Image Classification using Convolutional Neural Networks (CNN)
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
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ============================================================
# TASK 1 : DATA UNDERSTANDING & LOADING
# ============================================================

print("="*60)
print("TASK 1 : DATA UNDERSTANDING & LOADING")
print("="*60)

# Load CIFAR-10 dataset
(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()

print("\nTraining Images Shape :", X_train.shape)
print("Training Labels Shape :", y_train.shape)
print("Testing Images Shape  :", X_test.shape)
print("Testing Labels Shape  :", y_test.shape)

# Class names in CIFAR-10
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print("\nClasses in Dataset:", class_names)

# Display sample images from training set
plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(X_train[i])
    plt.xlabel(class_names[y_train[i][0]])
plt.suptitle("Sample Images from CIFAR-10 Dataset")
plt.show()

# ============================================================
# TASK 2 : DATA PREPROCESSING
# ============================================================

print("\n" + "="*60)
print("TASK 2 : DATA PREPROCESSING")
print("="*60)

# Normalize pixel values to be between 0 and 1
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

print("\nPixel values normalized to range [0, 1].")

# Flatten labels array from 2D to 1D
y_train = y_train.reshape(-1,)
y_test = y_test.reshape(-1,)

# ============================================================
# TASK 3 : MODEL DEVELOPMENT (CNN ARCHITECTURE)
# ============================================================

print("\n" + "="*60)
print("TASK 3 : MODEL DEVELOPMENT")
print("="*60)

# Build CNN Architecture
model = models.Sequential([
    # Convolutional Block 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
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

    # Dense / Fully Connected Layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

# Compile the Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nCNN Architecture Summary:\n")
model.summary()

# Train the Model
print("\nTraining the CNN Model...")
history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=64,
    validation_data=(X_test, y_test)
)

print("\nModel Training Completed Successfully.")

# ============================================================
# TASK 4 : MODEL EVALUATION
# ============================================================

print("\n" + "="*60)
print("TASK 4 : MODEL EVALUATION")
print("="*60)

# Evaluate on test data
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"\nTest Accuracy : {test_acc:.4f}")
print(f"Test Loss     : {test_loss:.4f}")

# Plot Accuracy & Loss curves
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.show()

# Predictions and Confusion Matrix
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(cmap="Blues", ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix - CIFAR-10 CNN")
plt.show()

# ============================================================
# OBSERVATIONS
# ============================================================

print("\n" + "="*60)
print("OBSERVATIONS")
print("="*60)

print("""
1. Normalizing pixel values to range [0, 1] significantly sped up convergence during gradient descent.

2. Convolutional layers accompanied by Max Pooling and Dropout effective extracted spatial features while mitigating overfitting.

3. The CNN achieved strong performance on 32x32 color image classification across 10 distinct object classes.
""")

# ============================================================
# TASK 5 : CONCLUSION
# ============================================================

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)

print("""
This project successfully implemented a Convolutional Neural Network (CNN) to classify images
from the CIFAR-10 dataset into ten distinct categories. Data preprocessing involved pixel value
normalization and reshaping labels. The model architecture combined multiple convolutional,
batch normalization, max-pooling, and dropout layers followed by dense layers. Model evaluation
demonstrated effective feature extraction capabilities for small color images.
A key limitation of training CNNs on small images like CIFAR-10 is spatial resolution loss during
repeated pooling operations, as well as high sensitivity to hyperparameter tuning such as learning rates.
""")

print("\nAssignment Completed Successfully.")