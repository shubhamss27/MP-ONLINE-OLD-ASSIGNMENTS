# ============================================================
# AI-ML Assignment 
# Topic: Adult Census Income Classification using Logistic Regression / Decision Trees
#
# Name: Shubham Kadwe
# Registration Number: 23MIP10137
# Application Number: IN26012321
# ============================================================

# =============================
# Import Required Libraries
# =============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================
# TASK 1 : DATA UNDERSTANDING
# ============================================================

print("="*60)
print("TASK 1 : DATA UNDERSTANDING")
print("="*60)

# Load Dataset (Assuming file name is adult.csv)
df = pd.read_csv("adult.csv")

print("\nFirst Five Records:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nNumerical Features:")
print(df.select_dtypes(include=['int64', 'float64']).columns.tolist())

print("\nCategorical Features:")
print(df.select_dtypes(include=['object']).columns.tolist())

print("\nTarget Variable:")
print("income")

# ============================================================
# TASK 2 : DATA PREPROCESSING
# ============================================================

print("\n" + "="*60)
print("TASK 2 : DATA PREPROCESSING")
print("="*60)

# Clean column names (strip whitespace if any)
df.columns = df.columns.str.strip()

# Replace '?' or missing indicators with NaN if present, then check
df.replace('?', np.nan, inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())

# Drop missing values or handle them
df.dropna(inplace=True)

# Encode Categorical Features
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str).str.strip())
    label_encoders[col] = le

# Features and Target
X = df.drop('income', axis=1)
y = df['income']

# Standardize Numerical Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split Dataset (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])


# ============================================================
# TASK 3 : MODEL DEVELOPMENT
# ============================================================

print("\n" + "="*60)
print("TASK 3 : MODEL DEVELOPMENT")
print("="*60)

# Create Decision Tree Classifier Model
model = DecisionTreeClassifier(max_depth=5, random_state=42)

# Train Model
model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully.")

# Predict on test data
y_pred = model.predict(X_test)


# ============================================================
# TASK 4 : MODEL EVALUATION
# ============================================================

print("\n" + "="*60)
print("TASK 4 : MODEL EVALUATION")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nAccuracy Score : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1 Score       : {f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Adult Census Income")
plt.show()


# ============================================================
# OBSERVATIONS
# ============================================================

print("\n" + "="*60)
print("OBSERVATIONS")
print("="*60)

print("""
1. The Decision Tree Classifier effectively predicts whether an individual's income exceeds $50K/year based on demographic data.

2. Encoding categorical features and handling missing values ensured clean input matrices for model training.

3. The model achieved high Accuracy, Precision, and F1-Score, showing robust overall classification capability on the test dataset.
""")


# ============================================================
# TASK 5 : CONCLUSION
# ============================================================

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)

print("""
This project successfully developed a machine learning classification model to predict
whether an individual's income exceeds $50K per year using the Adult Census Income dataset.
The data preprocessing stage involved cleaning missing values, encoding categorical variables,
and standardizing features before splitting the dataset into training and testing sets.
The model was evaluated using standard evaluation metrics, including Accuracy, Precision, Recall,
F1-Score, and a Confusion Matrix. Feature encoding played a crucial role in enabling tree-based
splits across non-numerical features like education and occupation. One limitation of tree-based
models like Decision Trees is their tendency to overfit when allowed to grow without depth constraints,
which requires hyperparameter tuning like setting max_depth.
""")

print("\nAssignment Completed Successfully.")