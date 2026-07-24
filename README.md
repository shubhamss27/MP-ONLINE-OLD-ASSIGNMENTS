# AI & Machine Learning Assignments Portfolio

## Student Details
* **Name:** Shubham Kadwe
* **Registration Number:** 23MIP10137
* **Application Number:** IN26012321

---

## Overview
This repository contains a comprehensive collection of Artificial Intelligence and Machine Learning assignment projects. The topics span supervised machine learning classification, deep learning computer vision architectures (CNNs), and deep reinforcement learning (DQN).

---

## Projects Summary

| Assignment | Topic | Model / Algorithm | Primary Libraries |
| :--- | :--- | :--- | :--- |
| **Assignment 1** | Adult Census Income Classification | Decision Tree Classifier | `pandas`, `scikit-learn` |
| **Assignment 2** | CIFAR-10 Image Classification | Convolutional Neural Network (CNN) | `tensorflow`, `keras` |
| **Assignment 3** | Face Recognition (LFW Dataset) | CNN + Batch Normalization | `scikit-learn`, `tensorflow` |
| **Assignment 4** | Brain Tumor / Cancer MRI Detection | Binary CNN Classifier | `tensorflow`, `scikit-learn` |
| **Assignment 5** | Cart-Pole Control Agent | Deep Q-Network (DQN) | `gymnasium`, `tensorflow` |

---

## Detailed Project Breakdown

### 1. Adult Census Income Classification
* **Objective:** Classify whether an individual's annual income exceeds $50K using demographic census diagnostic features.
* **Methodology:** Preprocessed missing indicators (`?`), applied `LabelEncoder` to categorical features, standardized inputs via `StandardScaler`, and evaluated performance using Precision, Recall, F1-Score, and a Confusion Matrix.

### 2. CIFAR-10 Image Classification using CNN
* **Objective:** Perform 10-class image classification on $32 \times 32$ RGB images from the CIFAR-10 dataset.
* **Methodology:** Scaled pixel intensities to $[0.0, 1.0]$, built a multi-block 2D CNN architecture using `Conv2D`, `MaxPooling2D`, `BatchNormalization`, and `Dropout`, and saved validation performance curves.

### 3. Face Recognition using CNN (LFW Dataset)
* **Objective:** Train a CNN to identify human faces under unconstrained real-world environments ("in the wild").
* **Methodology:** Fetched the Labeled Faces in the Wild (LFW) dataset, extracted single-channel grayscale face tensors, applied stratified split sampling, and evaluated class-wise precision and recall metrics.

### 4. Cancer & Brain Tumor Detection using MRI Scans
* **Objective:** Develop an automated deep learning diagnostic binary classifier to detect malignant tumor tissue in brain MRI scans.
* **Methodology:** Rescaled grayscale MRI image arrays, built a binary CNN architecture using `sigmoid` output activations, and exported confusion matrix plots for diagnostic evaluation.

### 5. Cart-Pole Reinforcement Learning Agent (DQN)
* **Objective:** Train an autonomous RL agent to balance an inverted pendulum on a moving cart in the Gymnasium `CartPole-v1` environment.
* **Methodology:** Implemented Deep Q-Learning (DQN) featuring an Experience Replay Buffer (`deque`), an $\epsilon$-greedy exploration strategy, and a Q-network function approximator.

---

