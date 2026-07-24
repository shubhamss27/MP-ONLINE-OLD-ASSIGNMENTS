# AI & Machine Learning Assignments Portfolio

## Student Details
* **Name:** Shubham Kadwe
* **Registration Number:** 23MIP10137
* **Application Number:** IN26012321

---

## Overview
This repository contains a comprehensive collection of Artificial Intelligence and Machine Learning assignment projects. The topics span supervised machine learning classification, deep learning computer vision architectures (CNNs), and deep reinforcement learning (DQN).

# 🚀 AI / Machine Learning & Deep Learning Portfolio

A comprehensive collection of machine learning, deep learning, computer vision, reinforcement learning, and generative AI project implementations submitted for academic and practical evaluation.

---

## 📌 Repository Index & Overview

| # | Project Title | Domain / Tech Stack | Brief Summary |
|---|---------------|----------------------|---------------|
| 1 | **Adult Census Income Classification** | Tabular ML (Scikit-Learn, Pandas) | Binary classification model predicting whether annual income exceeds $50K based on census data. |
| 2 | **CIFAR-10 Image Classification using CNN** | Computer Vision (PyTorch/TensorFlow, CNN) | Convolutional Neural Network trained to classify images into 10 distinct object classes. |
| 3 | **Face Recognition using CNN in Wild Life (LFW Dataset)** | Face Recognition (CNN, LFW Dataset) | Deep learning model for facial recognition under unconstrained conditions using the LFW dataset. |
| 4 | **Cancer Detection using MRI Images** | Medical AI (CNN, Transfer Learning) | Medical image classification system designed to detect cancerous tissue from MRI scan datasets. |
| 5 | **Cart-Pole RL Agent Training** | Reinforcement Learning (Gymnasium, Q-Learning/DQN) | Reinforcement Learning agent trained to balance a pole on a cart using control policy optimization. |
| 6 | **Lunar Lander RL Agent Training** | Reinforcement Learning (DQN / PPO) | RL agent trained to safely control a lunar lander spacecraft to land on a designated landing pad. |
| 7 | **Movie Recommendation System** | Collaborative Filtering (Cosine Similarity / SVD) | Recommendation engine using user preferences and content metadata to suggest movies. |
| 8 | **End-to-End Render Deployment Project** | MLOps & Web Deployment (Flask/Streamlit, Render) | Web API & UI service deployed live on Render platform for real-time model inference. |
| 9 | **RAG Chatbot (Capstone Project)** | Generative AI (LangChain, FAISS, Gemini API) | Context-grounded RAG chatbot for document QA built with FAISS vector index & Google Gemini. |

---

## 📖 Detailed Project Explanations

### 1. Adult Census Income Classification
* **Domain:** Tabular Machine Learning & Predictive Modeling
* **Objective:** Build a binary classification model to predict whether an individual's annual income exceeds $50,000 based on demographic and census attributes (such as age, education, occupation, and capital gains).
* **Key Techniques:** Data preprocessing, handling missing values, feature scaling, and training supervised learning algorithms like Logistic Regression, Random Forests, or Gradient Boosting using Scikit-Learn.

---

### 2. CIFAR-10 Image Classification using CNN
* **Domain:** Computer Vision & Deep Learning
* **Objective:** Train a Convolutional Neural Network (CNN) to categorize color images into 10 distinct object classes (such as airplanes, automobiles, birds, cats, and dogs).
* **Key Techniques:** Convolutional layers, max pooling, dropout regularisation, categorical cross-entropy loss, and optimizing performance via PyTorch or TensorFlow.

---

### 3. Face Recognition using CNN in Wild Life (LFW Dataset)
* **Domain:** Facial Recognition & Deep Learning
* **Objective:** Implement facial recognition models using the Labelled Faces in the Wild (LFW) dataset to identify and verify human faces captured under unconstrained, real-world conditions.
* **Key Techniques:** Face alignment, feature extraction, embedding generation, and metric learning using deep CNN architectures.

---

### 4. Cancer Detection using MRI Images
* **Domain:** Medical AI & Transfer Learning
* **Objective:** Design an automated medical image classification system to analyze MRI scans and accurately detect the presence of cancerous tissue.
* **Key Techniques:** Image data augmentation, pre-trained backbone networks (Transfer Learning with VGG, ResNet, or EfficientNet), and evaluation metrics optimized for medical imaging accuracy.

---

### 5. Cart-Pole RL Agent Training
* **Domain:** Reinforcement Learning
* **Objective:** Train an autonomous agent to balance a pole attached to an unpowered cart by moving the cart left or right within the Gymnasium environment.
* **Key Techniques:** State-action space formulation, policy optimization, Q-learning, or Deep Q-Networks (DQN) to maximize cumulative rewards over continuous time steps.

---

### 6. Lunar Lander RL Agent Training
* **Domain:** Reinforcement Learning & Control Systems
* **Objective:** Train a reinforcement learning agent to safely navigate and land a spacecraft module onto a designated landing pad between two legs.
* **Key Techniques:** Deep Q-Networks (DQN) or Proximal Policy Optimization (PPO) algorithms handling continuous action spaces and reward shaping.

---

### 7. Movie Recommendation System
* **Domain:** Recommendation Systems & Collaborative Filtering
* **Objective:** Build an intelligent recommendation engine that suggests relevant movies based on user viewing history, ratings, and genre metadata.
* **Key Techniques:** Collaborative filtering, cosine similarity, matrix factorization (SVD), and content-based filtering.

---

### 8. End-to-End Render Deployment Project
* **Domain:** MLOps & Full-Stack Deployment
* **Objective:** Package a trained machine learning model or application into a web service and deploy it live on the Render cloud platform for public access and real-time inference.
* **Key Techniques:** Web frameworks (Flask or Streamlit), dependency management, WSGI servers (Gunicorn), and cloud hosting deployment pipelines.

---

### 9. RAG Chatbot (Capstone Project)
* **Domain:** Generative AI & Retrieval-Augmented Generation (RAG)
* **Objective:** Construct an interactive, domain-specific AI chatbot that retrieves factual knowledge from custom documents to answer user queries accurately without hallucination.
* **Key Techniques:** Text chunking, HuggingFace sentence embeddings, FAISS vector indexing, LangChain orchestration, and integration with the Google Gemini API.

---

## 🛠️ Global Tech Stack

* **Languages:** Python 3.9+
* **Machine Learning & Analysis:** Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn
* **Deep Learning & Computer Vision:** PyTorch, TensorFlow, OpenCV, Torchvision
* **Reinforcement Learning:** Gymnasium (OpenAI Gym), Box2D
* **NLP & Generative AI:** LangChain, FAISS Vector Database, HuggingFace Transformers, Google Gemini API
* **Deployment & Web Frameworks:** Streamlit, Flask, Render, Gunicorn

---

## 📁 Repository Structure

```text
.
├── 01_Adult_Census_Income/          # Income classification scripts & notebooks
├── 02_CIFAR10_CNN/                  # CNN model for CIFAR-10 classification
├── 03_LFW_Face_Recognition/         # Face recognition models using LFW dataset
├── 04_MRI_Cancer_Detection/         # MRI image pre-processing & CNN models
├── 05_CartPole_RL/                  # RL training scripts for Cart-Pole
├── 06_Lunar_Lander_RL/              # Deep Q-Network/PPO for Lunar Lander
├── 07_Movie_Recommendation/         # Recommendation algorithms & filtering scripts
├── 08_Render_Deployment/            # End-to-end web deployment files
├── 09_RAG_Capstone_Chatbot/         # Streamlit RAG Chatbot app (app.py)
├── requirements.txt                 # Global dependencies
└── README.md                        # Master repository documentation

