# Task 1: Face Recognition with LFW Dataset

**Course:** LAS — Machine Learning  
**Supervisor:** Joseph Azar

## Overview

This project implements a **face recognition pipeline** using the **Labeled Faces in the Wild (LFW)** dataset. It compares multiple classifiers — Logistic Regression, KNN, SVM, Random Forest, and Gaussian Naive Bayes — after applying PCA dimensionality reduction.

## Objectives

- Load and preprocess the LFW face image dataset
- Perform **Exploratory Data Analysis** (class distribution, sample visualization)
- Reduce dimensionality with **PCA** (retaining 99% variance)
- Visualize high-dimensional data in 2D using **t-SNE**
- Train and compare **5 classifiers** on PCA-reduced features
- Evaluate using accuracy, precision, recall, F1-score, and confusion matrix
- Perform **cross-validation** on the best model
- Analyze the effect of PCA component count on accuracy

## Dataset

- **Source:** LFW (Labeled Faces in the Wild) via `sklearn.datasets.fetch_lfw_people`
- **Filter:** Individuals with ≥50 images
- **Resolution:** Resized to 50% (images ~ 62×47 = 2,914 features)
- **Classes:** ~10–15 subjects depending on filter

## Key Steps

1. **Imports & Setup** — Load libraries; set matplotlib DPI
2. **Data Loading** — `fetch_lfw_people(min_faces_per_person=50, resize=0.5)`
3. **EDA** — Class distribution bar plot; random sample grid
4. **Train/Test Split** — 80/20 stratified split
5. **PCA** — StandardScaler → PCA (99% variance); plot cumulative explained variance
6. **t-SNE** — 2D projection of first 50 PCA components
7. **Classifier Comparison** — Train LR, KNN(k=5), SVM(RBF), RF, GNB; collect accuracy & F1
8. **Best Model Evaluation** — Classification report, confusion matrix heatmap
9. **Cross-Validation** — 5-fold CV on the best model
10. **PCA Component Analysis** — Accuracy vs. number of components

## Requirements

- Python 3.x
- numpy, pandas, matplotlib, seaborn
- scikit-learn

## Usage

Run the notebook cells sequentially in Google Colab or Jupyter. You may need to set a custom `data_home` path for the LFW dataset download.
