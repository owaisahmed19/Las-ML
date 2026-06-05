# LAS Project — Machine Learning Portfolio

**Student:** Owais Ahmed Khan  
**Professor:** Michel Salomon  
**Course:** LAS — Machine Learning & Machine Learning for IoT

---

## Overview

This repository contains the complete set of lab work and tasks completed for the LAS Machine Learning course. The projects span supervised learning techniques — classification, regression, ensemble methods, dimensionality reduction, and time series forecasting — applied to real-world datasets.

---

## Projects

### 1. Lab 1 — Logistic Regression & Classification Metrics

**File:** `Lab1_LogisticRegression_Metrics_to_complete/Lab1_LogisticRegression_Metrics_to_complete.ipynb`

A foundational lab on classification using Logistic Regression with the **Wine Quality (Red)** dataset. I implemented data loading via HTTP, exploratory visualization of wine ratings, stratified train/test splitting, StandardScaler preprocessing, and model evaluation using scikit-learn's `classification_report`. Key takeaways: understanding precision, recall, F1-score, support, and the impact of class imbalance.

### 2. Lab 2 — Decision Trees & Random Forests for Regression

**File:** `Lab2_DecisionTrees_RandomForests_to_complete/Lab2_DecisionTrees_RandomForests_to_complete.ipynb`

A regression lab using the **Boston Housing** dataset. I trained Decision Tree and Random Forest regressors while sweeping `max_depth` (1–50) to analyze the bias–variance tradeoff and overfitting behavior. I also verified that Random Forest predictions equal the average of individual tree predictions and implemented a stacked generalization approach using Linear and Lasso regression to learn optimal tree weights.

### 3. Task 1 — Face Recognition with LFW Dataset

**File:** `task1_lfw_face_recognition/task1_lfw_face_recognition.ipynb`

A multi-class face recognition pipeline on the **Labeled Faces in the Wild (LFW)** dataset. I applied PCA (99% variance retention) to reduce 2,914-dimensional face images, visualized with t-SNE, and benchmarked 5 classifiers: Logistic Regression, KNN, SVM (RBF), Random Forest, and Gaussian Naive Bayes. The best model was further evaluated with a confusion matrix, classification report, and 5-fold cross-validation. I also analyzed how the number of PCA components affects accuracy.

### 4. Task 2 — Smart City Environmental Noise Monitoring

**File:** `task2_smart_city_noise/task2_smart_city_noise (1).ipynb`

A time series forecasting project for urban noise pollution using data from smart parking meter sensors. I computed **LAeq** from 77-bin noise histograms, resampled to hourly resolution, and trained **LightGBM** models with two configurations (shallow vs. deep trees) to predict noise levels. I performed iterative multi-step forecasting 6 days ahead and compared LightGBM against XGBoost, Random Forest, and Linear Regression using RMSE.

---

## Skills Demonstrated

- **Supervised Learning:** Logistic Regression, Decision Trees, Random Forests, SVM, KNN, Gaussian NB
- **Ensemble Methods:** Bagging, Boosting (LightGBM, XGBoost), Stacked Generalization
- **Dimensionality Reduction:** PCA, t-SNE
- **Time Series Forecasting:** Sliding windows, multi-step iterative forecasting
- **Model Evaluation:** Accuracy, precision, recall, F1-score, MSE, RMSE, R², confusion matrix, cross-validation
- **Data Preprocessing:** StandardScaler, MinMaxScaler, stratified splitting, datetime parsing, resampling
- **Tools & Libraries:** Python, pandas, numpy, matplotlib, seaborn, scikit-learn, LightGBM, XGBoost

---

## How to Run

Each notebook is self-contained and can be opened in **Google Colab** or **Jupyter Notebook**. For tasks requiring Google Drive (Task 2), mount your drive and update the file paths accordingly. All required libraries are listed in the individual project READMEs.
