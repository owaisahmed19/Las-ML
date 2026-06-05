# Lab 1: Logistic Regression & Classification Metrics

**Course:** LAS — Machine Learning

## Overview

This lab introduces the fundamentals of supervised machine learning with a focus on **classification** using **Logistic Regression**. The practical exercise uses the **Wine Quality (Red Wine)** dataset from the UCI Machine Learning Repository to predict wine quality ratings based on physicochemical properties.

## Objectives

- Understand the distinction between classification and regression problems
- Learn proper dataset splitting (train/test) and the importance of stratification
- Handle data types and preprocessing (encoding, scaling)
- Train and evaluate a Logistic Regression classifier using scikit-learn
- Interpret classification metrics: precision, recall, F1-score, and support

## Dataset

- **Source:** [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv)
- **Features:** 11 physicochemical attributes (acidity, pH, alcohol, sulfur dioxide, etc.)
- **Target:** Wine quality score (integer 0–10)
- **Samples:** 1,599 red wine variants

## Key Steps

1. **Data Loading** — Load CSV from UCI repository via HTTP
2. **Exploratory Analysis** — Visualize wine rating distribution
3. **Train/Test Split** — Compare random vs. stratified splitting (50/50 and 70/30 ratios)
4. **Data Type Inspection** — Verify all features are numeric; apply StandardScaler preprocessing
5. **Model Training** — Train `LogisticRegression` with `max_iter=10000`
6. **Evaluation** — Use `classification_report` to assess performance on test set
7. **Analysis** — Review support values, class imbalance, and metric interpretation

## Requirements

- Python 3.x
- pandas, numpy, matplotlib, seaborn
- scikit-learn

## Usage

Open the notebook in Google Colab or Jupyter and run cells sequentially. The notebook is designed as a **"to complete"** exercise with guided tasks.
