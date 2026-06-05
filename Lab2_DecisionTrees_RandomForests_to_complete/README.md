# Lab 2: Decision Trees & Random Forests for Regression

**Course:** LAS — Machine Learning

## Overview

This lab explores **regression** using **Decision Trees** and **Random Forests** on the classic **Boston Housing** dataset. It covers model training, hyperparameter tuning (max_depth), overfitting analysis, feature importance, and ensemble stacking with linear regression.

## Objectives

- Understand regression metrics: Max Error, MAE, MSE, R² score
- Train and visualize Decision Tree regressors
- Analyze the effect of `max_depth` on overfitting (bias–variance tradeoff)
- Train Random Forest regressors and compare with single decision trees
- Verify that Random Forest predictions are the average of individual tree predictions
- Implement stacked generalization: learn optimal tree weights via Linear / Lasso Regression

## Dataset

- **Source:** [Boston Housing](http://lib.stat.cmu.edu/datasets/boston) (via Carnegie Mellon)
- **Features:** 13 attributes including crime rate (CRIM), property tax (TAX), pupil–teacher ratio (PTRATIO), etc.
- **Target:** Median value of owner-occupied homes (MEDV) in $1000s
- **Samples:** 506

## Key Steps

1. **Data Loading** — Load raw Boston Housing data; define features and target
2. **Single Decision Tree** — Train with `max_depth=2`; visualize tree rules and feature importance
3. **Depth Sweep** — Train 50 trees (max_depth 1–50); plot MSE and R² curves for train vs. test
4. **Random Forest** — Train RF with `n_estimators=100`; sweep max_depth 1–50; plot metrics
5. **Ensemble Averaging** — Verify RF prediction = mean of individual tree predictions
6. **Stacked Regression** — Use individual tree predictions as features for a Linear / Lasso regression model to learn optimal tree weighting

## Key Findings

- Decision Trees overfit heavily at high `max_depth` (train R² = 1.0), while test performance plateaus
- Random Forests generalize better and are more robust to depth increases
- Stacked Linear Regression can marginally improve upon simple averaging

## Requirements

- Python 3.x
- pandas, numpy, matplotlib
- scikit-learn

## Usage

Open the notebook in Google Colab or Jupyter and complete the marked tasks sequentially.
