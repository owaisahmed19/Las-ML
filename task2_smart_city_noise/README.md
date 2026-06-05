# Task 2: Smart City — Environmental Noise Monitoring

**Course:** LAS — Machine Learning for IoT  
**Supervisor:** Michel Salomon  
**Reference Paper:** *"Deep Learning and Gradient Boosting for Urban Environmental Noise Monitoring in Smart Cities"* — Renaud, Karam, Salomon, Couturier (Expert Systems with Applications, 218, 2023)

## Overview

This project tackles **urban noise pollution prediction** using data from smart parking meter sensors. It applies **LightGBM** (Gradient Boosting) and other models to forecast environmental noise levels (LAeq) for the next hour and up to 6 days ahead. The work also explores how models can help detect sensor tampering or anomalous data.

## Objectives

- Load and preprocess real-world noise histogram data from parking meters (IDs: 500, 515, 521)
- Compute **LAeq** (equivalent continuous sound level) from 77-bin noise histograms
- Clean timestamps and resample to **hourly** resolution (May 2019 – Jan 2020)
- Visualize daily and weekly noise patterns across different sensors
- Build **LightGBM** regression models with two configurations (shallow vs. deep trees)
- Evaluate using **RMSE** and visualize predictions vs. actual values
- Perform **iterative multi-step forecasting** (6 days / 144 hours ahead)
- Compare LightGBM against **XGBoost, Random Forest, and Linear Regression**

## Dataset

- **Source:** Smart parking meter acoustic sensors (IDs 500, 515, 521)
- **Raw data:** 77-bin noise histograms per measurement
- **Period:** May 2019 – January 2020
- **Target:** Hourly LAeq (dB)

## Key Steps

1. **Imports** — numpy, pandas, matplotlib, seaborn, lightgbm, sklearn, xgboost
2. **Data Loading** — Mount Google Drive; load CSV files for 3 parking meters
3. **LAeq Computation** — Convert histogram bins to dB using Eq. 1 from the paper
4. **Preprocessing** — Parse timestamps; resample to hourly; filter date range
5. **Visualization** — Time series plots; weekly/diurnal pattern heatmaps
6. **Train/Test Split** — Focus on sensor 515; MinMaxScaler; sliding window (look-back=24h)
7. **LightGBM Config 1** — Shallow trees: `num_leaves=31`, `lr=0.1`, `n_estimators=100`
8. **LightGBM Config 2** — Deeper trees: `num_leaves=63`, `lr=0.05`, `n_estimators=200`
9. **Evaluation** — RMSE comparison; inverse-transform predictions; overlay plots
10. **6-Day Forecast** — Iterative multi-step prediction from the last known sequence
11. **Model Comparison** — Benchmark against XGBoost, Random Forest, Linear Regression

## Key Findings

- LightGBM achieves strong short-term (1-hour) noise prediction accuracy
- Multi-step forecasts degrade gracefully over the 6-day horizon
- Model comparison reveals best RMSE among the tested approaches
- The approach can be extended to detect sensor tampering via prediction residuals

## Requirements

- Python 3.x
- numpy, pandas, matplotlib, seaborn
- lightgbm, xgboost, scikit-learn
- Google Colab (for Drive mounting) or local CSV files

## Usage

Open in Google Colab, mount Google Drive, and update the file paths to your CSV files. Run cells sequentially from data loading through evaluation.
