# Glider Flight State Detection using Machine Learning

This project focuses on detecting safety-critical glider flight states (stall entry, incipient spin, recovery) using machine learning on flight telemetry data.

The main goal is to determine whether models trained on **simulator data** can generalize to **real-world flight logs**.

---

## Overview

The pipeline processes raw flight logs and converts them into features suitable for classification:

IGC Files → CSV → Signal Computation → Sliding Window Features → Labeling → Model Training → Evaluation

We use a combination of statistical features (mean, variance, slope, etc.) extracted from short time windows of flight data.

---

## Dataset

- **Simulator data**: Used for training  
- **Real flight data**: Used as a holdout validation set  

---

## Models Used

- Logistic Regression  
- Support Vector Machine (RBF)  
- Random Forest  
- Gradient Boosting  
- k-Nearest Neighbors  

Evaluation is based on **macro-F1 score** due to class imbalance.

---

## Flight States

- normal  
- stall_entry  
- incipient_spin  
- recovery  

---

## How to Run
1. Make sure /data_csv is in the same directory as main.py
2. run 'python3 main.py'

---

## Outputs

Saved in `outputs/presentation_plots`:
- Model performance
- Confusion matrix
- Per-class metrics
- Latency plots
- PCA plots

---

## Key Result

Gradient Boosting performed best and generalized well to real flight data.

---

## Limitations

- Heuristic labels  
- Small real dataset  
- Class imbalance  
- Simulator vs real gap  

---

## Authors

Joshua Krug
Joeseph Maroney
Florida State University
