# Diabetes Prediction Model (Machine Learning)

## Description

A machine learning model that predicts whether a patient is likely to have diabetes based on medical diagnostic features. Built using Logistic Regression and trained on the Pima Indians Diabetes Dataset.

## Project Overview

This project uses supervised learning to classify patients into two categories:

- `0` → No diabetes
- `1` → Has diabetes

The model analyzes medical inputs such as glucose level, BMI, insulin, and age to make predictions.

---

## Model Details

- **Algorithm:** Logistic Regression
- **Library:** Scikit-Learn
- **Problem Type:** Binary Classification
- **Dataset:** Pima Indians Diabetes Dataset
- **Train/Test Split:** 80/20

---

## Features Used

The model is trained on the following health metrics:

- Pregnancies
- Glucose level
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

---

## Performance

- Validation Accuracy: ~71%

## Disclaimer

This project is for educational purposes only and is not intended for clinical or diagnostic use.

The model’s predictions are based on statistical patterns in the dataset and should not be interpreted as medical advice or a substitute for professional healthcare assessment.

### Results Snapshot

![Validation Accuracy](images/val_acc.png)
![Log Loss Curve](images/log_loss_curve.png)
![Example](images/example_output.png)
