# Pima Indians Diabetes Prediction

Binary classification of diabetes onset from diagnostic measurements, built for the **AI for Medicine** course (Prof. Stefano Diciotti, University of Bologna, A.Y. 2024/2025).

## Problem

Predict whether a patient has diabetes (1) or not (0) from 8 clinical measurements. The dataset is the [Pima Indians Diabetes Database](https://archive.ics.uci.edu/dataset/186/pima+indians+diabetes): 768 female patients of Pima Indian heritage, aged 21 or older.

Features: pregnancies, plasma glucose (2-hour OGTT), diastolic blood pressure, triceps skin fold thickness, 2-hour serum insulin, BMI, diabetes pedigree function, age.

## Approach

1. **Missing values:** zeros in glucose, blood pressure, skin thickness, insulin and BMI are physiologically impossible, so they were treated as missing and imputed with the column mean.
2. **Split:** stratified 80/20 train/test split (`random_state=42`) to keep the class ratio in both sets.
3. **Scaling:** `StandardScaler` fitted on the training set only, then applied to the test set.
4. **Models compared:** Logistic Regression, Support Vector Machine, Random Forest, K-Nearest Neighbors.
5. **Tuning:** `GridSearchCV` (5-fold, 48 parameter combinations) on the Random Forest.

## Results (test set, 154 patients)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest (default)** | **0.786** | **0.723** | **0.630** | **0.673** |
| Support Vector Machine | 0.740 | 0.659 | 0.537 | 0.592 |
| K-Nearest Neighbors | 0.740 | 0.630 | 0.630 | 0.630 |
| Logistic Regression | 0.695 | 0.578 | 0.482 | 0.525 |
| Random Forest (tuned) | 0.721 | 0.628 | 0.500 | 0.557 |

Best tuned parameters: `criterion='gini', max_depth=6, max_features='log2', n_estimators=100` (cross-validation accuracy 0.782).

**Observations**
- Random Forest gave the best overall test performance, suggesting non-linear relationships between the features and the outcome.
- The tuned model scored higher in cross-validation but lower on the held-out test set than the default one. With only 154 test samples, a few patients change the metrics noticeably, so the test score alone is a noisy guide.
- Recall on the diabetic class stays around 0.5 to 0.63 for all models, which matters in a screening setting where missed diagnoses are costly.

## Limitations and next steps

- Mean imputation was fitted on the full dataset before the split, which leaks a small amount of test information. Moving it inside a `Pipeline` after the split is the next fix.
- Small, single-population dataset with no external validation.
- Ideas: KNN or MICE imputation, SMOTE or class weights for the imbalance, gradient boosting (XGBoost, LightGBM), and SHAP for explainability.

## Files

- `Njukeng_Ateihjeih_Ajapmua_AI_for_Medicine_project.ipynb`: full notebook (runs on Google Colab without changes)
- `report.pdf`: project report

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Google Colab
