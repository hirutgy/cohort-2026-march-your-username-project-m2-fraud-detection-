[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/TUlpNHf8)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=23719635&assignment_repo_type=AssignmentRepo)
# APEIRON AI | PROJECT M2 — Hospital Length of Stay Prediction
End-to-End Machine Learning Solution  
Healthcare Domain | Supervised Learning | Regression

## Overview
This repo is a student-ready, end-to-end ML project to predict **hospital length of stay (LOS)** from admission-time information.

**Target**: `length_of_stay_days` (float, \(\ge 0\))

## Folder Structure
- `data/raw/` — raw dataset (provided in Google Classroom)
- `data/processed/` — cleaned table + features
- `src/` — pipeline code (clean → EDA → features → train → evaluate)
- `reports/` — markdown reports and exported figures/metrics
- `models/` — trained model artifacts

## Quickstart (Windows / PowerShell)
1) Place the Classroom file here:
- `data/raw/hospital_encounters.csv`

2) From the project folder:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python -m src.run_pipeline --input data/raw/hospital_encounters.csv
```

## Expected Outputs
After running, you should have:
- `data/processed/encounters_clean.csv`
- `data/processed/features.csv`
- `reports/validation_summary.txt`
- `reports/eda_report.md` + plots in `reports/figures/`
- `reports/evaluation_report.md` + plots in `reports/figures/`
- `reports/metrics/model_comparison.csv`
- `models/champion_model.joblib` and `models/preprocess.joblib`

## Notes (No leakage)
All features are generated to be **available at admission time** (no post-discharge information).

## 3.1 Step-by-Step Implementation

### STEP 1: Data Ingestion & Initial Exploration
**🎯 Objective:** Load dataset, verify schema, understand data structure

**📋 Tasks:**
1. Download dataset from Kaggle or GitHub mirror
2. Load with `pandas`, verify shape (284,807 × 31)
3. Check data types, missing values, duplicates
4. Calculate class distribution (expect ~0.17% fraud)

```python
import pandas as pd
df = pd.read_csv('data/raw/creditcard.csv')
print(f'Shape: {df.shape}')
print(f'Fraud rate: {df["Class"].mean():.4%}')
```

**✅ Output:** `raw_data.csv`, `data_profile.html`

### STEP 2: EDA & Feature Analysis
**🎯 Objective:** Understand feature distributions and fraud patterns

**📋 Tasks:**
1. Visualize Amount distribution (fraud vs legitimate)
2. Analyze Time patterns (hourly fraud rate)
3. Create correlation heatmap for V1–V28 features
4. Identify most discriminative features (`V14`, `V17`, `V12`, `V10`)

**✅ Output:** `eda_report.md`, `figures/distribution.png`, `correlation_heatmap.png`

### STEP 3: Feature Engineering & Class Balancing
**🎯 Objective:** Prepare features and handle severe class imbalance

**📋 Tasks:**
1. Scale Amount feature using `StandardScaler` or `RobustScaler`
2. Create time-based features (`hour_of_day`, `is_night`)
3. Apply SMOTE for oversampling minority class
4. Split data: 70% train, 15% validation, 15% test (stratified)

```python
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
```

**✅ Output:** `features.csv`, `feature_pipeline.pkl`, train/val/test splits

### STEP 4: Model Training & Comparison
**🎯 Objective:** Train multiple models and select the best performer

**📋 Required Models:**
1. Logistic Regression (baseline)
2. Random Forest Classifier
3. XGBoost or Gradient Boosting
4. (Optional) Neural Network (simple MLP)

**📋 Hyperparameter Tuning:**
1. Use `GridSearchCV` or `RandomizedSearchCV`
2. Optimize for F1-score or AUC-ROC (not accuracy!)
3. Use stratified k-fold cross-validation (`k=5`)

**✅ Output:** `model.pkl`, `training_metrics.json`, `cv_results.csv`

### STEP 5: Evaluation & Error Analysis
**🎯 Objective:** Evaluate model performance and analyze failures

**📋 Required Metrics:**
1. Confusion Matrix (TP, TN, FP, FN)
2. Precision, Recall, F1-Score
3. ROC Curve and AUC Score
4. Precision-Recall Curve (critical for imbalanced data)

**📋 Error Analysis:**
1. Analyze False Positives: What legitimate transactions look like fraud?
2. Analyze False Negatives: What fraud patterns are we missing?
3. Feature importance: Which features drive predictions?

**✅ Output:** `evaluation_report.md`, `confusion_matrix.png`, `roc_curve.png`, `feature_importance.png`

