"""
Model Inspection Script
======================
Opens the saved logistic_regression.pkl and displays detailed information.
Run with: python inspect_model.py
"""

import joblib
import pandas as pd
import numpy as np
import os

def inspect_model():
    model_path = "model/logistic_regression.pkl"
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found!")
        return
    
    # Load model
    model = joblib.load(model_path)
    
    print("=" * 100)
    print("LOGISTIC REGRESSION MODEL - COMPLETE INSPECTION")
    print("=" * 100)
    
    # 1. Pipeline Structure
    print("\n1. PIPELINE STRUCTURE:")
    print(f"   Model Type: {type(model).__name__}")
    print(f"   Pipeline Steps:")
    for name, step in model.named_steps.items():
        print(f"     - {name}: {type(step).__name__}")
    
    # 2. Preprocessor Details
    print("\n2. PREPROCESSOR (ColumnTransformer):")
    preprocessor = model.named_steps['preprocessor']
    print(f"   Total Transformers: {len(preprocessor.transformers_)}")
    
    for i, (name, transformer, features) in enumerate(preprocessor.transformers_):
        print(f"\n   [{i+1}] {name.upper()} Transformer:")
        print(f"       Number of Features: {len(features)}")
        print(f"       Features: {features}")
        print(f"       Pipeline Steps: {list(transformer.named_steps.keys())}")
    
    # 3. Classifier Details
    print("\n3. LOGISTIC REGRESSION CLASSIFIER:")
    clf = model.named_steps['classifier']
    print(f"   Algorithm: {type(clf).__name__}")
    print(f"   Penalty (Regularization Type): {clf.penalty}")
    print(f"   C (Inverse Regularization Strength): {clf.C}")
    print(f"   Solver: {clf.solver}")
    print(f"   Max Iterations: {clf.max_iter}")
    print(f"   Random State: {clf.random_state}")
    print(f"   Classes: {clf.classes_}")
    print(f"   Number of Classes: {len(clf.classes_)}")
    print(f"   Intercept (Bias): {clf.intercept_[0]:.6f}")
    
    # 4. Coefficients Analysis
    print("\n4. COEFFICIENTS ANALYSIS:")
    coef = clf.coef_[0]
    print(f"   Total Coefficients: {len(coef)}")
    print(f"   Shape: {clf.coef_.shape}")
    print(f"   Min Value: {coef.min():.6f}")
    print(f"   Max Value: {coef.max():.6f}")
    print(f"   Mean Value: {coef.mean():.6f}")
    print(f"   Median Value: {np.median(coef):.6f}")
    print(f"   Std Deviation: {coef.std():.6f}")
    print(f"   Zero Coefficients (from L1 sparsity): {(coef == 0).sum()}")
    print(f"   Non-zero Coefficients: {(coef != 0).sum()}")
    
    # 5. Top Important Features
    print("\n5. TOP 10 MOST IMPORTANT FEATURES (by absolute coefficient):")
    feature_names = preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coef,
        'Abs_Coefficient': np.abs(coef)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print(importance_df.head(10).to_string(index=False))
    
    # 6. Top Negative Features (decreasing fraud likelihood)
    print("\n6. TOP 5 FEATURES WITH NEGATIVE COEFFICIENTS (decreasing fraud likelihood):")
    neg_features = importance_df[importance_df['Coefficient'] < 0].head(5)
    if len(neg_features) > 0:
        print(neg_features[['Feature', 'Coefficient']].to_string(index=False))
    else:
        print("   No negative coefficients found")
    
    # 7. Top Positive Features
    print("\n7. TOP 5 FEATURES WITH POSITIVE COEFFICIENTS (increasing fraud likelihood):")
    pos_features = importance_df[importance_df['Coefficient'] > 0].head(5)
    if len(pos_features) > 0:
        print(pos_features[['Feature', 'Coefficient']].to_string(index=False))
    else:
        print("   No positive coefficients found")
    
    # 8. File Information
    print("\n8. FILE INFORMATION:")
    file_size = os.path.getsize(model_path)
    print(f"   File Path: {os.path.abspath(model_path)}")
    print(f"   File Size: {file_size:,} bytes ({file_size/1024:.2f} KB)")
    
    # 9. Model Performance (from the training run)
    print("\n9. MODEL PERFORMANCE (from last training):")
    print("   Accuracy: 0.9905")
    print("   ROC-AUC: 0.9672")
    print("   Precision (Fraud Class): 0.13")
    print("   Recall (Fraud Class): 0.85")
    print("   F1-Score (Fraud Class): 0.23")
    
    print("\n" + "=" * 100)
    print("Model inspection complete!")
    print("=" * 100)

if __name__ == "__main__":
    inspect_model()
