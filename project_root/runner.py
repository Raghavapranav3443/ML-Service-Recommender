"""
runner.py - verification script for ML pipeline

Steps:
 1. Load CSV
 2. Identify target column (use Match_Quality)
 3. Split into train/test
 4. Train using train_pipeline
 5. Evaluate using correct evaluator (with label encoder)
"""

import os
import pandas as pd

from ml_service_recommender.data_loader import load_csv, train_test_split_simple
from ml_service_recommender.train import train_pipeline
from ml_service_recommender.evaluate import evaluate_classification, evaluate_regression


# ============================================================
# CONFIG
# ============================================================

CSV_PATH = "service_recommendation_data.csv"

# We enforce the only valid target for classification
TARGET_COLUMN = "Match_Quality"


# ============================================================
# LOAD DATA
# ============================================================

df = load_csv(CSV_PATH)
print("Using target column:", TARGET_COLUMN)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split_simple(df, TARGET_COLUMN)

# Determine problem type
if pd.api.types.is_numeric_dtype(y_train):
    problem_type = "regression"
else:
    problem_type = "classification"

print("Problem type:", problem_type)


# ============================================================
# TRAIN PIPELINE
# ============================================================

save_path = "pipeline_verification.joblib"

trained_path = train_pipeline(
    csv_path=CSV_PATH,
    target=TARGET_COLUMN,
    text_features=None,        # categorical-only pipeline
    model_name="gb",           # gradient boosting
    save_path=save_path,
    tfidf_max_features=0       # disable TF-IDF
)

print("Saved trained pipeline to:", trained_path)


# ============================================================
# EVALUATE MODEL
# ============================================================

if problem_type == "classification":
    le_path = trained_path.replace(".joblib", ".label_encoder.joblib")
    metrics = evaluate_classification(
        trained_path,
        X_test,
        y_test,
        label_encoder_path=le_path
    )
else:
    metrics = evaluate_regression(trained_path, X_test, y_test)

print("Metrics:", metrics)
