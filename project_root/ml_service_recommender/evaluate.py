"""evaluate.py
Evaluation utilities for classification and regression.
Handles binary and multiclass classification by selecting appropriate averaging.
"""

import joblib
import numpy as np
from typing import Optional, Dict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    r2_score
)


# ============================================================
# CLASSIFICATION EVALUATION
# ============================================================

def evaluate_classification(
    pipeline_path: str,
    X_test,
    y_test,
    label_encoder_path: Optional[str] = None
) -> Dict:

    # Load pipeline
    pipe = joblib.load(pipeline_path)

    # Load label encoder (optional)
    le = joblib.load(label_encoder_path) if label_encoder_path else None

    # -----------------------------
    # Pred (encoded) from pipeline
    # -----------------------------
    y_pred_enc = pipe.predict(X_test)

    # -----------------------------
    # Decode if needed
    # -----------------------------
    if le is not None:
        y_pred_decoded = le.inverse_transform(y_pred_enc)

        # If y_test is already strings, skip decoding
        if isinstance(y_test.iloc[0], str):
            y_test_decoded = y_test
        else:
            y_test_decoded = le.inverse_transform(y_test)
    else:
        y_pred_decoded = y_pred_enc
        y_test_decoded = y_test

    # -----------------------------
    # Classification metrics
    # -----------------------------
    try:
        auc = roc_auc_score(
            y_test,
            pipe.predict_proba(X_test),
            multi_class="ovr"
        )
    except Exception:
        auc = None

    metrics = {
        "accuracy": accuracy_score(y_test_decoded, y_pred_decoded),
        "precision": precision_score(
            y_test_decoded, y_pred_decoded, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test_decoded, y_pred_decoded, average="weighted", zero_division=0
        ),
        "f1": f1_score(
            y_test_decoded, y_pred_decoded, average="weighted", zero_division=0
        ),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y_test_decoded, y_pred_decoded).tolist(),
    }

    return metrics


# ============================================================
# REGRESSION EVALUATION
# ============================================================

def evaluate_regression(
    pipeline_path: str,
    X_test,
    y_test
) -> Dict:

    # Load pipeline
    pipe = joblib.load(pipeline_path)

    # Predict
    preds = pipe.predict(X_test)

    # Ensure numpy arrays
    preds = np.array(preds)
    y_test = np.array(y_test)

    # -----------------------------
    # Regression metrics
    # -----------------------------
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    return {
        "mse": mse,
        "rmse": rmse,
        "r2": r2
    }
