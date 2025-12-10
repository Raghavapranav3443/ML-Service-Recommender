"""
predict.py
Predict helper that loads saved pipeline and label encoder and predicts on DataFrame or single record.
"""
import joblib
import pandas as pd
from typing import Tuple, List, Union
from .ranking import rank_services

def predict_from_df(pipeline_path: str, label_encoder_path: str, df: pd.DataFrame):
    pipe = joblib.load(pipeline_path)
    le = joblib.load(label_encoder_path) if label_encoder_path else None
    preds_enc = pipe.predict(df)
    probs = None
    try:
        probs = pipe.predict_proba(df)
    except Exception:
        probs = None
    if le is not None:
        try:
            preds = le.inverse_transform(preds_enc)
        except Exception:
            preds = preds_enc
    else:
        preds = preds_enc
    return preds, probs

def predict_from_row(pipeline_path: str, label_encoder_path: str, row: dict):
    df = pd.DataFrame([row])
    return predict_from_df(pipeline_path, label_encoder_path, df)


def recommend_services(pipeline_path, label_encoder_path, row, df, top_n=3):
    """
    Runs ML prediction + ranking engine.
    Returns:
        - prediction (High/Medium/Low)
        - probabilities
        - ranked services dataframe
    """
    preds, probs = predict_from_row(pipeline_path, label_encoder_path, row)
    prediction = preds[0]

    ranked = rank_services(df, row, top_n=top_n)

    return prediction, probs, ranked


def predict_with_recommendations(df, user_row, pipeline_path, label_encoder_path=None):
    """
    Runs the ML model prediction + top-3 service ranking engine.
    Returns tuple: (predicted_quality, probs, top_services)
    """

    # ML model prediction
    preds, probs = predict_from_row(pipeline_path, label_encoder_path, user_row)
    predicted_quality = preds[0]

    # Top 3 recommendations from ranking engine
    top_services = rank_services(df, user_row, top_k=3)

    return predicted_quality, probs, top_services
