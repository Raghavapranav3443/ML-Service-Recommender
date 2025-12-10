"""
similarity.py
Compute categorical similarity, optional text similarity, and produce
a unified match score + match quality label.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# CATEGORICAL SIMILARITY (simple exact-match scoring)
# ---------------------------------------------------------

def categorical_similarity(user_value, service_value):
    """Return 1 if match, else 0. Case-insensitive."""
    if pd.isna(service_value) or pd.isna(user_value):
        return 0
    return 1 if str(user_value).strip().lower() == str(service_value).strip().lower() else 0


# ---------------------------------------------------------
# TEXT SIMILARITY (optional)
# ---------------------------------------------------------

def compute_text_similarity(user_text, service_text):
    """Return cosine similarity between texts (0–1)."""
    if not user_text or not service_text:
        return 0

    tfidf = TfidfVectorizer(stop_words="english")
    vectors = tfidf.fit_transform([user_text, service_text])
    sim = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return float(sim)


# ---------------------------------------------------------
# FINAL MATCH SCORE ENGINE
# ---------------------------------------------------------

def compute_match_score(
    user_row: dict,
    service_row: dict,
    weights=None,
    use_text=True
):
    """
    Combines categorical similarity + optional text similarity.

    weights = {
        "business_type": 0.30,
        "price_category": 0.25,
        "language": 0.20,
        "location": 0.15,
        "text": 0.10
    }
    """

    if weights is None:
        weights = {
            "business_type": 0.30,
            "price_category": 0.25,
            "language": 0.20,
            "location": 0.15,
            "text": 0.10
        }

    # categorical similarity scores
    s_business = categorical_similarity(
        user_row["Target_Business_Type"],
        service_row["Target_Business_Type"]
    )

    s_price = categorical_similarity(
        user_row["Price_Category"],
        service_row["Price_Category"]
    )

    s_language = categorical_similarity(
        user_row["Language_Support"],
        service_row["Language_Support"]
    )

    s_location = categorical_similarity(
        user_row["Location_Area"],
        service_row["Location_Area"]
    )

    # optional text similarity
    s_text = 0
    if use_text and "Description" in user_row and "Description" in service_row:
        s_text = compute_text_similarity(user_row["Description"], service_row["Description"])

    # Weighted final score
    final_score = (
        s_business * weights["business_type"] +
        s_price * weights["price_category"] +
        s_language * weights["language"] +
        s_location * weights["location"] +
        s_text * weights["text"]
    )

    return round(final_score, 4)


# ---------------------------------------------------------
# QUALITY LABEL (High / Medium / Low)
# ---------------------------------------------------------

def convert_score_to_quality(score):
    if score >= 0.60:
        return "High"
    if score >= 0.30:
        return "Medium"
    return "Low"
