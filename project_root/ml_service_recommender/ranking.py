"""
ranking.py
Hybrid ranking engine combining:
- TF-IDF cosine similarity (description)
- KNN categorical similarity
- Weighted similarity-based scoring
- Final Top-K ranking with explanations
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer

from .similarity import compute_match_score, convert_score_to_quality
from .explanations import build_recommendation_explanation


# ============================================================
# 1. CONTENT-BASED (TF–IDF) + KNN RANKING
# ============================================================

def advanced_rank_services(df, input_row, top_n=3):
    """
    Performs multi-stage ranking:
    1. Filters dataset based on categorical inputs.
    2. Ranks based on textual similarity (TF-IDF Cosine).
    3. Ranks based on categorical similarity (KNN).
    4. Blends the two into a composite score.

    Returns: DataFrame of top_n ranked services.
    """

    # -----------------------------
    # Filter based on basic matching
    # -----------------------------
    filtered = df[
        (df["Target_Business_Type"] == input_row["Target_Business_Type"]) &
        (df["Price_Category"] == input_row["Price_Category"]) &
        (df["Language_Support"] == input_row["Language_Support"]) &
        (df["Location_Area"] == input_row["Location_Area"])
    ]

    if filtered.empty:
        return pd.DataFrame()

    # -----------------------------
    # TF-IDF cosine similarity
    # -----------------------------
    if "Description" in filtered.columns:
        tfidf = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(filtered["Description"].fillna(""))

        input_desc = input_row.get("Description", "") or ""
        input_vec = tfidf.transform([input_desc])

        sim_scores = cosine_similarity(input_vec, tfidf_matrix).flatten()
        filtered = filtered.copy()
        filtered["Cosine_Score"] = sim_scores
    else:
        filtered["Cosine_Score"] = 0.0

    # -----------------------------
    # KNN categorical similarity
    # -----------------------------
    feature_cols = [
        "Target_Business_Type",
        "Price_Category",
        "Language_Support",
        "Location_Area",
    ]

    knn_features = filtered[feature_cols].astype("category").apply(lambda c: c.cat.codes)

    input_knn_vec = (
        pd.DataFrame([input_row])[feature_cols]
        .astype("category")
        .apply(lambda c: c.cat.codes)
    )

    try:
        k = min(5, len(filtered))
        knn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        knn.fit(knn_features)

        distances, indices = knn.kneighbors(input_knn_vec)
        dist_scores = 1 / (1 + distances.flatten())

        filtered["KNN_Score"] = 0.0
        for idx, score in zip(indices[0], dist_scores):
            filtered.loc[filtered.index[idx], "KNN_Score"] = score
    except:
        filtered["KNN_Score"] = 0.0

    # -----------------------------
    # Composite score blending
    # -----------------------------
    filtered["Final_Score"] = (
        (0.6 * filtered["Cosine_Score"]) +
        (0.4 * filtered["KNN_Score"])
    )

    return filtered.sort_values("Final_Score", ascending=False).head(top_n)


# ============================================================
# 2. SIMILARITY ENGINE RANKING (Hybrid)
# ============================================================

def similarity_rank_services(df, user_row, top_k=3):
    """
    Uses weighted categorical + text similarity engine + generates explanations.
    """

    scores = []

    for _, row in df.iterrows():
        score = compute_match_score(user_row, row)
        quality = convert_score_to_quality(score)
        explanation = build_recommendation_explanation(user_row, row)

        scores.append({
            "Service_ID": row["Service_ID"],
            "Service_Name": row["Service_Name"],
            "Score": score,
            "Quality": quality,
            "Explanation": explanation
        })

    ranked = sorted(scores, key=lambda x: x["Score"], reverse=True)
    return ranked[:top_k]


# ============================================================
# 3. MASTER RANK FUNCTION (Final)
# ============================================================

def rank_services(df, user_row, top_k=3):
    """
    This is the main ranking function used everywhere.
    
    Steps:
    1. Run advanced TF-IDF + KNN filtering.
    2. If results found: score them with similarity engine + explanations.
    3. If no matches: run fallback pure similarity ranking.
    """

    # Stage 1: advanced hybrid ranking
    primary = advanced_rank_services(df, user_row, top_k)

    if not primary.empty:
        ranked = []

        for _, row in primary.iterrows():
            score = compute_match_score(user_row, row)
            quality = convert_score_to_quality(score)
            explanation = build_recommendation_explanation(user_row, row)

            ranked.append({
                "Service_ID": row["Service_ID"],
                "Service_Name": row["Service_Name"],
                "Score": score,
                "Quality": quality,
                "Explanation": explanation
            })

        ranked = sorted(ranked, key=lambda x: x["Score"], reverse=True)
        return ranked[:top_k]

    # Stage 2: fallback to generic similarity-based ranking
    return similarity_rank_services(df, user_row, top_k)
