"""
explanations.py
Generate human-readable recommendation explanations.
"""

import pandas as pd


def explain_feature_match(user_row, service_row):
    """
    Creates a textual explanation of matched categorical features.
    """
    reasons = []

    if user_row["Target_Business_Type"] == service_row["Target_Business_Type"]:
        reasons.append("Business type matches user requirement.")

    if user_row["Price_Category"] == service_row["Price_Category"]:
        reasons.append("Price category aligns well with user's budget.")

    if user_row["Language_Support"] == service_row["Language_Support"]:
        reasons.append("Language support is exactly what the user prefers.")

    if user_row["Location_Area"] == service_row["Location_Area"]:
        reasons.append("Location availability fits the user's region.")

    # If nothing matches
    if not reasons:
        reasons.append("Service partially fits user preferences, but still relevant.")

    return reasons


def explain_using_description(service_description):
    """
    Extract a short explanation from the service description.

    (For now: grab first sentence. Can be replaced with GPT or NLP later.)
    """
    if not isinstance(service_description, str) or service_description.strip() == "":
        return "No description available."

    # Use first sentence as explanation snippet
    parts = service_description.split(".")
    return parts[0].strip() + "."


def build_recommendation_explanation(user_row, service_row):
    """
    Final explanation builder combining:
    - categorical feature matches
    - description-based rationale
    """

    feature_reasons = explain_feature_match(user_row, service_row)
    description_reason = explain_using_description(service_row.get("Description", ""))

    explanation = {
        "feature_reasons": feature_reasons,
        "description_reason": description_reason
    }

    return explanation
