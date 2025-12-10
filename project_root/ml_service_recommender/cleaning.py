"""
cleaning.py
Moderate dataset cleaning for service recommendation dataset.
Removes obvious noise while keeping most data intact.
"""

import pandas as pd
import numpy as np
import re

STOPWORDS = set([
    "the", "is", "in", "at", "of", "and", "a", "an", "to", "for", "with"
])

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)         # URLs
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)         # punctuation
    text = re.sub(r"\d+", " ", text)                    # numbers
    text = re.sub(r"\s+", " ", text).strip()            # extra spaces

    # remove small stopwords
    cleaned = " ".join([w for w in text.split() if w not in STOPWORDS])
    return cleaned


def normalize_category(val: str):
    if not isinstance(val, str):
        return "Unknown"
    return val.strip().title()


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Match_Quality" in df.columns:
        df["Match_Quality"] = df["Match_Quality"].astype(str).str.strip()
    # --- CLEAN CATEGORICAL COLUMNS ---
    cat_cols = ["Price_Category", "Language_Support", "Target_Business_Type", "Location_Area"]

    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).apply(normalize_category)

    # unify price categories
    df["Price_Category"] = df["Price_Category"].replace({
        "Low Cost": "Low",
        "Medium Cost": "Medium",
        "Med": "Medium",
        "High Cost": "High",
    })

    # unify language values
    df["Language_Support"] = df["Language_Support"].replace({
        "Eng": "English",
        "Hindi Only": "Hindi",
        "Both Languages": "Both",
        "Eng/Hin": "Both"
    })

    # remove invalid Match_Quality entries
    if "Match_Quality" in df.columns:
        df = df[df["Match_Quality"].isin(["High", "Medium", "Low"])]

    # --- CLEAN TEXT ---
    if "Description" in df.columns:
        df["Description"] = df["Description"].fillna("").apply(clean_text)

    # Drop rows with EMPTY description after cleaning
    df = df[df["Description"].str.len() > 3]

    # Remove duplicates
    df = df.drop_duplicates()

    # Reset index
    df = df.reset_index(drop=True)

    return df
