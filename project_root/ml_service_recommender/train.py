"""train.py
Training script that takes a dataframe path, target column, and trains a model,
saving the trained pipeline to disk.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from ml_service_recommender.preprocess import build_preprocessor
from ml_service_recommender.models import build_classifier_pipeline
from ml_service_recommender.evaluate import evaluate_classification


def train_pipeline(
    csv_path: str,
    target: str,
    text_features=None,
    model_name="gb",
    save_path="pipeline.joblib",
    tfidf_max_features=500
):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Basic cleaning: drop rows with missing target
    df = df.dropna(subset=[target])
    allowed_features = [
    "Target_Business_Type",
    "Price_Category",
    "Language_Support",
    "Location_Area",
    target
]

    df = df[allowed_features]  # restrict features


    # Identify feature columns
    if text_features is None:
        text_features = []

    # Determine numeric and categorical cols
    numeric_features = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Remove target from features
    if target in numeric_features:
        numeric_features.remove(target)
    if target in categorical_features:
        categorical_features.remove(target)
    if target in text_features:
        text_features.remove(target)

    # Remove text_features from categorical (avoid duplication)
    categorical_features = [c for c in categorical_features if c not in text_features]

    # TF-IDF vectorizer (if text features exist)
    tfidf = None
    if text_features:
        tfidf = TfidfVectorizer(
            max_features=tfidf_max_features,
            stop_words="english"
        )

    # Build preprocessing transformer
    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        text_features=text_features,
        tfidf_vectorizer=tfidf
    )

    # Label encode the target
    le = LabelEncoder()
    df[target] = df[target].astype(str).str.strip()
    df[target] = le.fit_transform(df[target])

    # Train/test split
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Build the model pipeline
    pipeline = build_classifier_pipeline(preprocessor, model_name=model_name)

    # Fit the model
    pipeline.fit(X_train, y_train)

    # Save trained pipeline
    joblib.dump(pipeline, save_path)

    # Save label encoder
    le_path = save_path.replace(".joblib", ".label_encoder.joblib")
    joblib.dump(le, le_path)

    print(f"Saved pipeline to: {save_path}")

    # Evaluate
    metrics = evaluate_classification(
        save_path,
        X_test,
        y_test,
        label_encoder_path=le_path
    )

    print("Metrics:", metrics)

    return save_path
