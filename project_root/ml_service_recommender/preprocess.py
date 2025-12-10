from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

def build_preprocessor(
    numeric_features=None,
    categorical_features=None,
    text_features=None,
    tfidf_vectorizer=None
):
    numeric_features = numeric_features or []
    categorical_features = categorical_features or []
    text_features = text_features or []

    transformers = []

    # Numeric Pipeline
    if numeric_features:
        numeric_transformer = SimpleImputer(strategy="mean")
        transformers.append(
            ("num", numeric_transformer, numeric_features)
        )

    # Categorical Pipeline
    if categorical_features:
        categorical_transformer = OneHotEncoder(handle_unknown="ignore")
        transformers.append(
            ("cat", categorical_transformer, categorical_features)
        )

    # Text Pipeline (optional)
    if text_features and tfidf_vectorizer is not None:
        transformers.append(
            ("text", tfidf_vectorizer, text_features)
        )

    # Build ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor
