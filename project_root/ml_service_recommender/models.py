"""models.py
Model definitions and helper functions.
Provides a function to build a sklearn pipeline with a classifier or regressor.
"""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier


def build_classifier_pipeline(
    preprocessor,
    model_name="gb",
    model_params=None
):
    """
    Build a classifier pipeline with a preprocessor + model.
    model_name: "gb" or "logreg"
    model_params: optional dict to override default model params
    """

    # Default model params
    if model_params is None:
        model_params = {}

    # Select model
    if model_name.lower() in ["gb", "gradientboosting", "gradient_boosting"]:
        model = GradientBoostingClassifier(**model_params)

    elif model_name.lower() in ["logreg", "logistic", "logisticregression"]:
        model = LogisticRegression(
            max_iter=500,
            n_jobs=-1 if "n_jobs" in LogisticRegression().get_params() else None,
            **model_params
        )

    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    # Create pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline
