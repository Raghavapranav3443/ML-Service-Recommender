"""features.py
Feature engineering functions specific to the service recommendation dataset.
Add domain-specific features here.
"""
import pandas as pd
import numpy as np

def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Example transformations:
      - log transform of 'price' if it exists
      - handle simple datetime conversions if present
    """
    df = df.copy()
    if 'price' in df.columns:
        # Create a safe log1p price column
        df['price_log1p'] = df['price'].apply(lambda x: np.nan if pd.isnull(x) else np.log1p(x))
    # Example: if there's a datetime column called 'created_at'
    if 'created_at' in df.columns:
        try:
            df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
            df['created_month'] = df['created_at'].dt.month
            df['created_weekday'] = df['created_at'].dt.weekday
        except Exception:
            pass
    return df
