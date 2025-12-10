"""data_loader.py
Functions to load the dataset and a simple train/test split.
"""
import pandas as pd
from typing import Tuple

def load_csv(path: str) -> pd.DataFrame:
    """Load csv into pandas.DataFrame"""
    df = pd.read_csv(path)
    return df

def train_test_split_simple(df: pd.DataFrame, target: str, test_size: float = 0.2, random_state: int = 42):
    """Simple wrapper around sklearn.model_selection.train_test_split"""
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
