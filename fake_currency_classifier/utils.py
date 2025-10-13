from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def set_random_seed(seed: int | None) -> None:
    if seed is None:
        return
    np.random.seed(seed)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    Select and order a fixed set of feature columns by name.
    Missing columns are created as NaN to be handled by subsequent imputers.
    Extra columns are ignored.
    """

    def __init__(self, feature_names: list[str]):
        # Important: do not modify constructor parameters to satisfy sklearn clone checks
        self.feature_names = feature_names

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):  # type: ignore[override]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # type: ignore[override]
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ColumnSelector expects a pandas DataFrame input")
        # Create missing columns as NaN
        data = {}
        for name in self.feature_names:
            if name in X.columns:
                data[name] = X[name].to_numpy()
            else:
                data[name] = np.full(shape=(len(X),), fill_value=np.nan, dtype=float)
        ordered = np.column_stack([data[name] for name in self.feature_names])
        return ordered


@dataclass
class Dataset:
    features: pd.DataFrame
    labels: pd.Series
    feature_names: list[str]


def load_dataset(csv_path: str, label_column: str) -> Dataset:
    df = pd.read_csv(csv_path)
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found in: {csv_path}")

    labels = df[label_column]
    # Normalize labels to numeric 0/1 if they are strings or mixed
    if not np.issubdtype(labels.dtype, np.number):
        lower = labels.astype(str).str.strip().str.lower()
        mapping = {
            "fake": 1,
            "counterfeit": 1,
            "fraud": 1,
            "original": 0,
            "genuine": 0,
            "real": 0,
        }
        mapped = lower.map(mapping)
        if mapped.isna().any():
            # Try to coerce to 0/1
            coerced = pd.to_numeric(lower, errors="coerce")
            if coerced.isna().any():
                unknown = sorted(set(lower[mapped.isna() & coerced.isna()].unique()))
                raise ValueError(
                    "Labels must be numeric 0/1 or one of {fake,counterfeit,fraud,original,genuine,real}. "
                    f"Unknown labels found: {unknown}"
                )
            labels = coerced.astype(int)
        else:
            labels = mapped.astype(int)

    numeric_features = df.drop(columns=[label_column]).select_dtypes(include=[np.number])
    if numeric_features.empty:
        raise ValueError("No numeric feature columns found. Ensure your CSV has numeric features.")

    # Align labels with features index just in case
    labels = labels.loc[numeric_features.index]

    return Dataset(features=numeric_features, labels=labels, feature_names=list(numeric_features.columns))


def save_pipeline(pipeline: object, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    joblib.dump(pipeline, output_path)


def load_pipeline(model_path: str) -> object:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)
