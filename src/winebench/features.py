"""Feature matrices and the train/test protocols used in the report."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import CATEGORY, PHYSICOCHEMICAL, TARGET

SEED = 1693
FEATURES = [*PHYSICOCHEMICAL, "category_red", "category_white"]


def design_matrix(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One-hot the wine colour exactly as the original (``to_dummies``)."""
    wide = df.to_dummies(CATEGORY)
    for col in ("category_red", "category_white"):  # guard against single-colour frames
        if col not in wide.columns:
            wide = wide.with_columns(pl.lit(0, dtype=pl.UInt8).alias(col))
    X = wide.select(FEATURES).to_numpy().astype(np.float64)
    y = df[TARGET].to_numpy().astype(np.int64)
    return X, y


def original_split(X: np.ndarray, y: np.ndarray):
    """The notebook's protocol: one random 50/50 split, seed 1693, not stratified."""
    return train_test_split(X, y, test_size=0.5, random_state=SEED)


def deduplicate(df: pl.DataFrame) -> pl.DataFrame:
    """Drop exact duplicate rows (features + colour + label), keeping first occurrence."""
    return df.unique(maintain_order=True, keep="first")


def duplicate_mask(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """True for each test row whose feature vector also appears in the training set."""
    seen = {row.tobytes() for row in np.ascontiguousarray(X_train)}
    return np.array([row.tobytes() in seen for row in np.ascontiguousarray(X_test)])


def cv_splits(y: np.ndarray, n_splits: int = 5, n_repeats: int = 1):
    """Stratified K-fold indices, optionally repeated with different seeds."""
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        # quality 9 has only 5 rows; StratifiedKFold warns but handles it.
        yield from skf.split(np.zeros(len(y)), y)
