"""Sklearn preprocessing for IDS features: impute/scale numerics, impute/ordinal-encode categoricals, and attack label maps."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from src.data.loader import CATEGORICAL_COLS

LABEL_CLASSES = [
    "normal", "fuzzers", "analysis", "backdoor", "dos",
    "exploits", "generic", "reconnaissance", "shellcode", "worms"
]
_LABEL_MAP = {label: i for i, label in enumerate(LABEL_CLASSES)}


def build_preprocessor(feature_cols: list) -> ColumnTransformer: 
    """Build preprocessor for the given feature_cols subset."""
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    # mainly standard procedure
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")), # sorta irrelvant b/c dataset has no NaNs
        ("scale", StandardScaler()), # common in sklearn, optional for lightGBM
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    # ColumnTransformer -> used to apply diff preprocessing steps to diff columns
    return ColumnTransformer([ # stacks outputs in order of list
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])


def categorical_column_indices(feature_cols: list) -> list[int]:
    """Indices of categorical columns in transformed ColumnTransformer output."""
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols] 
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    return list(range(len(num_cols), len(num_cols) + len(cat_cols)))


def encode_labels(series: pd.Series):
    unknown = set(series.unique()) - set(LABEL_CLASSES)
    if unknown:
        raise ValueError(f"Unknown attack categories: {unknown}. Add them to LABEL_CLASSES.")
    # .astype(np.int32) = commonly used b/c .map() often yields nullable / platform-dependent types
    return series.map(_LABEL_MAP).astype(np.int32).values, LABEL_CLASSES 
