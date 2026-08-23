"""
Data pipeline utility to eliminate duplication across training scripts.

Provides prepare_data() function that loads, preprocesses, and transforms
UNSW-NB15 data for model training.
"""
from pathlib import Path
from typing import Any, Tuple
import numpy as np
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer

from src.config import DATA_DIR
from src.data.loader import load_dataset, TARGET_COL
from src.data.preprocessor import (
    build_preprocessor,
    encode_labels,
    categorical_column_indices,
)


def prepare_data(
    feature_cols: list[str],
    train_path: Path | None = None,
    test_path: Path | None = None,
) -> Tuple[
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    ColumnTransformer,
    list[str],
    list[int],
]:
    """
    Load and preprocess UNSW-NB15 data for training.

    Args:
        feature_cols: List of feature column names to use
        train_path: Path to training CSV (default: DATA_DIR/UNSW_NB15_training-set.csv)
        test_path: Path to test CSV (default: DATA_DIR/UNSW_NB15_testing-set.csv)

    Returns:
        Tuple of:
        - X_train_transformed: Preprocessed training features
        - X_test_transformed: Preprocessed test features
        - y_train: Encoded training labels
        - y_test: Encoded test labels
        - preprocessor: Fitted ColumnTransformer
        - classes: List of class names in order
        - categorical_indices: Indices of categorical features in transformed space
    """
    if train_path is None:
        train_path = DATA_DIR / "UNSW_NB15_training-set.csv"
    if test_path is None:
        test_path = DATA_DIR / "UNSW_NB15_testing-set.csv"

    # Load data
    train_df = load_dataset(train_path)
    test_df = load_dataset(test_path)

    # Extract features and target
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train, classes = encode_labels(train_df[TARGET_COL])
    y_test, _ = encode_labels(test_df[TARGET_COL])

    # Build and fit preprocessor
    preprocessor = build_preprocessor(feature_cols)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Compute categorical feature indices
    cat_indices = categorical_column_indices(feature_cols)

    return (
        X_train_transformed,
        X_test_transformed,
        y_train,
        y_test,
        preprocessor,
        classes,
        cat_indices,
    )
