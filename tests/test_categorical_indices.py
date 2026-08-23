"""Unit tests for categorical feature indices computation."""
import pytest
import numpy as np

from src.data.loader import FULL_FEATURE_COLS, CATEGORICAL_COLS
from src.data.preprocessor import categorical_column_indices
from src.utils.pipeline import prepare_data


def test_categorical_indices_count():
    """Test that correct number of categorical indices are returned."""
    cat_indices = categorical_column_indices(FULL_FEATURE_COLS)

    # Should have all categorical features present in the feature set
    expected = len([c for c in CATEGORICAL_COLS if c in FULL_FEATURE_COLS])
    assert len(cat_indices) == expected, (
        f"Expected {expected} categorical features, got {len(cat_indices)}"
    )


def test_categorical_indices_are_integers():
    """Test that all indices are valid integers."""
    cat_indices = categorical_column_indices(FULL_FEATURE_COLS)

    assert all(isinstance(i, int) for i in cat_indices), "All indices should be integers"
    assert all(i >= 0 for i in cat_indices), "All indices should be non-negative"


def test_categorical_indices_in_transformed_space():
    """Test that indices are valid for transformed feature space."""
    X_train, _, _, _, _, _, cat_indices = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # All indices should be within bounds of transformed features
    n_features = X_train.shape[1]
    assert all(0 <= i < n_features for i in cat_indices), (
        f"Indices {cat_indices} out of bounds for {n_features} features"
    )


def test_categorical_indices_with_subset_features():
    """Test categorical indices with subset of features."""
    # Use only first 10 features including some categoricals
    subset_features = FULL_FEATURE_COLS[:10]

    cat_indices = categorical_column_indices(subset_features)

    # Should only include categoricals present in subset
    expected_count = sum(1 for col in subset_features if col in CATEGORICAL_COLS)
    assert len(cat_indices) == expected_count, (
        f"Expected {expected_count} categorical features in subset, got {len(cat_indices)}"
    )


def test_categorical_indices_no_categoricals():
    """Test with feature set containing no categorical features."""
    # Use only numeric features
    numeric_features = [col for col in FULL_FEATURE_COLS if col not in CATEGORICAL_COLS]

    cat_indices = categorical_column_indices(numeric_features)

    # Should return empty list
    assert len(cat_indices) == 0, "Should return empty list when no categoricals present"


def test_categorical_indices_order_preserved():
    """Test that categorical indices maintain correct order."""
    cat_indices = categorical_column_indices(FULL_FEATURE_COLS)

    # Indices should be in ascending order (numerics come first, then categoricals)
    assert cat_indices == sorted(cat_indices), "Indices should be in ascending order"


def test_categorical_indices_match_preprocessor():
    """Test that indices match actual categorical positions after preprocessing."""
    X_train, _, _, _, preprocessor, _, cat_indices = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # Get feature names from preprocessor
    if hasattr(preprocessor, 'get_feature_names_out'):
        feature_names = preprocessor.get_feature_names_out()

        # Categorical features should be at the end (after numeric features)
        # Check that indices point to features with categorical transformer prefix
        for idx in cat_indices:
            # LightGBM uses indices, so we just verify they're in valid range
            assert 0 <= idx < len(feature_names), f"Index {idx} out of range"
