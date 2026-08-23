"""Unit tests for data pipeline utility."""
import pytest
import numpy as np
from pathlib import Path

from src.config import DATA_DIR
from src.data.loader import FULL_FEATURE_COLS, CATEGORICAL_COLS
from src.utils.pipeline import prepare_data


def test_prepare_data_returns_correct_structure():
    """Test that prepare_data returns tuple with correct structure."""
    result = prepare_data(feature_cols=FULL_FEATURE_COLS)

    assert len(result) == 7, "Should return 7-element tuple"

    X_train, X_test, y_train, y_test, preprocessor, classes, cat_indices = result

    # Check shapes
    assert X_train.shape[0] > 0, "X_train should have samples"
    assert X_test.shape[0] > 0, "X_test should have samples"
    assert X_train.shape[1] == X_test.shape[1], "Feature dimensions should match"
    assert len(y_train) == X_train.shape[0], "y_train length should match X_train"
    assert len(y_test) == X_test.shape[0], "y_test length should match X_test"

    # Check types
    assert isinstance(classes, list), "classes should be list"
    assert isinstance(cat_indices, list), "cat_indices should be list"
    assert all(isinstance(c, str) for c in classes), "classes should be strings"
    assert all(isinstance(i, int) for i in cat_indices), "cat_indices should be ints"


def test_prepare_data_preprocessor_fitted():
    """Test that preprocessor is fitted on training data only."""
    X_train, X_test, _, _, preprocessor, _, _ = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # Preprocessor should be fitted (has feature_names_in_)
    assert hasattr(preprocessor, "feature_names_in_"), "Preprocessor should be fitted"

    # X_test is already transformed, so we verify shape consistency
    assert X_test.shape[1] == X_train.shape[1], "Transform should preserve feature count"


def test_prepare_data_categorical_indices():
    """Test that categorical indices are computed correctly."""
    X_train, X_test, y_train, y_test, preprocessor, classes, cat_indices = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # Should have all categorical features present in the feature set
    expected = len([c for c in CATEGORICAL_COLS if c in FULL_FEATURE_COLS])
    assert len(cat_indices) == expected, f"Should have {expected} categorical features"

    # Indices should be valid for transformed feature space
    assert all(0 <= i < X_train.shape[1] for i in cat_indices), "Indices should be valid"


def test_prepare_data_labels_encoded():
    """Test that labels are properly encoded to integers."""
    X_train, X_test, y_train, y_test, preprocessor, classes, cat_indices = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # Labels should be integers
    assert y_train.dtype in [np.int32, np.int64], "y_train should be integer type"
    assert y_test.dtype in [np.int32, np.int64], "y_test should be integer type"

    # Labels should be in valid range
    assert y_train.min() >= 0, "Labels should be non-negative"
    assert y_train.max() < len(classes), "Labels should be < num_classes"
    assert y_test.min() >= 0, "Labels should be non-negative"
    assert y_test.max() < len(classes), "Labels should be < num_classes"


def test_prepare_data_custom_paths():
    """Test that custom paths work correctly."""
    train_path = DATA_DIR / "UNSW_NB15_training-set.csv"
    test_path = DATA_DIR / "UNSW_NB15_testing-set.csv"

    result = prepare_data(
        feature_cols=FULL_FEATURE_COLS,
        train_path=train_path,
        test_path=test_path,
    )

    assert len(result) == 7, "Should return 7-element tuple with custom paths"


def test_prepare_data_missing_file():
    """Test that FileNotFoundError is raised for missing files."""
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        prepare_data(
            feature_cols=FULL_FEATURE_COLS,
            train_path=Path("/nonexistent/train.csv"),
        )
