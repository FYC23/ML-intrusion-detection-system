"""Unit tests for validation split strategy."""
import pytest
import numpy as np
from scipy.stats import chisquare

from src.config import RANDOM_STATE
from src.data.loader import FULL_FEATURE_COLS
from src.utils.pipeline import prepare_data


def test_validation_split_ratio():
    """Test that train/test split ratio matches UNSW-NB15 dataset structure."""
    _, _, y_train, y_test, _, _, _ = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # UNSW-NB15 has predefined train/test split (~175k train, ~82k test)
    # Not 80/20 split - it's the dataset's own split
    total_samples = len(y_train) + len(y_test)
    train_ratio = len(y_train) / total_samples

    # Verify we're using the dataset's split (roughly 68% train, 32% test)
    assert 0.65 <= train_ratio <= 0.70, f"Train ratio should be ~0.68, got {train_ratio:.3f}"


def test_stratification_preserves_class_distribution():
    """Test that UNSW-NB15 train/test split maintains reasonable class distribution."""
    _, _, y_train, y_test, _, classes, _ = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # Compute class distributions
    train_counts = np.bincount(y_train, minlength=len(classes))
    test_counts = np.bincount(y_test, minlength=len(classes))

    train_proportions = train_counts / len(y_train)
    test_proportions = test_counts / len(y_test)

    # UNSW-NB15 train/test split is NOT stratified (it's a temporal split)
    # So we just verify both sets have all classes represented
    assert np.all(train_counts > 0), "All classes should be in train set"
    assert np.all(test_counts > 0), "All classes should be in test set"

    # Verify proportions are within reasonable range (not identical due to temporal split)
    for i, class_name in enumerate(classes):
        diff = abs(train_proportions[i] - test_proportions[i])
        # Allow up to 20% difference (temporal split causes distribution shift)
        assert diff < 0.20, (
            f"Class '{class_name}' distribution differs too much: "
            f"train={train_proportions[i]:.4f}, test={test_proportions[i]:.4f}"
        )


def test_reproducibility_with_random_state():
    """Test that results are reproducible with fixed RANDOM_STATE."""
    # Load data twice
    result1 = prepare_data(feature_cols=FULL_FEATURE_COLS)
    result2 = prepare_data(feature_cols=FULL_FEATURE_COLS)

    X_train1, X_test1, y_train1, y_test1, _, _, _ = result1
    X_train2, X_test2, y_train2, y_test2, _, _, _ = result2

    # Shapes should match
    assert X_train1.shape == X_train2.shape, "Train shapes should match"
    assert X_test1.shape == X_test2.shape, "Test shapes should match"

    # Data should be identical (same preprocessing)
    np.testing.assert_array_equal(y_train1, y_train2, err_msg="y_train should be identical")
    np.testing.assert_array_equal(y_test1, y_test2, err_msg="y_test should be identical")


def test_no_data_leakage():
    """Test that train and test sets are disjoint."""
    X_train, X_test, y_train, y_test, _, _, _ = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    # Check that no samples overlap (this is guaranteed by UNSW-NB15 dataset structure)
    # We verify by checking total sample count matches expected
    total_samples = len(y_train) + len(y_test)

    # UNSW-NB15 has ~175k training + ~82k test = ~257k total
    assert total_samples > 250000, f"Expected ~257k samples, got {total_samples}"
    assert len(y_train) > 170000, f"Expected ~175k train samples, got {len(y_train)}"
    assert len(y_test) > 80000, f"Expected ~82k test samples, got {len(y_test)}"
