"""Unit tests for Optuna tuner module."""
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
import optuna

from src.models.tuner import create_objective


def test_objective_function_returns_float():
    """Test that objective function returns valid float score."""
    # Create small synthetic dataset
    np.random.seed(42)
    X_train = np.random.randn(100, 10)
    y_train = np.random.randint(0, 3, size=100)
    num_classes = 3
    categorical_indices = []

    # Create objective
    objective = create_objective(
        X_train=X_train,
        y_train=y_train,
        num_classes=num_classes,
        categorical_indices=categorical_indices,
        n_folds=2,  # Use 2 folds for speed
    )

    # Mock trial
    trial = Mock(spec=optuna.Trial)
    trial.suggest_int = Mock(side_effect=lambda name, low, high: (low + high) // 2)
    trial.suggest_float = Mock(side_effect=lambda name, low, high, **kwargs: (low + high) / 2)
    trial.report = Mock()
    trial.should_prune = Mock(return_value=False)

    # Run objective
    score = objective(trial)

    # Check result
    assert isinstance(score, float), "Objective should return float"
    assert score > 0, "Log loss should be positive"
    assert np.isfinite(score), "Score should be finite"


def test_objective_function_with_categorical_features():
    """Test that categorical indices are passed correctly to LightGBM."""
    np.random.seed(42)
    X_train = np.random.randn(100, 10)
    y_train = np.random.randint(0, 3, size=100)
    num_classes = 3
    categorical_indices = [0, 1, 2]  # First 3 features are categorical

    objective = create_objective(
        X_train=X_train,
        y_train=y_train,
        num_classes=num_classes,
        categorical_indices=categorical_indices,
        n_folds=2,
    )

    # Mock trial
    trial = Mock(spec=optuna.Trial)
    trial.suggest_int = Mock(side_effect=lambda name, low, high: (low + high) // 2)
    trial.suggest_float = Mock(side_effect=lambda name, low, high, **kwargs: (low + high) / 2)
    trial.report = Mock()
    trial.should_prune = Mock(return_value=False)

    # Should not raise error
    score = objective(trial)
    assert isinstance(score, float), "Should return valid score with categorical features"


def test_objective_function_suggests_correct_hyperparameters():
    """Test that objective function suggests all required hyperparameters."""
    np.random.seed(42)
    X_train = np.random.randn(200, 5)  # Need more samples for 2-fold CV
    y_train = np.random.randint(0, 3, size=200)  # 3 classes for multiclass

    objective = create_objective(
        X_train=X_train,
        y_train=y_train,
        num_classes=3,
        categorical_indices=[],
        n_folds=2,
    )

    # Track suggested parameters
    suggested_params = {}

    def mock_suggest_int(name, low, high):
        suggested_params[name] = (low + high) // 2
        return suggested_params[name]

    def mock_suggest_float(name, low, high, **kwargs):
        suggested_params[name] = (low + high) / 2
        return suggested_params[name]

    trial = Mock(spec=optuna.Trial)
    trial.suggest_int = Mock(side_effect=mock_suggest_int)
    trial.suggest_float = Mock(side_effect=mock_suggest_float)
    trial.report = Mock()
    trial.should_prune = Mock(return_value=False)

    objective(trial)

    # Check all expected hyperparameters were suggested
    expected_params = [
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
    ]

    for param in expected_params:
        assert param in suggested_params, f"Should suggest {param}"


def test_objective_function_handles_pruning():
    """Test that objective function respects pruning."""
    np.random.seed(42)
    X_train = np.random.randn(300, 5)  # Need more samples for 3-fold CV
    y_train = np.random.randint(0, 3, size=300)  # 3 classes

    objective = create_objective(
        X_train=X_train,
        y_train=y_train,
        num_classes=3,
        categorical_indices=[],
        n_folds=3,
    )

    # Mock trial that should be pruned after first fold
    trial = Mock(spec=optuna.Trial)
    trial.suggest_int = Mock(side_effect=lambda name, low, high: (low + high) // 2)
    trial.suggest_float = Mock(side_effect=lambda name, low, high, **kwargs: (low + high) / 2)
    trial.report = Mock()
    trial.should_prune = Mock(side_effect=[False, True, False])  # Prune on 2nd fold

    # Should raise TrialPruned
    with pytest.raises(optuna.TrialPruned):
        objective(trial)

    # Should have called report at least once
    assert trial.report.called, "Should report intermediate values"
