"""Integration test for hyperparameter tuning."""
import pytest
import json
import numpy as np
from pathlib import Path
import tempfile
import shutil

from src.models.tuner import run_study, save_study_results


@pytest.fixture
def temp_output_dir():
    """Create temporary directory for test outputs."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    # Cleanup
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


def test_tuner_integration_small_study(temp_output_dir):
    """Integration test: run small tuning study and verify outputs."""
    # Create small synthetic dataset
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    n_classes = 3

    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randint(0, n_classes, size=n_samples)
    categorical_indices = []

    # Run small study (5 trials)
    print("\nRunning 5-trial study on synthetic data...")
    study = run_study(
        X_train=X_train,
        y_train=y_train,
        num_classes=n_classes,
        categorical_indices=categorical_indices,
        n_trials=5,
        study_name="test_study",
        storage_path=temp_output_dir / "study.db",
    )

    # Verify study completed
    assert len(study.trials) == 5, "Should complete 5 trials"
    assert study.best_trial is not None, "Should have best trial"
    assert study.best_value > 0, "Best value should be positive (log loss)"

    # Save results (should fail with min_trials=20)
    with pytest.raises(ValueError, match="only 5 trials"):
        save_study_results(study, temp_output_dir, min_trials=20)

    # Save with lower threshold
    save_study_results(study, temp_output_dir, min_trials=5)

    # Verify artifacts created
    assert (temp_output_dir / "study.db").exists(), "study.db should exist"
    assert (temp_output_dir / "best_params.json").exists(), "best_params.json should exist"
    assert (temp_output_dir / "tuning_history.json").exists(), "tuning_history.json should exist"

    # Verify best_params.json structure
    with open(temp_output_dir / "best_params.json", "r") as f:
        best_params = json.load(f)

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
        assert param in best_params, f"best_params should contain {param}"

    # Verify tuning_history.json structure
    with open(temp_output_dir / "tuning_history.json", "r") as f:
        history = json.load(f)

    assert "best_value" in history, "History should contain best_value"
    assert "best_trial" in history, "History should contain best_trial"
    assert "n_trials" in history, "History should contain n_trials"
    assert "trials" in history, "History should contain trials list"
    assert len(history["trials"]) == 5, "History should have 5 trials"

    # Verify trial structure
    trial = history["trials"][0]
    assert "number" in trial, "Trial should have number"
    assert "value" in trial, "Trial should have value"
    assert "params" in trial, "Trial should have params"
    assert "state" in trial, "Trial should have state"

    print("Integration test passed!")


def test_tuner_resume_study(temp_output_dir):
    """Test that study can be resumed from existing database."""
    np.random.seed(42)
    X_train = np.random.randn(500, 5)
    y_train = np.random.randint(0, 3, size=500)  # Use 3 classes instead of 2

    # Run initial study
    study1 = run_study(
        X_train=X_train,
        y_train=y_train,
        num_classes=3,
        categorical_indices=[],
        n_trials=3,
        study_name="resume_test",
        storage_path=temp_output_dir / "study.db",
    )

    initial_trials = len(study1.trials)
    assert initial_trials == 3, "Should have 3 trials"

    # Resume study with more trials
    study2 = run_study(
        X_train=X_train,
        y_train=y_train,
        num_classes=3,
        categorical_indices=[],
        n_trials=2,  # Add 2 more trials
        study_name="resume_test",
        storage_path=temp_output_dir / "study.db",
    )

    # Should have 5 total trials
    assert len(study2.trials) == 5, "Should have 5 trials after resume"

    print("Resume test passed!")
