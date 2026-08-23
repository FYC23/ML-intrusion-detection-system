"""
Optuna-based hyperparameter tuning for LightGBM classifier.

Provides objective function and utilities for Bayesian optimization
of LightGBM hyperparameters using stratified cross-validation.
"""
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

from src.config import RANDOM_STATE


def create_objective(
    X_train: NDArray[Any],
    y_train: NDArray[Any],
    num_classes: int,
    categorical_indices: list[int],
    n_folds: int = 5,
):
    """
    Create Optuna objective function for LightGBM hyperparameter tuning.

    Args:
        X_train: Training features (preprocessed)
        y_train: Training labels (encoded)
        num_classes: Number of classes
        categorical_indices: Indices of categorical features
        n_folds: Number of CV folds (default: 5)

    Returns:
        Objective function for Optuna study
    """

    def objective(trial: optuna.Trial) -> float:
        """Optuna objective: minimize multi_logloss via stratified CV."""
        # Suggest hyperparameters
        params = {
            "objective": "multiclass",
            "num_class": num_classes,
            "metric": "multi_logloss",
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }

        # Stratified K-fold cross-validation
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_fold_train = X_train[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val = X_train[val_idx]
            y_fold_val = y_train[val_idx]

            # Train with early stopping
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_fold_train,
                y_fold_train,
                categorical_feature=categorical_indices,
                eval_set=[(X_fold_val, y_fold_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )

            # Predict probabilities and compute log loss
            y_pred_proba = model.predict_proba(X_fold_val)
            fold_loss = log_loss(y_fold_val, y_pred_proba)
            cv_scores.append(fold_loss)

            # Report intermediate value for pruning
            trial.report(fold_loss, fold_idx)

            # Prune if trial not promising
            if trial.should_prune():
                raise optuna.TrialPruned()

        # Return mean CV loss
        return float(np.mean(cv_scores))

    return objective


def run_study(
    X_train: NDArray[Any],
    y_train: NDArray[Any],
    num_classes: int,
    categorical_indices: list[int],
    n_trials: int = 100,
    study_name: str = "lgbm_full_tuning",
    storage_path: Path | None = None,
) -> optuna.Study:
    """
    Run Optuna hyperparameter tuning study.

    Args:
        X_train: Training features
        y_train: Training labels
        num_classes: Number of classes
        categorical_indices: Indices of categorical features
        n_trials: Number of trials to run
        study_name: Name for study (enables resume)
        storage_path: Path to SQLite database (default: study.db in cwd)

    Returns:
        Completed Optuna study
    """
    if storage_path is None:
        storage_path = Path("study.db")

    storage = f"sqlite:///{storage_path}"

    # Create or load study
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=10,
            n_warmup_steps=5,
            interval_steps=1,
        ),
    )

    # Create objective function
    objective = create_objective(
        X_train=X_train,
        y_train=y_train,
        num_classes=num_classes,
        categorical_indices=categorical_indices,
        n_folds=5,
    )

    # Run optimization
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study


def save_study_results(
    study: optuna.Study,
    output_dir: Path,
    min_trials: int = 20,
) -> None:
    """
    Save study results to output directory.

    Args:
        study: Completed Optuna study
        output_dir: Directory to save results
        min_trials: Minimum trials required before saving best params

    Raises:
        ValueError: If study has insufficient trials
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check sufficient trials
    n_trials = len(study.trials)
    if n_trials < min_trials:
        raise ValueError(
            f"Study has only {n_trials} trials, need at least {min_trials} "
            f"for reliable results. Run more trials before saving."
        )

    # Save best parameters
    best_params = study.best_params
    with open(output_dir / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    # Save tuning history
    history = {
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "n_trials": n_trials,
        "trials": [
            {
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "state": trial.state.name,
            }
            for trial in study.trials
        ],
    }
    with open(output_dir / "tuning_history.json", "w") as f:
        json.dump(history, f, indent=2)
