"""LightGBM multiclass classifier training and evaluation metrics."""

import lightgbm as lgb
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.config import RANDOM_STATE


def train_model(
    X_train,
    y_train,
    num_classes: int,
    categorical_feature: list[int] | None = None,
    hyperparams: dict | None = None,
) -> lgb.LGBMClassifier:
    """
    Train LightGBM multiclass classifier.

    Args:
        X_train: Training features
        y_train: Training labels
        num_classes: Number of classes
        categorical_feature: Indices of categorical features
        hyperparams: Optional dict of hyperparameters to override defaults

    Returns:
        Trained LGBMClassifier
    """
    # Default hyperparameters
    default_params = {
        "objective": "multiclass",
        "num_class": num_classes,
        "metric": "multi_logloss",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }

    # Merge custom hyperparams with defaults (immutable)
    params = {**default_params, **(hyperparams or {})}

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train, categorical_feature=categorical_feature)
    return model

def evaluate_model(model: lgb.LGBMClassifier, X_test, y_test) -> dict:
    """
    Evaluate model on test set.

    Args:
        model: Trained LGBMClassifier
        X_test: Test features
        y_test: Test labels

    Returns:
        Dict with accuracy, f1_macro, and classification_report
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
