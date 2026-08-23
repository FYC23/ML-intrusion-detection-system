import numpy as np
from src.models.trainer import train_model, evaluate_model

def test_train_returns_model():
    X = np.random.rand(200, 10)
    y = np.random.randint(0, 3, 200)
    model = train_model(X, y, num_classes=3)
    assert hasattr(model, "predict")

def test_evaluate_returns_dict():
    X = np.random.rand(200, 10)
    y = np.random.randint(0, 3, 200)
    model = train_model(X, y, num_classes=3)
    metrics = evaluate_model(model, X, y)
    assert "accuracy" in metrics
    assert "f1_macro" in metrics
    assert "classification_report" in metrics
