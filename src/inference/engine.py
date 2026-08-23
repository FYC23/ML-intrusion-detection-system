"""Inference engine: loads model artifacts once and exposes predict().

Wraps preprocessor.transform() → model.predict_proba() → threshold gate.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class InferenceEngine:
    """Load ML-IDS model artifacts and run inference on a single flow.

    Usage:
        engine = InferenceEngine(Path("models/nfstream"), threshold=0.7)
        result = engine.predict(features_dict)
        if result["alert"]:
            print(f"ALERT: {result['class_name']} ({result['confidence']:.0%})")
    """

    def __init__(self, model_dir: str | Path, threshold: float = 0.7):
        """Load model artifacts from model_dir.

        Args:
            model_dir: Directory containing lgbm_ids.pkl, preprocessor.pkl,
                       label_classes.json.
            threshold: Confidence threshold for raising alerts (0.0–1.0).
        """
        model_dir = Path(model_dir)

        self.preprocessor = joblib.load(model_dir / "preprocessor.pkl")
        self.model = joblib.load(model_dir / "lgbm_ids.pkl")

        with open(model_dir / "label_classes.json") as f:
            self.classes: list[str] = json.load(f)

        self.threshold = threshold

        # Derive feature column ordering from the fitted preprocessor.
        self.feature_cols: list[str] = []
        for _name, _pipe, cols in self.preprocessor.transformers_:
            self.feature_cols.extend(cols)

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run inference on a single flow's feature dict.

        Args:
            features: Dict with keys matching NFSTREAM_FEATURE_COLS.

        Returns:
            dict with keys: class_id, class_name, confidence, all_probas,
            is_attack, alert.
        """
        # Build single-row DataFrame with the columns the preprocessor expects.
        df = pd.DataFrame([features])[self.feature_cols]
        X = self.preprocessor.transform(df)
        probas = self.model.predict_proba(X)[0]

        class_id = int(np.argmax(probas))
        confidence = float(probas[class_id])
        class_name = self.classes[class_id]
        is_attack = class_id != 0
        alert = is_attack and confidence > self.threshold

        return {
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "all_probas": [float(p) for p in probas],
            "is_attack": is_attack,
            "alert": alert,
        }
