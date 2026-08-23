"""Tests for inference engine."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.inference.engine import InferenceEngine

# Re-use the trained nfstream model for integration tests.
MODEL_DIR = Path(__file__).parent.parent / "models" / "nfstream"


def _make_basic_features():
    """Return a plausible normal-traffic feature vector."""
    return {
        "dur": 0.5,
        "proto": 6,
        "service": "http",
        "spkts": 5,
        "dpkts": 5,
        "sbytes": 500,
        "dbytes": 5000,
        "smean": 100.0,
        "dmean": 1000.0,
        "sjit": 1.0,
        "djit": 2.0,
        "sinpkt": 10.0,
        "dinpkt": 15.0,
    }


@pytest.fixture(scope="module")
def engine():
    """Load the nfstream model once for all tests."""
    if not MODEL_DIR.exists():
        pytest.skip("nfstream model artifacts not found")
    return InferenceEngine(MODEL_DIR, threshold=0.7)


# ---- Loading ----

def test_engine_loads_without_error(engine):
    assert engine.classes is not None
    assert len(engine.classes) == 10
    assert engine.classes[0] == "normal"
    assert engine.threshold == 0.7
    assert len(engine.feature_cols) == 13


def test_engine_feature_cols_match_nfstream_order(engine):
    """Feature columns match ColumnTransformer order (numerics first, then categoricals)."""
    # ColumnTransformer stacks [numerics, categoricals], so 'proto','service' come last.
    assert engine.feature_cols[0] == "dur"
    assert "proto" in engine.feature_cols
    assert "service" in engine.feature_cols
    # Categoricals appear after all numerics
    num_count = engine.feature_cols.index("proto")
    assert num_count == 11  # 11 numeric features before first categorical


# ---- Prediction ----

def test_predict_return_keys(engine):
    result = engine.predict(_make_basic_features())
    expected_keys = {"class_id", "class_name", "confidence",
                     "all_probas", "is_attack", "alert"}
    assert set(result.keys()) == expected_keys


def test_predict_class_id_is_int(engine):
    result = engine.predict(_make_basic_features())
    assert isinstance(result["class_id"], int)
    assert 0 <= result["class_id"] < len(engine.classes)


def test_predict_confidence_range(engine):
    result = engine.predict(_make_basic_features())
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_all_probas_sum_to_one(engine):
    result = engine.predict(_make_basic_features())
    probas = result["all_probas"]
    assert len(probas) == len(engine.classes)
    assert np.isclose(sum(probas), 1.0, atol=1e-5)


def test_is_attack_matches_class_id(engine):
    """is_attack should be True iff class_id != 0 (normal)."""
    result = engine.predict(_make_basic_features())
    assert result["is_attack"] == (result["class_id"] != 0)


# ---- Threshold behavior ----

def test_threshold_zero_always_alerts_on_attack(engine):
    """With threshold=0, any attack prediction should alert."""
    alt = InferenceEngine(MODEL_DIR, threshold=0.0)
    result = alt.predict(_make_basic_features())
    assert result["alert"] == result["is_attack"]


def test_threshold_one_never_alerts(engine):
    """With threshold=1.0, no alert should fire (confidence can't exceed 1)."""
    alt = InferenceEngine(MODEL_DIR, threshold=1.0)
    result = alt.predict(_make_basic_features())
    assert result["alert"] is False


def test_alert_respects_threshold():
    """alert is True only when is_attack AND confidence > threshold."""
    alt = InferenceEngine(MODEL_DIR, threshold=0.0)
    result = alt.predict(_make_basic_features())
    # With threshold=0, alert == is_attack
    assert result["alert"] == result["is_attack"]

    # With threshold=0.999, nearly never alert
    alt_strict = InferenceEngine(MODEL_DIR, threshold=0.999)
    result_strict = alt_strict.predict(_make_basic_features())
    assert result_strict["alert"] is False or not result_strict["is_attack"]


# ---- Error handling ----

def test_missing_feature_raises():
    """Missing a required feature column should raise."""
    if not MODEL_DIR.exists():
        pytest.skip("nfstream model artifacts not found")
    engine = InferenceEngine(MODEL_DIR)

    bad_features = {"dur": 0.5, "proto": 6}  # only 2 of 13
    with pytest.raises(Exception):
        engine.predict(bad_features)


# ---- Reproducibility ----

def test_predict_is_deterministic(engine):
    """Same features should produce same result."""
    features = _make_basic_features()
    r1 = engine.predict(features)
    r2 = engine.predict(features)
    assert r1["class_id"] == r2["class_id"]
    assert r1["confidence"] == r2["confidence"]
