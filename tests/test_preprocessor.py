import numpy as np
import pandas as pd
import pytest
from src.data.loader import load_dataset, FULL_FEATURE_COLS, TARGET_COL
from src.data.preprocessor import build_preprocessor, encode_labels, LABEL_CLASSES
from conftest import DATA_DIR

TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"

@pytest.fixture(scope="module")
def raw_df():
    return load_dataset(TRAIN_PATH)

def test_preprocessor_transforms_without_error(raw_df):
    pre = build_preprocessor(FULL_FEATURE_COLS)
    X_t = pre.fit_transform(raw_df[FULL_FEATURE_COLS])
    assert X_t.shape[0] == len(raw_df)

def test_no_nan_after_transform(raw_df):
    pre = build_preprocessor(FULL_FEATURE_COLS)
    X_t = pre.fit_transform(raw_df[FULL_FEATURE_COLS])
    assert not np.isnan(X_t).any()

def test_encode_labels_returns_integers(raw_df):
    y, classes = encode_labels(raw_df[TARGET_COL])
    assert y.dtype in [np.int32, np.int64]
    assert len(classes) >= 2

def test_encode_labels_raises_on_unknown():
    with pytest.raises(ValueError, match="Unknown attack categories"):
        encode_labels(pd.Series(["normal", "dos", "UNKNOWN_ATTACK"]))

def test_label_classes_contains_normal():
    assert "normal" in LABEL_CLASSES
