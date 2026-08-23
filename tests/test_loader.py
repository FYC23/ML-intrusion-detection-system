import pytest
import pandas as pd
from src.data.loader import load_dataset, FULL_FEATURE_COLS, PI_UNAVAILABLE, TARGET_COL
from conftest import DATA_DIR

TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"

def test_load_returns_dataframe():
    df = load_dataset(TRAIN_PATH)
    assert isinstance(df, pd.DataFrame)

def test_load_has_full_feature_columns():
    df = load_dataset(TRAIN_PATH)
    for col in FULL_FEATURE_COLS:
        assert col in df.columns, f"Missing column: {col}"

def test_pi_unavailable_subset_of_full():
    assert all(c in FULL_FEATURE_COLS for c in PI_UNAVAILABLE)

def test_load_no_duplicate_rows():
    df = load_dataset(TRAIN_PATH)
    assert not df.duplicated().any()

def test_attack_cat_normalized():
    df = load_dataset(TRAIN_PATH)
    assert not df["attack_cat"].str.strip().ne(df["attack_cat"]).any()

def test_attack_cat_no_nulls():
    df = load_dataset(TRAIN_PATH)
    assert not df["attack_cat"].isnull().any()
