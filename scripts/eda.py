# scripts/eda.py
"""Run: python scripts/eda.py"""
import pandas as pd

from src.config import DATA_DIR

TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_PATH = DATA_DIR / "UNSW_NB15_testing-set.csv"

def main():
    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    test  = pd.read_csv(TEST_PATH,  low_memory=False)
    for df in (train, test):
        df.columns = df.columns.str.strip().str.lower()
        df["attack_cat"] = df["attack_cat"].str.strip().str.lower().fillna("normal")

    print("=== Train class distribution ===")
    print(train["attack_cat"].value_counts())
    print("\n=== Test class distribution ===")
    print(test["attack_cat"].value_counts())
    print("\n=== Missing values (train) ===")
    missing = train.isnull().sum()
    print(missing[missing > 0])
    print("\n=== dur stats (seconds) ===")
    print(train["dur"].describe())
    for col in ["proto", "service", "state"]:
        print(f"{col}: {train[col].nunique()} unique values")

if __name__ == "__main__":
    main()
