#!/usr/bin/env python
"""
Pre-compute per-class feature statistics from UNSW-NB15 training data.

Generates a JSON file used by FlowGenerator to create realistic synthetic flows.
Samples from training data, computes per-class mean/std for numeric features,
and frequency distributions for categorical features.

Usage:
    uv run python scripts/build_simulator_prototypes.py
    uv run python scripts/build_simulator_prototypes.py --output models/nfstream/simulator_prototypes.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import NFSTREAM_FEATURE_COLS, CATEGORICAL_COLS, TARGET_COL, load_dataset
from src.data.preprocessor import LABEL_CLASSES
from src.config import DATA_DIR

# Only use classes with sufficient training samples for reliable demo generation.
# Excludes: analysis(2), backdoor(3), shellcode(8), worms(9) — low support.
SIMULATOR_CLASSES = ["normal", "fuzzers", "dos", "exploits", "generic", "reconnaissance"]

# Numeric features (exclude categorical columns)
NUMERIC_COLS = [c for c in NFSTREAM_FEATURE_COLS if c not in CATEGORICAL_COLS]
# Categoricals actually present in NFSTREAM feature set (proto, service — state is absent)
SIM_CATEGORICAL_COLS = [c for c in CATEGORICAL_COLS if c in NFSTREAM_FEATURE_COLS]


def compute_numeric_stats(df: pd.DataFrame, class_name: str) -> dict:
    """Compute per-feature mean and std for a single class."""
    class_df = df[df[TARGET_COL] == class_name]
    if len(class_df) == 0:
        return {}
    stats = {}
    for col in NUMERIC_COLS:
        vals = class_df[col].dropna().astype(float)
        if len(vals) == 0:
            stats[col] = {"mean": 0.0, "std": 0.0}
        else:
            stats[col] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)) if len(vals) > 1 else 0.0,
            }
    return stats


def compute_categorical_freq(df: pd.DataFrame, class_name: str) -> dict:
    """Compute frequency distribution for categorical features."""
    class_df = df[df[TARGET_COL] == class_name]
    if len(class_df) == 0:
        return {}
    freq = {}
    for col in SIM_CATEGORICAL_COLS:
        col_vals = class_df[col].dropna()
        # Convert to string for JSON keys (proto is int, service is str)
        counts = Counter(col_vals.astype(str))
        total = len(col_vals) if len(col_vals) > 0 else 1
        freq[col] = {k: v / total for k, v in counts.most_common()}
    return freq


def extract_archetypes(df: pd.DataFrame, class_name: str, n: int = 200) -> list[dict]:
    """Extract N random sample rows as archetype vectors."""
    class_df = df[df[TARGET_COL] == class_name]
    if len(class_df) == 0:
        return []
    sample_n = min(n, len(class_df))
    sampled = class_df.sample(n=sample_n, random_state=42)
    archetypes = []
    for _, row in sampled.iterrows():
        archetype = {}
        for col in NFSTREAM_FEATURE_COLS:
            val = row[col]
            # Convert numpy types to native Python
            if isinstance(val, (np.integer,)):
                val = int(val)
            elif isinstance(val, (np.floating,)):
                val = float(val)
            elif isinstance(val, (np.bool_,)):
                val = bool(val)
            elif pd.isna(val):
                val = 0 if col in NUMERIC_COLS else "unknown"
            archetype[col] = val
        archetypes.append(archetype)
    return archetypes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build simulator prototype statistics from UNSW-NB15 training data."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/nfstream/simulator_prototypes.json",
        help="Output JSON path (default: models/nfstream/simulator_prototypes.json)",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load training data
    train_path = DATA_DIR / "UNSW_NB15_training-set.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_path}\n"
            f"Download UNSW-NB15 dataset into data/ first."
        )

    print(f"Loading training data from {train_path} ...")
    df = load_dataset(train_path)

    # Filter to only classes we support in the simulator
    df = df[df[TARGET_COL].isin(SIMULATOR_CLASSES)]
    print(f"Filtered to {len(df):,} rows across {len(SIMULATOR_CLASSES)} classes.")

    # Build per-class statistics
    numeric_stats = {}
    categorical_freq = {}
    archetypes = {}

    for cls in SIMULATOR_CLASSES:
        print(f"  Processing '{cls}' ...")
        numeric_stats[cls] = compute_numeric_stats(df, cls)
        categorical_freq[cls] = compute_categorical_freq(df, cls)
        archetypes[cls] = extract_archetypes(df, cls)
        n_rows = len(archetypes[cls])
        print(f"    {n_rows} archetypes, {len(numeric_stats[cls])} numeric stats, "
              f"{len(categorical_freq[cls])} categorical dists")

    # Build output
    output = {
        "classes": SIMULATOR_CLASSES,
        "feature_cols": NFSTREAM_FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": SIM_CATEGORICAL_COLS,
        "numeric_stats": numeric_stats,
        "categorical_freq": categorical_freq,
        "archetypes": archetypes,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    file_size = output_path.stat().st_size
    print(f"\nSaved {file_size:,} bytes to {output_path}")
    print(f"Classes: {SIMULATOR_CLASSES}")
    print(f"Features: {len(NFSTREAM_FEATURE_COLS)} total "
          f"({len(NUMERIC_COLS)} numeric + {len(SIM_CATEGORICAL_COLS)} categorical)")


if __name__ == "__main__":
    main()
