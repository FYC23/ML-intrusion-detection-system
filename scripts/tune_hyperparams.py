"""
CLI script for hyperparameter tuning using Optuna.

Usage:
    python scripts/tune_hyperparams.py --n-trials 100 --output-dir models/full

Outputs:
    - {output_dir}/study.db - SQLite database with all trials
    - {output_dir}/best_params.json - Best hyperparameters found
    - {output_dir}/tuning_history.json - Trial history summary
"""
import argparse
from pathlib import Path

from src.data.loader import FULL_FEATURE_COLS
from src.models.tuner import run_study, save_study_results
from src.utils.pipeline import prepare_data


def main():
    parser = argparse.ArgumentParser(description="Tune LightGBM hyperparameters with Optuna")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Number of Optuna trials to run (default: 100)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/full",
        help="Output directory for tuning artifacts (default: models/full)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and preprocessing data...")
    X_train, _, y_train, _, _, classes, cat_indices = prepare_data(
        feature_cols=FULL_FEATURE_COLS
    )

    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Number of classes: {len(classes)}")
    print(f"Categorical feature indices: {cat_indices}")

    print(f"\nRunning Optuna study with {args.n_trials} trials...")
    print("(Multiple processes can point to same study.db for parallel execution)")

    study = run_study(
        X_train=X_train,
        y_train=y_train,
        num_classes=len(classes),
        categorical_indices=cat_indices,
        n_trials=args.n_trials,
        study_name="lgbm_full_tuning",
        storage_path=output_dir / "study.db",
    )

    print(f"\nBest trial: {study.best_trial.number}")
    print(f"Best CV loss: {study.best_value:.4f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    print(f"\nSaving results to {output_dir}/...")
    save_study_results(study, output_dir, min_trials=20)

    print("\nDone! Next steps:")
    print(f"  1. Review best_params.json in {output_dir}/")
    print(
        "  2. Run: python scripts/train.py "
        f"--output-dir {output_dir}_tuned --hyperparams {output_dir / 'best_params.json'}"
    )


if __name__ == "__main__":
    main()
