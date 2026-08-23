"""
Train LightGBM IDS model with optional hyperparameter tuning.

Usage:
    # Train with default hyperparameters
    python scripts/train.py --output-dir models/full

    # Train with tuned hyperparameters
    python scripts/train.py --output-dir models/full_tuned --hyperparams models/full/best_params.json

Outputs: lgbm_ids.pkl, preprocessor.pkl, label_classes.json, metrics.json, hyperparams.json
"""
import argparse
import json
import joblib
from pathlib import Path

from src.models.trainer import train_model, evaluate_model
from src.utils.pipeline import prepare_data


def load_hyperparams(path: Path) -> dict:
    """Load hyperparameters from JSON file."""
    try:
        with open(path, "r") as f:
            params = json.load(f)
        print(f"Loaded hyperparameters from {path}")
        print("Hyperparameters:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        return params
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Hyperparameter file not found: {path}\n"
            f"Run tune_hyperparams.py first or omit --hyperparams flag for defaults"
        )
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM IDS model")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/full",
        help="Output directory for model artifacts (default: models/full)",
    )
    parser.add_argument(
        "--hyperparams",
        type=str,
        default=None,
        help="Path to hyperparameters JSON file (default: use LightGBM defaults)",
    )
    parser.add_argument(
        "--feature-cols",
        type=str,
        default="full",
        choices=["full", "pi", "nfstream"],
        help="Feature set: 'full' (38), 'pi' (30), 'nfstream' (13 actually available on Pi)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load hyperparameters if provided
    hyperparams = None
    if args.hyperparams:
        hyperparams = load_hyperparams(Path(args.hyperparams))

    # Select feature set
    if args.feature_cols == "full":
        from src.data.loader import FULL_FEATURE_COLS as feature_cols
    elif args.feature_cols == "nfstream":
        from src.data.loader import NFSTREAM_FEATURE_COLS as feature_cols
    else:
        from src.data.loader import PI_FEATURE_COLS as feature_cols

    print(f"\nLoading and preprocessing data ({len(feature_cols)} features)...")
    X_train, X_test, y_train, y_test, preprocessor, classes, cat_indices = prepare_data(
        feature_cols=feature_cols
    )

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Number of classes: {len(classes)}")

    mode = "tuned hyperparameters" if hyperparams else "default hyperparameters"
    print(f"\nTraining model with {mode}...")
    model = train_model(
        X_train=X_train,
        y_train=y_train,
        num_classes=len(classes),
        categorical_feature=cat_indices,
        hyperparams=hyperparams,
    )

    print("Evaluating on test set...")
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Macro: {metrics['f1_macro']:.4f}")

    print(f"\nSaving artifacts to {output_dir}/...")
    joblib.dump(model, output_dir / "lgbm_ids.pkl")
    joblib.dump(preprocessor, output_dir / "preprocessor.pkl")

    with open(output_dir / "label_classes.json", "w") as f:
        json.dump(classes, f)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "per_class": metrics["classification_report"],
            },
            f,
            indent=2,
        )

    # Save hyperparameters used (either loaded or defaults)
    saved_params = hyperparams if hyperparams else model.get_params()
    with open(output_dir / "hyperparams.json", "w") as f:
        json.dump(saved_params, f, indent=2)

    print(f"\nDone! Artifacts saved to {output_dir}/")


if __name__ == "__main__":
    main()
