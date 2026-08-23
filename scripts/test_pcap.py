#!/usr/bin/env python
"""
Offline PCAP replay test for the ML-IDS inference pipeline.

Validates the full feature-extraction + inference pipeline without requiring
live traffic. Uses NFStreamer in offline (pcap) mode.

Usage:
    python scripts/test_pcap.py --pcap capture.pcap
    python scripts/test_pcap.py --pcap capture.pcap --model-dir models/nfstream --verbose

Outputs:
    - Total flows processed
    - Per-class prediction counts
    - Alerts that would fire (with confidence)
    - Feature extraction warnings (missing fields, edge cases)

No ground-truth comparison — verifies pipeline integrity only.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from inference.engine import InferenceEngine
from inference.feature_extractor import extract_features


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test ML-IDS pipeline against a PCAP file"
    )
    parser.add_argument(
        "--pcap", required=True, help="Path to pcap file"
    )
    parser.add_argument(
        "--model-dir",
        default="models/nfstream",
        help="Model artifacts directory",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Confidence threshold for alerts",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show individual alert details",
    )
    args = parser.parse_args()

    # --- Validate ---
    try:
        from nfstream import NFStreamer
    except ImportError:
        print("ERROR: nfstream not installed. Run: pip install nfstream", file=sys.stderr)
        sys.exit(1)

    pcap_path = Path(args.pcap)
    if not pcap_path.exists():
        print(f"ERROR: pcap file not found: {pcap_path}", file=sys.stderr)
        sys.exit(1)

    model_dir = Path(args.model_dir)
    engine = InferenceEngine(model_dir, threshold=args.threshold)
    print(
        f"Model loaded: {len(engine.classes)} classes, "
        f"threshold={args.threshold:.2f}"
    )

    # --- Run pipeline over pcap ---
    streamer = NFStreamer(source=str(pcap_path), statistical_analysis=True)

    total = 0
    errors = 0
    warnings = 0
    attacks = 0
    alerts = 0
    class_counts: Counter[str] = Counter()
    alert_classes: Counter[str] = Counter()

    for flow in streamer:
        total += 1

        # Feature extraction
        try:
            features = extract_features(flow)
        except Exception as exc:
            errors += 1
            if args.verbose:
                print(f"[ERROR] flow #{total}: feature extraction failed: {exc}")
            continue

        # Validate all 13 features are present
        for key in [
            "dur", "proto", "service", "spkts", "dpkts",
            "sbytes", "dbytes", "smean", "dmean",
            "sjit", "djit", "sinpkt", "dinpkt",
        ]:
            if key not in features:
                warnings += 1
                if args.verbose:
                    print(f"[WARN] flow #{total}: missing feature '{key}'")
                # Only warn once per flow
                break

        # Inference
        try:
            result = engine.predict(features)
        except Exception as exc:
            errors += 1
            if args.verbose:
                print(f"[ERROR] flow #{total}: inference failed: {exc}")
            continue

        class_counts[result["class_name"]] += 1
        if result["is_attack"]:
            attacks += 1
        if result["alert"]:
            alerts += 1
            alert_classes[result["class_name"]] += 1
            if args.verbose:
                pct = result["confidence"] * 100
                print(f"  ALERT #{total}: {result['class_name']} ({pct:.0f}%)")

        if not args.verbose and total % 1000 == 0:
            print(f"  Processed {total} flows...", flush=True)

    # --- Report ---
    print(f"\n{'='*50}")
    print("PCAP Test Results")
    print(f"{'='*50}")
    print(f"Total flows  : {total}")
    print(f"Errors       : {errors}")
    print(f"Warnings     : {warnings}")
    if total > 0:
        print(f"Attacks      : {attacks} ({attacks / total * 100:.1f}%)")
        print(f"Alerts (>{args.threshold:.0%}): {alerts} ({alerts / total * 100:.1f}%)")
    else:
        print("Attacks      : 0")
        print("Alerts       : 0")

    print("\nPrediction distribution:")
    if total > 0:
        for cls, count in class_counts.most_common():
            pct = count / total * 100
            print(f"  {cls:<20} {count:>6} ({pct:5.1f}%)")
    else:
        print("  (no flows)")

    print("\nAlert distribution (would fire at this threshold):")
    if alert_classes:
        for cls, count in alert_classes.most_common():
            print(f"  {cls:<20} {count:>6}")
    else:
        print("  (none)")

    # Fail fast if error rate is suspiciously high
    if total > 0 and errors > total * 0.1:
        print(
            f"\nFAIL: Error rate {errors / total * 100:.1f}% exceeds 10% "
            f"— check pipeline."
        )
        sys.exit(1)

    print("\nPipeline test passed.")


if __name__ == "__main__":
    main()
