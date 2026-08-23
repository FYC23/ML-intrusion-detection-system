#!/usr/bin/env python
"""
Real-time IDS daemon using nfstream flow capture + LightGBM inference.

Usage:
    python scripts/deploy.py --iface wlan0 --model-dir models/nfstream
    python scripts/deploy.py --iface wlan0 --log-file /var/log/ml-ids/alerts.jsonl
    python scripts/deploy.py --iface wlan0 --threshold 0.85 --stats-interval 500

Configurable via CLI:
    --iface          Network interface to monitor (default: wlan0)
    --model-dir      Model artifacts directory (default: models/nfstream)
    --log-file       JSON lines alert log path (default: alerts.jsonl)
    --threshold      Confidence threshold for alerts (default: 0.7)
    --no-stdout      Suppress human-readable stdout output
    --stats-interval Print summary stats every N flows (0 to disable)

Graceful shutdown on SIGINT/SIGTERM.
"""
import argparse
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

# Make src/ importable when run as a script.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from inference.engine import InferenceEngine
from inference.feature_extractor import extract_features, extract_flow_info
from inference.logger import AlertLogger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ML-IDS real-time intrusion detection daemon"
    )
    parser.add_argument(
        "--iface", default="wlan0", help="Network interface to monitor"
    )
    parser.add_argument(
        "--model-dir",
        default="models/nfstream",
        help="Model artifacts directory",
    )
    parser.add_argument(
        "--log-file",
        default="alerts.jsonl",
        help="JSON lines alert log path",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Confidence threshold for alerts (0.0-1.0)",
    )
    parser.add_argument(
        "--no-stdout",
        action="store_true",
        help="Suppress human-readable stdout output",
    )
    parser.add_argument(
        "--stats-interval",
        type=int,
        default=1000,
        help="Print summary stats every N flows (0 to disable)",
    )
    args = parser.parse_args()

    # --- Validate inputs ---
    try:
        from nfstream import NFStreamer
    except ImportError:
        print(
            "ERROR: nfstream not installed. Run: pip install nfstream",
            file=sys.stderr,
        )
        sys.exit(1)

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        print(f"ERROR: model directory not found: {model_dir}", file=sys.stderr)
        sys.exit(1)

    for required in ["lgbm_ids.pkl", "preprocessor.pkl", "label_classes.json"]:
        if not (model_dir / required).exists():
            print(
                f"ERROR: missing {required} in {model_dir}", file=sys.stderr
            )
            sys.exit(1)

    # --- Load model ---
    print(f"Loading model from {model_dir} ...")
    engine = InferenceEngine(model_dir, threshold=args.threshold)
    print(
        f"Model loaded. {len(engine.classes)} classes, "
        f"threshold={args.threshold:.2f}, features={len(engine.feature_cols)}"
    )

    logger = AlertLogger(log_path=args.log_file, stdout=not args.no_stdout)
    if args.log_file:
        print(f"Logging alerts to {args.log_file}")

    # --- Start capture ---
    print(f"Starting flow capture on {args.iface} ...")

    # Disable nfstream's internal signal handlers to avoid duplicate messages.
    # nfstream registers its own SIGINT/SIGTERM handlers which print and then
    # call the previous handler, causing duplicate output.  Ignore signals
    # during NFStreamer init so it can't hook them, then install ours after.
    prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
    prev_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    streamer = NFStreamer(source=args.iface, statistical_analysis=True)

    flow_count = 0
    attack_count = 0
    alert_count = 0
    error_count = 0
    start_time = time.time()
    running = True

    def shutdown(signum: int, frame: Any) -> None:
        nonlocal running
        sig_name = signal.Signals(signum).name
        print(f"\nReceived {sig_name}. Exiting...", flush=True)
        running = False

    # Restore our own handlers (overwriting anything nfstream installed).
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    # Also restore previous handlers so they fire if we can't shut down.
    if prev_int not in (signal.SIG_DFL, signal.SIG_IGN, None):
        signal.signal(signal.SIGINT, prev_int)  # won't fire; overwritten above
    if prev_term not in (signal.SIG_DFL, signal.SIG_IGN, None):
        signal.signal(signal.SIGTERM, prev_term)

    try:
        for flow in streamer:
            if not running:
                break

            # Feature extraction
            try:
                features = extract_features(flow)
                flow_info = extract_flow_info(flow)
            except Exception as exc:
                error_count += 1
                if error_count <= 5:
                    print(
                        f"WARNING: feature extraction failed: {exc}",
                        file=sys.stderr,
                    )
                continue

            # Inference
            try:
                result = engine.predict(features)
            except Exception as exc:
                error_count += 1
                if error_count <= 5:
                    print(
                        f"WARNING: inference failed: {exc}", file=sys.stderr
                    )
                continue

            flow_count += 1
            if result["is_attack"]:
                attack_count += 1
            if result["alert"]:
                alert_count += 1
                logger.log(result, flow_info)

            # Periodic stats
            if args.stats_interval and flow_count % args.stats_interval == 0:
                elapsed = time.time() - start_time
                rate = flow_count / elapsed if elapsed > 0 else 0
                print(
                    f"[STATS] {flow_count} flows ({rate:.1f}/s), "
                    f"{attack_count} attacks, {alert_count} alerts",
                    flush=True,
                )

    finally:
        # Delete streamer before it gets GC'd — nfstream's C thread can hang
        # during __del__.  Setting it to None avoids the deadlock.
        del streamer

        elapsed = time.time() - start_time
        rate = flow_count / elapsed if elapsed > 0 else 0
        print(
            f"Done. {flow_count} flows in {elapsed:.0f}s "
            f"({rate:.1f}/s), {attack_count} attacks, "
            f"{alert_count} alerts, {error_count} errors"
        )
        sys.stdout.flush()

    # Belt and suspenders: force-exit to dodge any lingering nfstream threads.
    os._exit(0)


if __name__ == "__main__":
    main()
