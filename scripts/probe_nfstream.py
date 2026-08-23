"""
Probe nfstream on a live interface and report which PI_FEATURE_COLS are
reconstructable from actual nfstream output vs require placeholder defaults.

Usage:
    uv run python scripts/probe_nfstream.py --iface eth0 --n-flows 50
    uv run python scripts/probe_nfstream.py --iface eth0 --output probe_results.json
    uv run python scripts/probe_nfstream.py --dry-run   # uses known nfstream field list
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.loader import CATEGORICAL_COLS, PI_FEATURE_COLS

# nfstream field → UNSW-NB15 column name (None = no UNSW mapping)
# Requires NFStreamer(statistical_analysis=True) for jitter/piat fields.
NFSTREAM_TO_UNSW: dict[str, str | None] = {
    "bidirectional_duration_ms": "dur",       # ms → seconds (÷1000)
    "protocol": "proto",                       # int → proto name
    "application_name": "service",            # best proxy
    "src2dst_packets": "spkts",
    "dst2src_packets": "dpkts",
    "src2dst_bytes": "sbytes",
    "dst2src_bytes": "dbytes",
    "src2dst_mean_ps": "smean",
    "dst2src_mean_ps": "dmean",
    "src2dst_mean_piat_ms": "sinpkt",         # inter-packet time src→dst
    "dst2src_mean_piat_ms": "dinpkt",
    "src2dst_stddev_piat_ms": "sjit",
    "dst2src_stddev_piat_ms": "djit",
    # fields with no direct UNSW mapping
    "id": None,
    "expiration_id": None,
    "src_ip": None,
    "src_mac": None,
    "src_oui": None,
    "src_port": None,
    "dst_ip": None,
    "dst_mac": None,
    "dst_oui": None,
    "dst_port": None,
    "ip_version": None,
    "vlan_id": None,
    "tunnel_id": None,
    "bidirectional_first_seen_ms": None,
    "bidirectional_last_seen_ms": None,
    "bidirectional_bytes": None,
    "bidirectional_packets": None,
    "bidirectional_min_ps": None,
    "bidirectional_max_ps": None,
    "bidirectional_mean_ps": None,
    "bidirectional_stddev_ps": None,
    "bidirectional_min_piat_ms": None,
    "bidirectional_max_piat_ms": None,
    "bidirectional_mean_piat_ms": None,
    "bidirectional_stddev_piat_ms": None,
    "src2dst_first_seen_ms": None,
    "src2dst_last_seen_ms": None,
    "src2dst_min_ps": None,
    "src2dst_max_ps": None,
    "src2dst_stddev_ps": None,
    "src2dst_min_piat_ms": None,
    "src2dst_max_piat_ms": None,
    "dst2src_first_seen_ms": None,
    "dst2src_last_seen_ms": None,
    "dst2src_min_ps": None,
    "dst2src_max_ps": None,
    "dst2src_stddev_ps": None,
    "dst2src_min_piat_ms": None,
    "dst2src_max_piat_ms": None,
    "src2dst_syn_packets": None,
    "dst2src_syn_packets": None,
    "src2dst_fin_packets": None,
    "dst2src_fin_packets": None,
    "src2dst_rst_packets": None,
    "dst2src_rst_packets": None,
    "src2dst_psh_packets": None,
    "dst2src_psh_packets": None,
    "src2dst_ack_packets": None,
    "dst2src_ack_packets": None,
    "src2dst_urg_packets": None,
    "dst2src_urg_packets": None,
    "src2dst_cwr_packets": None,
    "dst2src_cwr_packets": None,
}

# Reverse index: UNSW col → list of nfstream source fields
_UNSW_SOURCES: dict[str, list[str]] = {}
for _nf_field, _unsw_col in NFSTREAM_TO_UNSW.items():
    if _unsw_col is not None:
        _UNSW_SOURCES.setdefault(_unsw_col, []).append(_nf_field)


def capture_flows(iface: str, n_flows: int) -> pd.DataFrame:
    try:
        from nfstream import NFStreamer
    except ImportError:
        print("ERROR: nfstream not installed. Run: pip install nfstream", file=sys.stderr)
        sys.exit(1)

    streamer = NFStreamer(source=iface, statistical_analysis=True)
    rows: list[dict[str, Any]] = []
    for flow in streamer:
        # NFStream's Python API differs across builds; some expose to_namedtuple(),
        # others only expose public attributes on NFlow objects.
        row: dict[str, Any] = {}
        for field in dir(flow):
            if field.startswith("_"):
                continue
            try:
                row[field] = getattr(flow, field)
            except AttributeError:
                # Some builds advertise optional attributes that are not
                # materialized on every flow instance.
                continue
        rows.append(row)
        if len(rows) >= n_flows:
            break

    if not rows:
        print(f"WARNING: No flows captured on {iface}", file=sys.stderr)
        return pd.DataFrame()

    return pd.DataFrame(rows)


def analyze_coverage(nfstream_cols: set[str]) -> dict[str, Any]:
    """
    For each PI_FEATURE_COL, check whether at least one nfstream source field
    is present in the actual captured columns. Derivability is dynamic, not
    hardcoded — if nfstream doesn't emit a field on this interface/version,
    the feature is marked needs_default.
    """
    coverage: dict[str, dict[str, Any]] = {}
    for feat in PI_FEATURE_COLS:
        sources_known = _UNSW_SOURCES.get(feat, [])
        sources_present = [s for s in sources_known if s in nfstream_cols]
        if sources_present:
            coverage[feat] = {"status": "derivable", "nfstream_sources": sources_present}
        else:
            coverage[feat] = {
                "status": "needs_default",
                "nfstream_sources": [],
                "known_sources_missing": sources_known,
            }

    return {
        "nfstream_fields_available": sorted(nfstream_cols),
        "pi_feature_coverage": coverage,
        "summary": {
            "derivable": sorted(f for f, v in coverage.items() if v["status"] == "derivable"),
            "needs_default": sorted(f for f, v in coverage.items() if v["status"] == "needs_default"),
        },
    }


def print_report(results: dict[str, Any], n_flows: int) -> None:
    summary = results["summary"]
    n_pi = len(PI_FEATURE_COLS)
    print(f"\n=== nfstream Feature Coverage Report ===")
    print(f"Flows captured    : {n_flows}")
    print(f"nfstream fields   : {len(results['nfstream_fields_available'])}")
    print(f"PI features total : {n_pi}")
    print()

    print(f"DERIVABLE ({len(summary['derivable'])}/{n_pi}):")
    for f in summary["derivable"]:
        src = results["pi_feature_coverage"][f]["nfstream_sources"]
        print(f"  + {f:<30} <- {src[0]}")

    print()
    print(f"NEEDS DEFAULT ({len(summary['needs_default'])}/{n_pi}):")
    for f in summary["needs_default"]:
        missing = results["pi_feature_coverage"][f].get("known_sources_missing", [])
        note = f"  (known source: {missing[0]})" if missing else "  (no known nfstream source)"
        print(f"  ~ {f:<30}{note}")

    print()
    print(f"Categorical cols  : {CATEGORICAL_COLS}")
    print(f"nfstream fields available:")
    for col in results["nfstream_fields_available"]:
        print(f"  {col}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe nfstream feature availability for Phase B")
    parser.add_argument("--iface", default="eth0", help="Network interface to capture on")
    parser.add_argument("--n-flows", type=int, default=50, help="Number of flows to capture")
    parser.add_argument("--output", type=Path, default=None, help="Save JSON results to file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip live capture; use known nfstream statistical_analysis field list",
    )
    args = parser.parse_args()

    if args.dry_run:
        nfstream_cols = set(NFSTREAM_TO_UNSW.keys())
        n_flows = 0
        print("DRY RUN: using known nfstream field list (no live capture)")
    else:
        print(f"Capturing {args.n_flows} flows on {args.iface} ...")
        df = capture_flows(args.iface, args.n_flows)
        nfstream_cols = set(df.columns)
        n_flows = len(df)

    results = analyze_coverage(nfstream_cols)
    print_report(results, n_flows)

    if args.output:
        args.output.write_text(json.dumps(results, indent=2))
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
