import pandas as pd

TARGET_COL = "attack_cat"

FULL_FEATURE_COLS = [
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "sload", "dload", "swin", "dwin",
    "stcpb", "dtcpb", "smean", "dmean", "trans_depth", "response_body_len",
    "sjit", "djit", "sinpkt", "dinpkt", "is_sm_ips_ports", "is_ftp_login",
    "ct_state_ttl", "ct_flw_http_mthd", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm",
]

PI_UNAVAILABLE = [
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "ct_state_ttl",
]

PI_FEATURE_COLS = [c for c in FULL_FEATURE_COLS if c not in PI_UNAVAILABLE]

# Features confirmed available via nfstream on Raspberry Pi (probe_nfstream.py, May 2026).
# Strict subset of PI_FEATURE_COLS — excludes 17 features with no known nfstream source.
NFSTREAM_FEATURE_COLS = [
    "dur", "proto", "service", "spkts", "dpkts", "sbytes", "dbytes",
    "smean", "dmean", "sjit", "djit", "sinpkt", "dinpkt",
]

CATEGORICAL_COLS = ["proto", "service", "state"]


def load_dataset(path) -> pd.DataFrame:
    """
    Load UNSW-NB15 dataset from CSV.

    Args:
        path: Path to CSV file

    Returns:
        DataFrame with normalized columns and attack_cat labels

    Raises:
        FileNotFoundError: If CSV file doesn't exist
    """
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            f"Please download UNSW-NB15 dataset and place in data/ directory.\n"
            f"See data/README.md for instructions."
        )

    df = pd.read_csv(path, low_memory=False)
    df = df.copy()  # Ensure we work with a copy
    df.columns = df.columns.str.strip().str.lower()
    df = df.assign(
        attack_cat=df["attack_cat"].str.strip().str.lower().fillna("normal")
    )
    df = df.drop_duplicates().reset_index(drop=True)  # no duplicates observed in dataset
    return df
