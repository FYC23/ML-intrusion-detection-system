"""Map nfstream NFlow attributes to UNSW-NB15 13-feature dict.

Accepts either a dict (with nfstream field names) or an object with
attribute access (nfstream's NFlow). The output dict uses the UNSW-NB15
column names and ordering expected by the preprocessor (NFSTREAM_FEATURE_COLS).

Also provides extract_flow_info() to extract flow metadata (IPs, ports,
byte counts) from an nfstream NFlow for display and alert logging.
"""

import math
from typing import Any

# Feature names in the order expected by the NFSTREAM-trained preprocessor
FEATURE_NAMES = [
    "dur", "proto", "service", "spkts", "dpkts", "sbytes", "dbytes",
    "smean", "dmean", "sjit", "djit", "sinpkt", "dinpkt",
]


def _get(obj: Any, field: str, default: Any = 0) -> Any:
    """Retrieve field from dict or object attribute, falling back to default."""
    if isinstance(obj, dict):
        val = obj.get(field, default)
    else:
        try:
            val = getattr(obj, field)
        except AttributeError:
            return default
    return val if val is not None else default


def _safe_float(value: Any) -> float:
    """Coerce to float, replacing None/NaN with 0.0."""
    if value is None:
        return 0.0
    if isinstance(value, float) and math.isnan(value):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def extract_features(flow: Any) -> dict[str, Any]:
    """Extract 13 UNSW-NB15 features from an nfstream NFlow object or dict.

    Field mapping:
        bidirectional_duration_ms  → dur    (ms ÷ 1000 → seconds)
        protocol                   → proto  (int passthrough)
        application_name           → service (str, b"unknown" decoded → "unknown")
        src2dst_packets            → spkts
        dst2src_packets            → dpkts
        src2dst_bytes              → sbytes
        dst2src_bytes              → dbytes
        src2dst_mean_ps            → smean
        dst2src_mean_ps            → dmean
        src2dst_stddev_piat_ms     → sjit
        dst2src_stddev_piat_ms     → djit
        src2dst_mean_piat_ms       → sinpkt
        dst2src_mean_piat_ms       → dinpkt

    Edge cases handled:
        - bidirectional_duration_ms=0 → dur=0.0
        - Statistical fields None/NaN (single-packet flows) → 0.0
        - application_name as bytes (b"unknown") → decoded to "unknown"
        - Empty/missing application_name → "unknown"
    """
    # 1. dur: bidirectional_duration_ms → seconds
    dur_ms = _get(flow, "bidirectional_duration_ms", 0.0)
    dur = dur_ms / 1000.0 if dur_ms else 0.0

    # 2. proto: passthrough (IP protocol number)
    proto = _get(flow, "protocol", 0)

    # 3. service: application_name, handle bytes and edge cases
    service = _get(flow, "application_name", "unknown")
    if isinstance(service, bytes):
        service = service.decode("utf-8", errors="replace")
    if not service:
        service = "unknown"
    # nfstream returns uppercase ("HTTP", "DNS"); training data is lowercase.
    # Lowercase to improve matching against ordinal encoder's known categories.
    service = str(service).lower()

    # 4-5. packets
    spkts = _get(flow, "src2dst_packets", 0)
    dpkts = _get(flow, "dst2src_packets", 0)

    # 6-7. bytes
    sbytes = _get(flow, "src2dst_bytes", 0)
    dbytes = _get(flow, "dst2src_bytes", 0)

    # 8-13. statistical fields — may be None/NaN for single-packet flows
    smean = _safe_float(_get(flow, "src2dst_mean_ps", 0.0))
    dmean = _safe_float(_get(flow, "dst2src_mean_ps", 0.0))
    sjit = _safe_float(_get(flow, "src2dst_stddev_piat_ms", 0.0))
    djit = _safe_float(_get(flow, "dst2src_stddev_piat_ms", 0.0))
    sinpkt = _safe_float(_get(flow, "src2dst_mean_piat_ms", 0.0))
    dinpkt = _safe_float(_get(flow, "dst2src_mean_piat_ms", 0.0))

    return {
        "dur": dur,
        "proto": proto,
        "service": service,
        "spkts": spkts,
        "dpkts": dpkts,
        "sbytes": sbytes,
        "dbytes": dbytes,
        "smean": smean,
        "dmean": dmean,
        "sjit": sjit,
        "djit": djit,
        "sinpkt": sinpkt,
        "dinpkt": dinpkt,
    }


def extract_flow_info(flow: Any) -> dict[str, Any]:
    """Extract flow metadata from an nfstream NFlow for display/logging.

    Returns a dict with keys suitable for AlertLogger and the WebSocket
    flow_info payload: src_ip, dst_ip, src_port, dst_port, protocol,
    src2dst_bytes, dst2src_bytes, bidirectional_duration_ms.

    Accepts either a dict or an object with attribute access (NFlow).
    Missing fields default to safe values (empty string for IPs, 0 for ports).
    """
    return {
        "src_ip": str(_get(flow, "src_ip", "")),
        "dst_ip": str(_get(flow, "dst_ip", "")),
        "src_port": _get(flow, "src_port", 0),
        "dst_port": _get(flow, "dst_port", 0),
        "protocol": _get(flow, "protocol", 0),
        "src2dst_bytes": _get(flow, "src2dst_bytes", 0),
        "dst2src_bytes": _get(flow, "dst2src_bytes", 0),
        "bidirectional_duration_ms": _get(flow, "bidirectional_duration_ms", 0),
    }
