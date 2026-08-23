"""Alert logger: JSON lines file + human-readable stdout output.

Two output channels:
  1. JSON lines file (machine-parseable, append-only, rotate-friendly)
  2. Human-readable stdout (operator tailing)

Log rotation is handled externally (e.g., logrotate, systemd journal).
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_PROTO_NAMES = {6: "TCP", 17: "UDP", 1: "ICMP"}


def _format_bytes(n: int | float) -> str:
    """Format byte count to human-readable string."""
    n = int(n)
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f}MB"
    elif n >= 1024:
        return f"{n / 1024:.0f}KB"
    else:
        return f"{n}B"


def format_human(
    result: dict[str, Any],
    flow_info: dict[str, Any],
    timestamp: datetime | None = None,
) -> str:
    """Format a human-readable single-line alert for stdout.

    Output format:
        [2026-05-15 10:30:01] ALERT fuzzers (83%)
        192.168.1.42:54321 -> 10.0.0.5:80  TCP  12KB up / 5KB down  1.2s
    """
    ts = timestamp or datetime.now(timezone.utc)
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

    proto = flow_info.get("protocol", 0)
    proto_str = _PROTO_NAMES.get(proto, f"P{proto}")

    src_ip = flow_info.get("src_ip", "?")
    src_port = flow_info.get("src_port", "?")
    dst_ip = flow_info.get("dst_ip", "?")
    dst_port = flow_info.get("dst_port", "?")

    sbytes = flow_info.get("src2dst_bytes", 0)
    dbytes = flow_info.get("dst2src_bytes", 0)
    dur_ms = flow_info.get("bidirectional_duration_ms", 0)

    return (
        f"[{ts_str}] ALERT {result['class_name']} "
        f"({result['confidence'] * 100:.0f}%)  "
        f"{src_ip}:{src_port} -> {dst_ip}:{dst_port}  {proto_str}  "
        f"{_format_bytes(dbytes)} up / {_format_bytes(sbytes)} down  "
        f"{dur_ms / 1000:.1f}s"
    )


def format_json(
    result: dict[str, Any],
    flow_info: dict[str, Any],
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Format a JSON-serializable alert record.

    Output keys:
        timestamp, src_ip, dst_ip, src_port, dst_port, proto,
        prediction, confidence, flow_duration_ms, src2dst_bytes, dst2src_bytes
    """
    ts = timestamp or datetime.now(timezone.utc)
    return {
        "timestamp": ts.isoformat(),
        "src_ip": str(flow_info.get("src_ip", "")),
        "dst_ip": str(flow_info.get("dst_ip", "")),
        "src_port": flow_info.get("src_port", 0),
        "dst_port": flow_info.get("dst_port", 0),
        "proto": flow_info.get("protocol", 0),
        "prediction": result["class_name"],
        "confidence": result["confidence"],
        "flow_duration_ms": flow_info.get("bidirectional_duration_ms", 0),
        "src2dst_bytes": flow_info.get("src2dst_bytes", 0),
        "dst2src_bytes": flow_info.get("dst2src_bytes", 0),
    }


class AlertLogger:
    """Writes alerts to JSON lines file and/or human-readable stdout."""

    def __init__(self, log_path: str | Path | None = None, stdout: bool = True):
        """Initialize logger.

        Args:
            log_path: Path to JSON lines output file (None to disable file logging).
            stdout: Whether to print human-readable alerts to stdout.
        """
        self.log_path = Path(log_path) if log_path else None
        self.stdout = stdout

        # Ensure log directory exists.
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, result: dict[str, Any], flow_info: dict[str, Any]) -> None:
        """Log an alert to configured outputs.

        Args:
            result: Prediction dict from InferenceEngine.predict().
            flow_info: Flow metadata dict from deploy.py's flow extraction.
        """
        ts = datetime.now(timezone.utc)

        if self.stdout:
            print(format_human(result, flow_info, ts), flush=True)

        if self.log_path:
            record = format_json(result, flow_info, ts)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
