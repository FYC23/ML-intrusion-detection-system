"""Tests for alert logger."""

import io
import json
import sys
import tempfile
from pathlib import Path

import pytest

from src.inference.logger import (
    AlertLogger,
    format_human,
    format_json,
    _format_bytes,
)


# ---- _format_bytes ----

def test_format_bytes():
    assert _format_bytes(0) == "0B"
    assert _format_bytes(500) == "500B"
    assert _format_bytes(1536) == "2KB"
    assert _format_bytes(1024 * 50) == "50KB"
    assert _format_bytes(1024 * 1024 * 3) == "3.0MB"


# ---- format_human ----

def test_format_human_contains_key_info():
    result = {"class_name": "fuzzers", "confidence": 0.831}
    flow_info = {
        "src_ip": "192.168.1.42",
        "dst_ip": "10.0.0.5",
        "src_port": 54321,
        "dst_port": 80,
        "protocol": 6,
        "src2dst_bytes": 5000,
        "dst2src_bytes": 12000,
        "bidirectional_duration_ms": 1234,
    }
    out = format_human(result, flow_info)

    assert "fuzzers" in out
    assert "83%" in out
    assert "192.168.1.42" in out
    assert "10.0.0.5" in out
    assert "54321" in out
    assert "80" in out
    assert "TCP" in out
    assert "12KB" in out      # dst2src 12KB
    assert "5KB" in out       # src2dst 5KB
    assert "1.2s" in out      # 1234ms → 1.2s


def test_format_human_unknown_protocol():
    result = {"class_name": "generic", "confidence": 0.99}
    flow_info = {
        "src_ip": "::1",
        "dst_ip": "::1",
        "src_port": 0,
        "dst_port": 0,
        "protocol": 99,
        "src2dst_bytes": 64,
        "dst2src_bytes": 64,
        "bidirectional_duration_ms": 0,
    }
    out = format_human(result, flow_info)
    assert "P99" in out


def test_format_human_missing_fields():
    result = {"class_name": "normal", "confidence": 0.5}
    flow_info = {}
    out = format_human(result, flow_info)
    # Should not crash; uses fallback values like "?"
    assert "?" in out


# ---- format_json ----

def test_format_json_has_expected_keys():
    result = {"class_name": "dos", "confidence": 0.92}
    flow_info = {
        "src_ip": "10.0.0.1",
        "dst_ip": "10.0.0.2",
        "src_port": 12345,
        "dst_port": 443,
        "protocol": 6,
        "src2dst_bytes": 100000,
        "dst2src_bytes": 200000,
        "bidirectional_duration_ms": 5678,
    }
    record = format_json(result, flow_info)

    expected = {
        "timestamp", "src_ip", "dst_ip", "src_port", "dst_port",
        "proto", "prediction", "confidence", "flow_duration_ms",
        "src2dst_bytes", "dst2src_bytes",
    }
    assert set(record.keys()) == expected
    assert record["prediction"] == "dos"
    assert record["confidence"] == 0.92
    assert record["src2dst_bytes"] == 100000


# ---- AlertLogger ----

def test_logger_stdout_only():
    result = {"class_name": "fuzzers", "confidence": 0.85}
    flow_info = {
        "src_ip": "1.1.1.1",
        "dst_ip": "2.2.2.2",
        "src_port": 111,
        "dst_port": 222,
        "protocol": 6,
        "src2dst_bytes": 100,
        "dst2src_bytes": 200,
        "bidirectional_duration_ms": 500,
    }

    logger = AlertLogger(log_path=None, stdout=True)
    captured = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = captured
    try:
        logger.log(result, flow_info)
    finally:
        sys.stdout = old_stdout

    output = captured.getvalue()
    assert "ALERT fuzzers" in output
    assert "85%" in output


def test_logger_file_only():
    result = {"class_name": "generic", "confidence": 0.75}
    flow_info = {
        "src_ip": "3.3.3.3",
        "dst_ip": "4.4.4.4",
        "src_port": 333,
        "dst_port": 444,
        "protocol": 17,
        "src2dst_bytes": 300,
        "dst2src_bytes": 400,
        "bidirectional_duration_ms": 2000,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "alerts.jsonl"
        logger = AlertLogger(log_path=str(log_path), stdout=False)

        # Capture stdout to verify nothing is printed
        captured = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured
        try:
            logger.log(result, flow_info)
        finally:
            sys.stdout = old_stdout

        assert captured.getvalue() == ""

        # Verify file was written
        assert log_path.exists()
        with open(log_path) as f:
            line = f.readline()
        record = json.loads(line)
        assert record["prediction"] == "generic"
        assert record["proto"] == 17


def test_logger_both_outputs():
    result = {"class_name": "shellcode", "confidence": 0.88}
    flow_info = {
        "src_ip": "fe80::1",
        "dst_ip": "fe80::2",
        "src_port": 22,
        "dst_port": 54321,
        "protocol": 6,
        "src2dst_bytes": 500,
        "dst2src_bytes": 1500,
        "bidirectional_duration_ms": 100,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "test.jsonl"
        logger = AlertLogger(log_path=str(log_path), stdout=True)

        captured = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured
        try:
            logger.log(result, flow_info)
            # Log again to test append
            logger.log(result, flow_info)
        finally:
            sys.stdout = old_stdout

        # Stdout should have 2 lines
        stdout_lines = captured.getvalue().strip().split("\n")
        assert len(stdout_lines) == 2

        # File should have 2 lines
        with open(log_path) as f:
            file_lines = f.readlines()
        assert len(file_lines) == 2
        for line in file_lines:
            record = json.loads(line)
            assert record["prediction"] == "shellcode"


def test_logger_creates_parent_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        log_subdir = Path(tmpdir) / "logs" / "subdir" / "alerts.jsonl"
        logger = AlertLogger(log_path=str(log_subdir), stdout=False)
        assert log_subdir.parent.exists()
