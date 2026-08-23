"""Tests for feature_extractor.py"""

import math

import pytest

from src.inference.feature_extractor import FEATURE_NAMES, extract_features


class MockFlow:
    """Mock nfstream NFlow with configurable attributes."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


# ---- Normal flow ----

def test_extract_all_features():
    flow = MockFlow(
        bidirectional_duration_ms=1234.0,
        protocol=6,
        application_name="HTTP",
        src2dst_packets=10,
        dst2src_packets=15,
        src2dst_bytes=5000,
        dst2src_bytes=12000,
        src2dst_mean_ps=500.0,
        dst2src_mean_ps=800.0,
        src2dst_stddev_piat_ms=12.5,
        dst2src_stddev_piat_ms=25.0,
        src2dst_mean_piat_ms=100.0,
        dst2src_mean_piat_ms=200.0,
    )
    features = extract_features(flow)

    assert features["dur"] == 1.234
    assert features["proto"] == 6
    assert features["service"] == "http"
    assert features["spkts"] == 10
    assert features["dpkts"] == 15
    assert features["sbytes"] == 5000
    assert features["dbytes"] == 12000
    assert features["smean"] == 500.0
    assert features["dmean"] == 800.0
    assert features["sjit"] == 12.5
    assert features["djit"] == 25.0
    assert features["sinpkt"] == 100.0
    assert features["dinpkt"] == 200.0


def test_all_feature_names_present():
    flow = MockFlow(
        bidirectional_duration_ms=1000.0,
        protocol=6,
        application_name="DNS",
        src2dst_packets=2,
        dst2src_packets=2,
        src2dst_bytes=128,
        dst2src_bytes=128,
        src2dst_mean_ps=64.0,
        dst2src_mean_ps=64.0,
        src2dst_stddev_piat_ms=0.0,
        dst2src_stddev_piat_ms=0.0,
        src2dst_mean_piat_ms=0.0,
        dst2src_mean_piat_ms=0.0,
    )
    features = extract_features(flow)

    for name in FEATURE_NAMES:
        assert name in features, f"Missing feature: {name}"


# ---- Edge cases ----

def test_zero_duration():
    flow = MockFlow(
        bidirectional_duration_ms=0,
        protocol=6,
        application_name="DNS",
        src2dst_packets=1,
        dst2src_packets=1,
        src2dst_bytes=64,
        dst2src_bytes=64,
        src2dst_mean_ps=64.0,
        dst2src_mean_ps=64.0,
        src2dst_stddev_piat_ms=0.0,
        dst2src_stddev_piat_ms=0.0,
        src2dst_mean_piat_ms=0.0,
        dst2src_mean_piat_ms=0.0,
    )
    features = extract_features(flow)
    assert features["dur"] == 0.0


def test_none_statistical_fields():
    flow = MockFlow(
        bidirectional_duration_ms=500.0,
        protocol=6,
        application_name="HTTP",
        src2dst_packets=1,
        dst2src_packets=1,
        src2dst_bytes=100,
        dst2src_bytes=200,
        src2dst_mean_ps=None,
        dst2src_mean_ps=None,
        src2dst_stddev_piat_ms=None,
        dst2src_stddev_piat_ms=None,
        src2dst_mean_piat_ms=None,
        dst2src_mean_piat_ms=None,
    )
    features = extract_features(flow)

    for key in ["smean", "dmean", "sjit", "djit", "sinpkt", "dinpkt"]:
        assert features[key] == 0.0, f"{key} should be 0.0 for None input, got {features[key]}"


def test_nan_statistical_fields():
    flow = MockFlow(
        bidirectional_duration_ms=500.0,
        protocol=6,
        application_name="HTTP",
        src2dst_packets=1,
        dst2src_packets=1,
        src2dst_bytes=100,
        dst2src_bytes=200,
        src2dst_mean_ps=float("nan"),
        dst2src_mean_ps=float("nan"),
        src2dst_stddev_piat_ms=float("nan"),
        dst2src_stddev_piat_ms=float("nan"),
        src2dst_mean_piat_ms=float("nan"),
        dst2src_mean_piat_ms=float("nan"),
    )
    features = extract_features(flow)

    for key in ["smean", "dmean", "sjit", "djit", "sinpkt", "dinpkt"]:
        assert features[key] == 0.0, f"{key} should be 0.0 for NaN input, got {features[key]}"


# ---- application_name edge cases ----

def test_bytes_application_name():
    flow = MockFlow(
        bidirectional_duration_ms=1000.0,
        protocol=17,
        application_name=b"unknown",
        src2dst_packets=2,
        dst2src_packets=1,
        src2dst_bytes=100,
        dst2src_bytes=50,
        src2dst_mean_ps=50.0,
        dst2src_mean_ps=50.0,
        src2dst_stddev_piat_ms=0.0,
        dst2src_stddev_piat_ms=0.0,
        src2dst_mean_piat_ms=0.0,
        dst2src_mean_piat_ms=0.0,
    )
    features = extract_features(flow)
    assert features["service"] == "unknown"


def test_empty_application_name():
    flow = MockFlow(
        bidirectional_duration_ms=1000.0,
        protocol=6,
        application_name="",
        src2dst_packets=1,
        dst2src_packets=1,
        src2dst_bytes=64,
        dst2src_bytes=64,
        src2dst_mean_ps=64.0,
        dst2src_mean_ps=64.0,
        src2dst_stddev_piat_ms=0.0,
        dst2src_stddev_piat_ms=0.0,
        src2dst_mean_piat_ms=0.0,
        dst2src_mean_piat_ms=0.0,
    )
    features = extract_features(flow)
    assert features["service"] == "unknown"


def test_service_lowercased():
    """nfstream emits uppercase names; training data uses lowercase."""
    flow = MockFlow(
        bidirectional_duration_ms=1000.0,
        protocol=6,
        application_name="HTTP",
        src2dst_packets=5,
        dst2src_packets=5,
        src2dst_bytes=500,
        dst2src_bytes=5000,
        src2dst_mean_ps=100.0,
        dst2src_mean_ps=1000.0,
        src2dst_stddev_piat_ms=1.0,
        dst2src_stddev_piat_ms=2.0,
        src2dst_mean_piat_ms=10.0,
        dst2src_mean_piat_ms=15.0,
    )
    features = extract_features(flow)
    assert features["service"] == "http"


# ---- Dict input (for testing without nfstream) ----

def test_dict_input():
    flow_dict = {
        "bidirectional_duration_ms": 2000.0,
        "protocol": 17,
        "application_name": "DNS",
        "src2dst_packets": 3,
        "dst2src_packets": 3,
        "src2dst_bytes": 240,
        "dst2src_bytes": 240,
        "src2dst_mean_ps": 80.0,
        "dst2src_mean_ps": 80.0,
        "src2dst_stddev_piat_ms": 5.0,
        "dst2src_stddev_piat_ms": 5.0,
        "src2dst_mean_piat_ms": 50.0,
        "dst2src_mean_piat_ms": 50.0,
    }
    features = extract_features(flow_dict)
    assert features["dur"] == 2.0
    assert features["proto"] == 17
    assert features["service"] == "dns"


def test_missing_fields_default_to_zero():
    """Fields not present in the flow object should get safe defaults."""
    flow = MockFlow()
    features = extract_features(flow)

    assert features["dur"] == 0.0
    assert features["proto"] == 0
    assert features["service"] == "unknown"
    assert features["spkts"] == 0
    assert features["dpkts"] == 0
    assert features["sbytes"] == 0
    assert features["dbytes"] == 0
    assert features["smean"] == 0.0
    assert features["dmean"] == 0.0
    assert features["sjit"] == 0.0
    assert features["djit"] == 0.0
    assert features["sinpkt"] == 0.0
    assert features["dinpkt"] == 0.0
