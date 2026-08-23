"""Tests for FlowGenerator synthetic flow generation."""

import json
import math
from pathlib import Path

import pytest

from src.simulator.generator import FlowGenerator
from src.data.loader import NFSTREAM_FEATURE_COLS

PROTOTYPES_PATH = Path(__file__).parent.parent / "models" / "nfstream" / "simulator_prototypes.json"


@pytest.fixture(scope="module")
def generator():
    if not PROTOTYPES_PATH.exists():
        pytest.skip("simulator_prototypes.json not found — run build_simulator_prototypes.py")
    return FlowGenerator(PROTOTYPES_PATH)


# ---- Loading ----

def test_generator_loads_classes(generator):
    assert len(generator.classes) == 6
    assert "normal" in generator.classes
    assert "fuzzers" in generator.classes


def test_generator_feature_cols_match_nfstream(generator):
    assert generator.feature_cols == NFSTREAM_FEATURE_COLS
    assert len(generator.numeric_cols) == 11
    assert generator.categorical_cols == ["proto", "service"]


def test_generator_has_archetypes_for_all_classes(generator):
    for cls in generator.classes:
        assert cls in generator.archetypes
        assert len(generator.archetypes[cls]) > 0


def test_generator_has_numeric_stats_for_all_classes(generator):
    for cls in generator.classes:
        assert cls in generator.numeric_stats
        for col in generator.numeric_cols:
            assert col in generator.numeric_stats[cls]
            assert "mean" in generator.numeric_stats[cls][col]
            assert "std" in generator.numeric_stats[cls][col]


def test_generator_has_categorical_freq_for_all_classes(generator):
    for cls in generator.classes:
        assert cls in generator.categorical_freq
        assert "proto" in generator.categorical_freq[cls]
        assert "service" in generator.categorical_freq[cls]


# ---- Normal flow generation ----

def test_generate_normal_returns_tuple(generator):
    features, flow_info = generator.generate_normal()
    assert isinstance(features, dict)
    assert isinstance(flow_info, dict)


def test_generate_normal_has_all_feature_cols(generator):
    features, _ = generator.generate_normal()
    for col in NFSTREAM_FEATURE_COLS:
        assert col in features, f"Missing feature: {col}"


def test_generate_normal_numerics_non_negative(generator):
    features, _ = generator.generate_normal()
    for col in generator.numeric_cols:
        val = features[col]
        assert isinstance(val, (int, float)), f"{col} is not numeric: {type(val)}"
        assert val >= 0.0, f"{col} is negative: {val}"
        assert not math.isnan(val), f"{col} is NaN"


def test_generate_normal_proto_is_valid(generator):
    features, _ = generator.generate_normal()
    proto = features["proto"]
    assert isinstance(proto, int), f"proto should be int, got {type(proto)}"
    assert proto in (1, 6, 17), f"proto={proto} not a common IP protocol"


def test_generate_normal_service_is_string(generator):
    features, _ = generator.generate_normal()
    service = features["service"]
    assert isinstance(service, str), f"service should be str, got {type(service)}"
    assert service == service.lower(), f"service should be lowercase: {service}"
    assert len(service) > 0


# ---- Flow info ----

def test_generate_normal_flow_info_has_required_keys(generator):
    _, flow_info = generator.generate_normal()
    required = {"src_ip", "dst_ip", "src_port", "dst_port", "protocol",
                "src2dst_bytes", "dst2src_bytes", "bidirectional_duration_ms"}
    assert set(flow_info.keys()) >= required


def test_generate_normal_flow_info_valid_ips(generator):
    _, flow_info = generator.generate_normal()
    # Should be internal IPs
    src = flow_info["src_ip"]
    dst = flow_info["dst_ip"]
    assert src.startswith(("192.168.", "10.", "172."))
    assert dst.startswith(("192.168.", "10.", "172."))


def test_generate_normal_flow_info_valid_ports(generator):
    _, flow_info = generator.generate_normal()
    assert 1 <= flow_info["src_port"] <= 65535
    assert 1 <= flow_info["dst_port"] <= 65535


# ---- Attack generation ----

def test_generate_attack_fuzzers(generator):
    features, flow_info = generator.generate_attack("fuzzers")
    assert isinstance(features, dict)
    assert len(features) == 13
    assert flow_info["protocol"] in (1, 6, 17)


def test_generate_attack_all_classes(generator):
    for cls in generator.classes:
        if cls == "normal":
            continue
        features, flow_info = generator.generate_attack(cls)
        assert len(features) == 13
        for col in generator.numeric_cols:
            assert features[col] >= 0.0
        assert features["proto"] in (1, 6, 17, 0)


def test_generate_attack_unknown_class_raises(generator):
    with pytest.raises(ValueError, match="Unknown simulator class"):
        generator.generate_attack("nonexistent")


# ---- Near-miss generation ----

def test_generate_near_miss_returns_tuple(generator):
    features, flow_info = generator.generate_near_miss("fuzzers")
    assert isinstance(features, dict)
    assert isinstance(flow_info, dict)
    assert len(features) == 13


def test_generate_near_miss_numerics_non_negative(generator):
    features, _ = generator.generate_near_miss("dos")
    for col in generator.numeric_cols:
        assert features[col] >= 0.0


def test_generate_near_miss_normal_is_same_as_generate_normal(generator):
    """near_miss on 'normal' should fall through to generate_normal()."""
    f1, i1 = generator.generate_near_miss("normal")
    f2, i2 = generator.generate_normal()
    # Different random calls, but same structure
    assert len(f1) == len(f2)
    assert set(f1.keys()) == set(f2.keys())


# ---- Determinism with fixed seed ----

def test_generator_reproducible_with_seed():
    import random
    random.seed(42)
    g1 = FlowGenerator(PROTOTYPES_PATH)
    f1, _ = g1.generate_attack("dos")

    random.seed(42)
    g2 = FlowGenerator(PROTOTYPES_PATH)
    f2, _ = g2.generate_attack("dos")

    for col in NFSTREAM_FEATURE_COLS:
        assert f1[col] == f2[col], f"Mismatch in {col}"
