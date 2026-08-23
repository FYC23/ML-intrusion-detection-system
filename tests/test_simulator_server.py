"""Integration tests for the simulator FastAPI server."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.simulator.server import create_app

MODEL_DIR = Path(__file__).parent.parent / "models" / "nfstream"
PROTOTYPES_PATH = MODEL_DIR / "simulator_prototypes.json"


@pytest.fixture(scope="module")
def client():
    if not MODEL_DIR.exists():
        pytest.skip("nfstream model artifacts not found")
    if not PROTOTYPES_PATH.exists():
        pytest.skip("simulator_prototypes.json not found")

    app = create_app(
        model_dir=MODEL_DIR,
        prototypes_path=PROTOTYPES_PATH,
        static_dir=None,  # Test API only, no static files
    )
    return TestClient(app)


# ---- REST endpoint ----

def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == "nfstream"
    assert "classes" in data
    assert "simulator_classes" in data
    assert len(data["simulator_classes"]) == 6
    assert "threshold" in data
    assert data["threshold"] == 0.7


# ---- WebSocket ----

def test_websocket_connect(client):
    """Connect to WebSocket and receive initial health message."""
    with client.websocket_connect("/ws") as ws:
        # First message should be health
        msg = ws.receive_json()
        assert msg["type"] == "health"
        assert msg["data"]["status"] == "ok"

        # Second message should be stats
        msg2 = ws.receive_json()
        assert msg2["type"] == "stats"


def test_websocket_trigger_attack(client):
    """Trigger a manual attack via WebSocket."""
    with client.websocket_connect("/ws") as ws:
        # Consume initial health + stats
        ws.receive_json()
        ws.receive_json()

        # Send trigger_attack
        ws.send_json({"action": "trigger_attack", "class": "dos"})

        # Expect flow event
        msg = ws.receive_json()
        assert msg["type"] == "flow"
        data = msg["data"]
        assert "result" in data
        assert "features" in data
        assert "flow_info" in data
        assert data["result"]["is_attack"] is True

        # Should also get stats update
        msg2 = ws.receive_json()
        assert msg2["type"] == "stats"


def test_websocket_trigger_attack_normal(client):
    """Trigger a normal flow manually. Model may misclassify synthetic
    normal flows — just verify the flow event is well-formed."""
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "trigger_attack", "class": "normal"})

        msg = ws.receive_json()  # flow
        assert msg["type"] == "flow"
        assert "result" in msg["data"]
        assert "features" in msg["data"]
        assert "flow_info" in msg["data"]


def test_websocket_trigger_near_miss(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "trigger_near_miss", "class": "fuzzers"})

        msg = ws.receive_json()  # flow
        assert msg["type"] == "flow"
        assert msg["data"]["result"]["is_attack"] is True


def test_websocket_invalid_attack_class(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "trigger_attack", "class": "backdoor"})

        # Should get error response
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "Unknown" in msg["data"]["message"]


def test_websocket_unknown_action(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "nonsense"})

        msg = ws.receive_json()
        assert msg["type"] == "error"


def test_websocket_invalid_json(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_text("not valid json{{{")

        msg = ws.receive_json()
        assert msg["type"] == "error"


def test_websocket_get_stats(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats (initial)

        ws.send_json({"action": "get_stats"})

        msg = ws.receive_json()
        assert msg["type"] == "stats"
        assert "total_flows" in msg["data"]


# ---- Auto-mix control ----

def test_websocket_start_stop_auto(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        # Start auto-mix
        ws.send_json({"action": "start_auto", "speed": 10.0})

        ack = ws.receive_json()
        assert ack["type"] == "control_ack"
        assert ack["data"]["action"] == "start_auto"

        # Let it produce a few flows
        import time
        time.sleep(0.3)

        # Stop auto-mix
        ws.send_json({"action": "stop_auto"})

        ack2 = ws.receive_json()
        assert ack2["type"] == "control_ack"
        assert ack2["data"]["action"] == "stop_auto"


def test_websocket_set_speed(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "set_speed", "speed": 3.0})

        ack = ws.receive_json()
        assert ack["type"] == "control_ack"
        assert ack["data"]["action"] == "set_speed"
        assert ack["data"]["speed"] == 3.0


def test_websocket_set_speed_clamped(client):
    """Speed should be clamped to valid range."""
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.receive_json()

        ws.send_json({"action": "set_speed", "speed": 100.0})

        ack = ws.receive_json()
        # Clamped to max 10.0
        assert ack["data"]["speed"] <= 10.0


# ---- set_mode action ----

def test_websocket_set_mode_live(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "set_mode", "mode": "live"})
        ack = ws.receive_json()
        assert ack["type"] == "control_ack"
        assert ack["data"]["action"] == "set_mode"
        assert ack["data"]["mode"] == "live"


def test_websocket_set_mode_synthetic(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.receive_json()

        ws.send_json({"action": "set_mode", "mode": "synthetic"})
        ack = ws.receive_json()
        assert ack["type"] == "control_ack"
        assert ack["data"]["mode"] == "synthetic"


def test_websocket_set_mode_both(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.receive_json()

        ws.send_json({"action": "set_mode", "mode": "both"})
        ack = ws.receive_json()
        assert ack["type"] == "control_ack"
        assert ack["data"]["mode"] == "both"


def test_websocket_set_mode_invalid(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.receive_json()

        ws.send_json({"action": "set_mode", "mode": "invalid"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "Invalid mode" in msg["data"]["message"]


# ---- Health includes live info ----

def test_health_endpoint_includes_live_fields(client):
    response = client.get("/api/health")
    data = response.json()
    # When no --live-iface is set, these should be None/False
    assert "live_iface" in data
    assert "live_active" in data
    assert "mode" in data


# ---- Flow/alert messages include source field ----

def test_websocket_trigger_attack_has_source(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        ws.send_json({"action": "trigger_attack", "class": "dos"})

        msg = ws.receive_json()
        assert msg["type"] == "flow"
        assert msg.get("source") == "synthetic"
        assert "data" in msg


def test_websocket_trigger_attack_alert_source(client):
    """Alert messages should also have source field."""
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats

        # Trigger an attack that might fire an alert
        ws.send_json({"action": "trigger_attack", "class": "exploits"})

        # Consume the flow message
        flow_msg = ws.receive_json()
        assert flow_msg["type"] == "flow"

        if flow_msg["data"]["result"]["alert"]:
            # An alert should follow
            alert_msg = ws.receive_json()
            assert alert_msg["type"] == "alert"
            assert alert_msg.get("source") == "synthetic"


# ---- Stats include split format ----

def test_websocket_get_stats_has_live_synthetic_keys(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # health
        ws.receive_json()  # stats (initial, should be split format)

        ws.send_json({"action": "get_stats"})
        msg = ws.receive_json()
        assert msg["type"] == "stats"
        data = msg["data"]
        # Should have live and synthetic sub-objects
        assert "live" in data
        assert "synthetic" in data
        # Backward compat: flat fields should also be present
        assert "total_flows" in data
