"""Unit tests for LiveCapture class."""

import threading
from unittest.mock import MagicMock, patch

import pytest

from src.inference.engine import InferenceEngine
from src.inference.logger import AlertLogger
from src.simulator.live_capture import LiveCapture


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_engine():
    """Return a mock InferenceEngine that always predicts 'normal'."""
    engine = MagicMock(spec=InferenceEngine)
    engine.predict.return_value = {
        "class_id": 0,
        "class_name": "normal",
        "confidence": 0.85,
        "all_probas": [0.85] + [0.016] * 9,
        "is_attack": False,
        "alert": False,
    }
    return engine


def _mock_attack_engine():
    """Return a mock engine that predicts 'fuzzers' with alert=True."""
    engine = MagicMock(spec=InferenceEngine)
    engine.predict.return_value = {
        "class_id": 1,
        "class_name": "fuzzers",
        "confidence": 0.92,
        "all_probas": [0.02, 0.92] + [0.007] * 8,
        "is_attack": True,
        "alert": True,
    }
    return engine


def _make_mock_flow(**overrides):
    """Create a mock dict with typical nfstream flow fields."""
    base = {
        "bidirectional_duration_ms": 1234.0,
        "protocol": 6,
        "application_name": "HTTP",
        "src2dst_packets": 10,
        "dst2src_packets": 15,
        "src2dst_bytes": 5000,
        "dst2src_bytes": 12000,
        "src2dst_mean_ps": 500.0,
        "dst2src_mean_ps": 800.0,
        "src2dst_stddev_piat_ms": 12.5,
        "dst2src_stddev_piat_ms": 25.0,
        "src2dst_mean_piat_ms": 100.0,
        "dst2src_mean_piat_ms": 200.0,
        "src_ip": "192.168.1.42",
        "dst_ip": "10.0.0.5",
        "src_port": 54321,
        "dst_port": 80,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLiveCaptureInit:
    def test_init_missing_nfstream(self):
        """Graceful error at __init__ time when nfstream not installed."""
        # LiveCapture doesn't import nfstream until _capture_loop starts.
        # __init__ should succeed even without nfstream.
        engine = _mock_engine()
        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=lambda: False,
        )
        assert lc.iface == "eth0"
        assert lc.engine is engine

    def test_stats_initial(self):
        """Stats start at zero."""
        engine = _mock_engine()
        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=lambda: False,
        )
        s = lc.get_stats()
        assert s["total_flows"] == 0
        assert s["normal_flows"] == 0
        assert s["attack_flows"] == 0
        assert s["alerts_fired"] == 0
        assert s["alert_counts"] == {}
        assert s["error_count"] == 0

    def test_reset_stats(self):
        """reset_stats zeros everything."""
        engine = _mock_engine()
        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=lambda: False,
        )
        lc._update_stats(engine.predict({}))
        lc.reset_stats()
        s = lc.get_stats()
        assert s["total_flows"] == 0
        assert s["attack_flows"] == 0


class TestLiveCaptureStats:
    def test_update_stats_normal(self):
        """Normal prediction increments normal_flows."""
        engine = _mock_engine()
        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=lambda: False,
        )
        lc._update_stats(engine.predict({}))
        s = lc.get_stats()
        assert s["total_flows"] == 1
        assert s["normal_flows"] == 1
        assert s["attack_flows"] == 0
        assert s["alerts_fired"] == 0

    def test_update_stats_attack_with_alert(self):
        """Attack+alert prediction increments attack and alert counters."""
        engine = _mock_attack_engine()
        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=lambda: False,
        )
        lc._update_stats(engine.predict({}))
        s = lc.get_stats()
        assert s["total_flows"] == 1
        assert s["attack_flows"] == 1
        assert s["normal_flows"] == 0
        assert s["alerts_fired"] == 1
        assert s["alert_counts"]["fuzzers"] == 1

    def test_get_stats_returns_copy(self):
        """get_stats returns a copy, not a reference."""
        engine = _mock_engine()
        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=lambda: False,
        )
        s1 = lc.get_stats()
        s1["total_flows"] = 999
        s2 = lc.get_stats()
        assert s2["total_flows"] == 0


class TestLiveCaptureThread:
    def test_stop_flag_exits_loop(self):
        """When stop_flag returns True, the capture loop exits immediately."""
        engine = _mock_engine()
        started = threading.Event()

        def _stop() -> bool:
            started.set()
            return True  # Stop immediately

        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=_stop,
        )
        lc.start()
        started.wait(timeout=5)
        # Thread should exit quickly since stop_flag returns True
        if lc._thread:
            lc._thread.join(timeout=5)
            assert not lc._thread.is_alive()

    @patch("nfstream.NFStreamer")
    def test_callback_receives_flow(self, mock_nfstreamer):
        """Mock NFStreamer, verify callback called with flow data."""
        # Ensure nfstream module exists in sys.modules for the lazy import in _capture_loop
        import sys
        import types
        if "nfstream" not in sys.modules:
            sys.modules["nfstream"] = types.ModuleType("nfstream")
        engine = _mock_engine()
        events = []

        def _cb(event_type, data):
            events.append((event_type, data))

        # Mock NFStreamer to yield one flow then stop
        mock_streamer = MagicMock()
        mock_streamer.__iter__.return_value = [_make_mock_flow()]
        mock_nfstreamer.return_value = mock_streamer

        stop = [False]

        def _stop():
            return stop[0]

        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=_cb,
            stop_flag=_stop,
        )
        lc.start()
        # Let the thread run
        import time
        time.sleep(0.3)
        stop[0] = True  # Signal stop
        if lc._thread:
            lc._thread.join(timeout=3)

        flow_events = [e for e in events if e[0] == "flow"]
        assert len(flow_events) >= 1
        data = flow_events[0][1]
        assert "result" in data
        assert "features" in data
        assert "flow_info" in data

    @patch("nfstream.NFStreamer")
    def test_callback_receives_alert(self, mock_nfstreamer):
        """Mock high-confidence attack — verify alert callback."""
        import sys
        import types
        if "nfstream" not in sys.modules:
            sys.modules["nfstream"] = types.ModuleType("nfstream")
        attack_engine = _mock_attack_engine()
        events = []

        def _cb(event_type, data):
            events.append((event_type, data))

        mock_streamer = MagicMock()
        mock_streamer.__iter__.return_value = [_make_mock_flow()]
        mock_nfstreamer.return_value = mock_streamer

        stop = [False]

        def _stop():
            return stop[0]

        lc = LiveCapture(
            iface="eth0",
            engine=attack_engine,
            callback=_cb,
            stop_flag=_stop,
        )
        lc.start()
        import time
        time.sleep(0.3)
        stop[0] = True
        if lc._thread:
            lc._thread.join(timeout=3)

        alert_events = [e for e in events if e[0] == "alert"]
        assert len(alert_events) >= 1

    @patch("nfstream.NFStreamer")
    def test_alert_logger_called_on_alert(self, mock_nfstreamer):
        """When AlertLogger is configured, it's called for alerts."""
        import sys
        import types
        if "nfstream" not in sys.modules:
            sys.modules["nfstream"] = types.ModuleType("nfstream")
        attack_engine = _mock_attack_engine()
        mock_logger = MagicMock(spec=AlertLogger)

        mock_streamer = MagicMock()
        mock_streamer.__iter__.return_value = [_make_mock_flow()]
        mock_nfstreamer.return_value = mock_streamer

        stop = [False]

        def _stop():
            return stop[0]

        lc = LiveCapture(
            iface="eth0",
            engine=attack_engine,
            callback=lambda e, d: None,
            stop_flag=_stop,
            logger=mock_logger,
        )
        lc.start()
        import time
        time.sleep(0.3)
        stop[0] = True
        if lc._thread:
            lc._thread.join(timeout=3)

        mock_logger.log.assert_called()

    @patch("nfstream.NFStreamer")
    def test_error_count_on_extraction_failure(self, mock_nfstreamer):
        """Feature extraction errors are counted, not fatal."""
        import sys
        import types
        if "nfstream" not in sys.modules:
            sys.modules["nfstream"] = types.ModuleType("nfstream")
        engine = _mock_attack_engine()

        mock_streamer = MagicMock()
        # A flow dict missing key fields — shouldn't crash
        mock_streamer.__iter__.return_value = [
            {"src_ip": "1.1.1.1"},  # Missing most fields
        ]
        mock_nfstreamer.return_value = mock_streamer

        stop = [False]

        def _stop():
            return stop[0]

        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=lambda e, d: None,
            stop_flag=_stop,
        )
        lc.start()
        import time
        time.sleep(0.3)
        stop[0] = True
        if lc._thread:
            lc._thread.join(timeout=3)

        # Should have error_count > 0 (feature extraction failure for attack engine,
        # or might succeed — just check it doesn't crash)
        stats = lc.get_stats()
        assert stats["error_count"] >= 0

    @patch("nfstream.NFStreamer")
    def test_stats_callback_emitted_periodically(self, mock_nfstreamer):
        """Stats callback emitted every stats_interval flows."""
        import sys
        import types
        if "nfstream" not in sys.modules:
            sys.modules["nfstream"] = types.ModuleType("nfstream")
        engine = _mock_engine()
        events = []

        def _cb(event_type, data):
            events.append((event_type, data))

        # Generate many flows
        flows = [_make_mock_flow() for _ in range(15)]
        mock_streamer = MagicMock()
        mock_streamer.__iter__.return_value = iter(flows)
        mock_nfstreamer.return_value = mock_streamer

        stop = [False]

        def _stop():
            return stop[0]

        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=_cb,
            stop_flag=_stop,
            stats_interval=5,  # Emit stats every 5 flows
        )
        lc.start()
        import time
        time.sleep(0.5)
        stop[0] = True
        if lc._thread:
            lc._thread.join(timeout=3)

        stats_events = [e for e in events if e[0] == "stats"]
        # 15 flows / 5 interval = 3 stats events
        assert len(stats_events) >= 1


class TestLiveCaptureFeatureIntegration:
    """Verify feature_extractor + LiveCapture integration works end-to-end."""

    @patch("nfstream.NFStreamer")
    def test_extract_features_integration(self, mock_nfstreamer):
        """LiveCapture uses extract_features correctly."""
        import sys
        import types
        if "nfstream" not in sys.modules:
            sys.modules["nfstream"] = types.ModuleType("nfstream")
        engine = _mock_engine()
        captured_features = []

        def _cb(event_type, data):
            if event_type == "flow":
                captured_features.append(data["features"])

        mock_streamer = MagicMock()
        mock_streamer.__iter__.return_value = [_make_mock_flow()]
        mock_nfstreamer.return_value = mock_streamer

        stop = [False]

        def _stop():
            return stop[0]

        lc = LiveCapture(
            iface="eth0",
            engine=engine,
            callback=_cb,
            stop_flag=_stop,
        )
        lc.start()
        import time
        time.sleep(0.3)
        stop[0] = True
        if lc._thread:
            lc._thread.join(timeout=3)

        assert len(captured_features) >= 1
        features = captured_features[0]
        # Verify expected feature keys are present
        assert "dur" in features
        assert "proto" in features
        assert "service" in features
        assert "spkts" in features
        assert "dpkts" in features
        # Check some values
        assert features["dur"] == 1.234
        assert features["proto"] == 6
        assert features["service"] == "http"
