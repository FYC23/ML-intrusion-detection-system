"""Live nfstream flow capture for the ML-IDS attack simulator.

Wraps NFStreamer in a daemon thread with the same callback pattern as the
auto-mix thread. Extracts features via extract_features(), runs inference
via InferenceEngine.predict(), and optionally logs alerts via AlertLogger.
"""

import threading
import time
from typing import Any, Callable

from src.inference.engine import InferenceEngine
from src.inference.feature_extractor import extract_features, extract_flow_info
from src.inference.logger import AlertLogger


class LiveCapture:
    """Captures real nfstream flows, runs inference, pushes to callback.

    Runs NFStreamer in a daemon thread. For each flow:
      1. extract_flow_info(flow) → flow_info dict
      2. extract_features(flow) → feature dict
      3. engine.predict(features) → result dict
      4. callback("flow", {result, features, flow_info})
      5. if alert: callback("alert", ...) + AlertLogger.log(...)

    Thread-safe stats accumulation for periodic broadcast.
    """

    def __init__(
        self,
        iface: str,
        engine: InferenceEngine,
        callback: Callable[[str, dict], None],
        stop_flag: Callable[[], bool],
        logger: AlertLogger | None = None,
        stats_interval: int = 100,
    ):
        """Initialize LiveCapture.

        Args:
            iface: Network interface to capture from (e.g. "wlan0").
            engine: Loaded InferenceEngine for prediction.
            callback: Called as callback(event_type, data) for flow/alert/stats events.
            stop_flag: Callable returning True when capture should stop.
            logger: Optional AlertLogger for persisting live alerts.
            stats_interval: Emit stats callback every N flows.
        """
        self.iface = iface
        self.engine = engine
        self.callback = callback
        self.stop_flag = stop_flag
        self.logger = logger
        self.stats_interval = stats_interval

        self._thread: threading.Thread | None = None

        # Thread-safe stats (accessed under _stats_lock)
        self._stats_lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "total_flows": 0,
            "normal_flows": 0,
            "attack_flows": 0,
            "alerts_fired": 0,
            "alert_counts": {},
            "error_count": 0,
        }

    def start(self) -> None:
        """Start capture in a daemon thread."""
        if self._thread is not None:
            return  # Already started

        self._thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="live-capture"
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the capture thread to stop. Does not join."""
        pass  # stop_flag() is checked by the loop

    def reset_stats(self) -> None:
        """Reset statistics to zero."""
        with self._stats_lock:
            self.stats = {
                "total_flows": 0,
                "normal_flows": 0,
                "attack_flows": 0,
                "alerts_fired": 0,
                "alert_counts": {},
                "error_count": 0,
            }

    def get_stats(self) -> dict[str, Any]:
        """Return a copy of live capture statistics."""
        with self._stats_lock:
            return dict(self.stats)

    def _update_stats(self, result: dict[str, Any]) -> None:
        """Update thread-safe stats after a prediction."""
        with self._stats_lock:
            self.stats["total_flows"] += 1
            if result["is_attack"]:
                self.stats["attack_flows"] += 1
            else:
                self.stats["normal_flows"] += 1

            if result["alert"]:
                self.stats["alerts_fired"] += 1
                cls = result["class_name"]
                self.stats["alert_counts"][cls] = (
                    self.stats["alert_counts"].get(cls, 0) + 1
                )

    def _capture_loop(self) -> None:
        """Run NFStreamer → extract → predict → callback loop in background."""
        try:
            from nfstream import NFStreamer
        except ImportError as exc:
            print(
                f"LiveCapture ERROR: nfstream not installed: {exc}",
                flush=True,
            )
            return

        print(f"LiveCapture: starting capture on {self.iface} ...", flush=True)

        streamer = NFStreamer(source=self.iface, statistical_analysis=True)

        flows_since_stats = 0

        try:
            for flow in streamer:
                if self.stop_flag():
                    break

                # --- Feature extraction ---
                try:
                    features = extract_features(flow)
                    flow_info = extract_flow_info(flow)
                except Exception as exc:
                    with self._stats_lock:
                        self.stats["error_count"] += 1
                    print(f"LiveCapture WARNING: feature extraction failed: {exc}")
                    continue

                # --- Inference ---
                try:
                    result = self.engine.predict(features)
                except Exception as exc:
                    with self._stats_lock:
                        self.stats["error_count"] += 1
                    print(f"LiveCapture WARNING: inference failed: {exc}")
                    continue

                self._update_stats(result)

                # --- Callback ---
                data = {
                    "result": result,
                    "features": features,
                    "flow_info": flow_info,
                }
                self.callback("flow", data)

                if result["alert"]:
                    self.callback("alert", data)
                    if self.logger:
                        self.logger.log(result, flow_info)

                flows_since_stats += 1
                if flows_since_stats >= self.stats_interval:
                    self.callback("stats", self.get_stats())
                    flows_since_stats = 0

        finally:
            del streamer
            print("LiveCapture: stopped.", flush=True)
