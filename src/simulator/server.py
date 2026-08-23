"""
ML-IDS Attack Simulator — FastAPI server with WebSocket real-time event stream.

Serves the React dashboard as static files (production) and provides a WebSocket
endpoint for live flow/alert events. Runs InferenceEngine on synthetic flows
generated from UNSW-NB15 prototypes.

Usage:
    # Development (API only, Vite proxies to this)
    uv run python -m src.simulator.server --model-dir models/nfstream --port 8000

    # Production (serves built React app + API)
    uv run python -m src.simulator.server --model-dir models/nfstream \\
        --static-dir web/dist --host 0.0.0.0 --port 8000
"""

import argparse
import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from src.inference.engine import InferenceEngine
from src.inference.logger import AlertLogger
from src.simulator.generator import FlowGenerator
from src.simulator.live_capture import LiveCapture
from src.simulator.scenarios import ScenarioRunner

# ---------------------------------------------------------------------------
# WebSocket connection manager
# ---------------------------------------------------------------------------


class ConnectionManager:
    """Manages active WebSocket connections and broadcast."""

    def __init__(self):
        self._connections: list[WebSocket] = []
        self._lock = threading.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._connections.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        with self._lock:
            if ws in self._connections:
                self._connections.remove(ws)

    async def broadcast(self, message: dict) -> None:
        """Send a JSON message to all connected clients."""
        dead: list[WebSocket] = []
        with self._lock:
            connections = list(self._connections)

        for ws in connections:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)

        if dead:
            with self._lock:
                for ws in dead:
                    if ws in self._connections:
                        self._connections.remove(ws)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    model_dir: Path,
    prototypes_path: Path,
    static_dir: Path | None = None,
    live_iface: str | None = None,
    live_log_file: str | Path | None = None,
    live_stdout: bool = True,
) -> FastAPI:
    """Build and configure the FastAPI application.

    Args:
        model_dir: Directory with lgbm_ids.pkl, preprocessor.pkl, label_classes.json.
        prototypes_path: Path to simulator_prototypes.json.
        static_dir: Optional directory with built React app to serve at /.
        live_iface: Network interface for live nfstream capture (None = synthetic-only).
        live_log_file: Alert log path for live capture (default: alerts-live.jsonl).
        live_stdout: Whether to print human-readable live alerts to stdout.
    """
    # The main event loop must be captured from within an asyncio context
    # (uvicorn startup or WebSocket handler). Mutable container so the
    # auto-mix background thread can use asyncio.run_coroutine_threadsafe.
    _main_loop_ref: list = []

    @asynccontextmanager
    async def _lifespan(application: FastAPI):
        _main_loop_ref.append(asyncio.get_running_loop())
        yield

    app = FastAPI(title="ML-IDS Attack Simulator", version="0.1.0", lifespan=_lifespan)

    # --- Load model and generator ---
    print(f"Loading model from {model_dir} ...")
    engine = InferenceEngine(model_dir)

    print(f"Loading prototypes from {prototypes_path} ...")
    generator = FlowGenerator(prototypes_path)

    runner = ScenarioRunner(generator, engine)
    manager = ConnectionManager()

    # --- Shared mode state (live / synthetic / both) ---
    mode_lock = threading.Lock()
    mode_state: dict[str, str] = {"mode": "both"}

    # --- Shared state for auto-mix control ---
    state_lock = threading.Lock()
    auto_state = {
        "running": False,
        "speed": 1.0,
        "thread": None,
        "stop_event": threading.Event(),
    }

    def _stop_flag() -> bool:
        return auto_state["stop_event"].is_set()

    def _broadcast_event(event_type: str, data: dict, source: str) -> None:
        """Bridge sync callback → async broadcast with source field and mode filter.

        Checks mode_state to decide whether to broadcast. Stats are always
        broadcast (filtered by mode) but tagged with source for split display.

        Runs in background threads (auto-mix or live capture).
        """
        if not _main_loop_ref:
            return

        # Mode filtering: only broadcast if the source is included in current mode
        current_mode = mode_state["mode"]
        if current_mode != "both" and current_mode != source:
            return

        # Flow/alert messages get a top-level "source" field
        if event_type in ("flow", "alert"):
            message = {"type": event_type, "source": source, "data": data}
        elif event_type == "stats":
            # Stats are sent as source-specific (live or synthetic sub-object)
            message = {"type": "stats", "source": source, "data": data}
        else:
            message = {"type": event_type, "data": data}

        asyncio.run_coroutine_threadsafe(
            manager.broadcast(message),
            _main_loop_ref[0],
        )

    # Source-tagged callbacks for the two generators
    def _synthetic_callback(event_type: str, data: dict) -> None:
        _broadcast_event(event_type, data, "synthetic")

    def _live_callback(event_type: str, data: dict) -> None:
        _broadcast_event(event_type, data, "live")

    def _auto_mix_thread() -> None:
        """Background thread running the auto-mix scenario loop."""
        try:
            runner.auto_mix_loop(
                speed=auto_state["speed"],
                callback=_synthetic_callback,
                stop_flag=_stop_flag,
            )
        except Exception as exc:
            print(f"Auto-mix thread error: {exc}")
        finally:
            with state_lock:
                auto_state["running"] = False
                auto_state["thread"] = None
                auto_state["stop_event"].clear()

    def _start_auto_mix() -> None:
        with state_lock:
            if auto_state["running"]:
                return  # Already running
            auto_state["stop_event"].clear()
            auto_state["running"] = True
            runner.reset_stats()
            auto_state["thread"] = threading.Thread(
                target=_auto_mix_thread, daemon=True
            )
            auto_state["thread"].start()

    def _stop_auto_mix() -> None:
        with state_lock:
            if not auto_state["running"]:
                return
            auto_state["stop_event"].set()
            auto_state["running"] = False

    def _set_speed(new_speed: float) -> None:
        clamped = max(0.1, min(10.0, new_speed))
        with state_lock:
            auto_state["speed"] = clamped

    # --- Live capture (optional, initialized after callback is defined) ---
    live_capture: LiveCapture | None = None
    live_active = False

    if live_iface:
        try:
            import nfstream  # noqa: F401 — verify nfstream is available
        except ImportError:
            print(
                "WARNING: nfstream not installed. Falling back to synthetic-only mode.",
                flush=True,
            )
        else:
            live_logger = None
            if live_log_file:
                live_logger = AlertLogger(
                    log_path=Path(live_log_file), stdout=live_stdout
                )
                print(f"Live alerts logging to {live_log_file}")

            live_capture = LiveCapture(
                iface=live_iface,
                engine=engine,
                callback=_live_callback,
                stop_flag=lambda: not live_active,
                logger=live_logger,
                stats_interval=100,
            )
            live_active = True
            live_capture.start()
            print(f"Live capture active on {live_iface}")

    # --- REST endpoints ---

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "model": "nfstream",
            "classes": engine.classes,
            "threshold": engine.threshold,
            "simulator_classes": generator.classes,
            "feature_count": len(engine.feature_cols),
            "live_iface": live_iface,
            "live_active": live_active,
            "mode": mode_state["mode"],
        }

    # --- Split stats helper ---
    def _get_split_stats() -> dict[str, dict]:
        """Return stats split into live and synthetic sub-objects."""
        synthetic_stats = runner.stats
        live_stats = live_capture.get_stats() if live_capture else {
            "total_flows": 0,
            "normal_flows": 0,
            "attack_flows": 0,
            "alerts_fired": 0,
            "alert_counts": {},
        }
        # Merge into split format that frontend expects
        return {
            "live": dict(live_stats),
            "synthetic": dict(synthetic_stats),
            # Backward compat: also include flat fields from synthetic
            "total_flows": synthetic_stats.get("total_flows", 0),
            "normal_flows": synthetic_stats.get("normal_flows", 0),
            "attack_flows": synthetic_stats.get("attack_flows", 0),
            "alerts_fired": synthetic_stats.get("alerts_fired", 0),
            "alert_counts": dict(synthetic_stats.get("alert_counts", {})),
        }

    # --- WebSocket endpoint ---

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await manager.connect(ws)

        # Send initial state on connect
        await ws.send_json({
            "type": "health",
            "data": {
                "status": "ok",
                "model": "nfstream",
                "classes": engine.classes,
                "threshold": engine.threshold,
                "simulator_classes": generator.classes,
                "auto_running": auto_state["running"],
                "speed": auto_state["speed"],
                "live_iface": live_iface,
                "live_active": live_active,
                "mode": mode_state["mode"],
            },
        })

        # Send current split stats
        await ws.send_json({"type": "stats", "data": _get_split_stats()})

        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await ws.send_json({
                        "type": "error",
                        "data": {"message": "Invalid JSON"},
                    })
                    continue

                action = msg.get("action", "")

                if action == "start_auto":
                    speed = float(msg.get("speed", 1.0))
                    _set_speed(speed)
                    _start_auto_mix()
                    await ws.send_json({
                        "type": "control_ack",
                        "data": {"action": "start_auto", "speed": speed},
                    })

                elif action == "stop_auto":
                    _stop_auto_mix()
                    await ws.send_json({
                        "type": "control_ack",
                        "data": {"action": "stop_auto"},
                    })

                elif action == "set_mode":
                    new_mode = msg.get("mode", "both")
                    if new_mode not in ("live", "synthetic", "both"):
                        await ws.send_json({
                            "type": "error",
                            "data": {"message": f"Invalid mode: {new_mode}"},
                        })
                    else:
                        with mode_lock:
                            mode_state["mode"] = new_mode
                        await ws.send_json({
                            "type": "control_ack",
                            "data": {"action": "set_mode", "mode": new_mode},
                        })

                elif action == "trigger_attack":
                    class_name = msg.get("class", "dos")
                    try:
                        data = runner.single_attack(class_name)
                        await manager.broadcast(
                            {"type": "flow", "source": "synthetic", "data": data}
                        )
                        if data["result"]["alert"]:
                            await manager.broadcast(
                                {"type": "alert", "source": "synthetic", "data": data}
                            )
                        # Send updated split stats
                        await manager.broadcast(
                            {"type": "stats", "data": _get_split_stats()}
                        )
                    except ValueError as exc:
                        await ws.send_json({
                            "type": "error",
                            "data": {"message": str(exc)},
                        })

                elif action == "trigger_near_miss":
                    class_name = msg.get("class", "fuzzers")
                    try:
                        data = runner.single_near_miss(class_name)
                        await manager.broadcast(
                            {"type": "flow", "source": "synthetic", "data": data}
                        )
                        if data["result"]["alert"]:
                            await manager.broadcast(
                                {"type": "alert", "source": "synthetic", "data": data}
                            )
                        await manager.broadcast(
                            {"type": "stats", "data": _get_split_stats()}
                        )
                    except ValueError as exc:
                        await ws.send_json({
                            "type": "error",
                            "data": {"message": str(exc)},
                        })

                elif action == "set_speed":
                    raw_speed = float(msg.get("speed", 1.0))
                    _set_speed(raw_speed)
                    # Return the actual speed (clamped) from shared state
                    await ws.send_json({
                        "type": "control_ack",
                        "data": {"action": "set_speed", "speed": auto_state["speed"]},
                    })

                elif action == "get_stats":
                    await ws.send_json(
                        {"type": "stats", "data": _get_split_stats()}
                    )

                else:
                    await ws.send_json({
                        "type": "error",
                        "data": {"message": f"Unknown action: {action}"},
                    })

        except WebSocketDisconnect:
            pass
        finally:
            manager.disconnect(ws)

    # --- Static file serving (production mode) ---
    if static_dir and static_dir.exists():
        static_dir = static_dir.resolve()

        # Mount assets (JS, CSS, media) from /assets/
        assets_dir = static_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        # Serve index.html for all other routes (SPA fallback)
        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str = ""):
            """Serve React SPA — return index.html for all non-API, non-asset routes."""
            file_path = static_dir / full_path
            if full_path and file_path.exists() and file_path.is_file():
                return FileResponse(str(file_path))

            index_path = static_dir / "index.html"
            if index_path.exists():
                return FileResponse(str(index_path))
            return {"error": "index.html not found. Build the React app first."}

    return app


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ML-IDS Attack Simulator Server"
    )
    parser.add_argument(
        "--model-dir",
        default="models/nfstream",
        help="Model artifacts directory (default: models/nfstream)",
    )
    parser.add_argument(
        "--prototypes",
        default="models/nfstream/simulator_prototypes.json",
        help="Prototype statistics JSON (default: models/nfstream/simulator_prototypes.json)",
    )
    parser.add_argument(
        "--static-dir",
        default=None,
        help="Built React app directory (omit for dev mode with Vite proxy)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1, use 0.0.0.0 for Pi)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Confidence threshold for alerts (default: 0.7)",
    )
    parser.add_argument(
        "--live-iface",
        default=None,
        help="Network interface for live nfstream capture (e.g., wlan0). Omit for synthetic-only mode.",
    )
    parser.add_argument(
        "--live-log-file",
        default=None,
        help="Alert log path for live capture (default: alerts-live.jsonl).",
    )
    parser.add_argument(
        "--live-no-stdout",
        action="store_true",
        help="Suppress human-readable stdout for live alerts.",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    prototypes_path = Path(args.prototypes)

    if not model_dir.exists():
        print(f"ERROR: model directory not found: {model_dir}")
        return
    if not prototypes_path.exists():
        print(f"ERROR: prototypes file not found: {prototypes_path}")
        print("Run: uv run python scripts/build_simulator_prototypes.py")
        return

    static_dir = Path(args.static_dir) if args.static_dir else None

    # Default live log file if --live-iface given but --live-log-file not
    live_log_file = args.live_log_file
    if args.live_iface and not live_log_file:
        live_log_file = "alerts-live.jsonl"

    app = create_app(
        model_dir=model_dir,
        prototypes_path=prototypes_path,
        static_dir=static_dir,
        live_iface=args.live_iface,
        live_log_file=live_log_file,
        live_stdout=not args.live_no_stdout,
    )

    print(f"\n{'='*50}")
    print(f" ML-IDS Attack Simulator")
    print(f"{'='*50}")
    print(f"  Model:    {model_dir}")
    print(f"  Protos:   {prototypes_path}")
    if args.live_iface:
        print(f"  Live:     {args.live_iface} → {live_log_file}")
    print(f"  Static:   {static_dir or '(dev mode — use Vite proxy)'}")
    if not static_dir:
        print(f"  API only on http://{args.host}:{args.port}")
        print(f"  Frontend: cd web && npm run dev")
    else:
        print(f"  Dashboard: http://{args.host}:{args.port}")
    print(f"{'='*50}\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
